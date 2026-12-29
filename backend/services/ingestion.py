import asyncio
import base64
import io
import logging
import re
import threading
import time
import uuid

import pdfplumber
import pypdfium2 as pdfium
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from markitdown import MarkItDown
from qdrant_client.models import PointStruct
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from database.models import ChunkMetadata, Document
from services.embeddings import generate_embeddings
from services.llm_client import get_sync_vision_client, strip_thinking
from services.vector_store import vector_store

logger = logging.getLogger(__name__)

# Supported MIME types for document restructuring
SUPPORTED_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "text/plain",
    "text/markdown",
    "text/html",
    # Image types — handled via local Vision LLM
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
    "image/bmp",
}

# Image MIME types that require Vision LLM
IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp", "image/bmp"}

# Matches line-start figure/diagram captions (e.g. "Fig. 1.", "Figure 2:", "Scheme 1 -")
_FIGURE_CAPTION_RE = re.compile(
    r"^\s*(?:fig(?:ure)?\.?\s*\d+|scheme\s*\d+|diagram\s*\d+)\s*[:.\-–—]",
    flags=re.IGNORECASE | re.MULTILINE,
)

# Minimum curve count on a page to treat vector art as a likely diagram/chart
_MIN_VECTOR_CURVES = 15
_MAX_RENDER_DIMENSION = 1600

# pypdfium2/PDFium is not thread-safe across concurrent document/page operations.
_PDFIUM_LOCK = threading.Lock()


def _build_md_converter(use_vision: bool = True) -> MarkItDown:
    """Build a MarkItDown instance wired to the local OpenAI-compatible Vision LLM when enabled.

    The Vision LLM (e.g. Ollama qwen2.5vl:3b) generates textual descriptions for:
    - Standalone image uploads (.jpg, .png, etc.)
    - Images embedded inside formats MarkItDown forwards to llm_client (e.g. PPTX/DOCX).
    Note: PDF visual figures are handled separately via _extract_pdf_visual_descriptions().
    """
    if use_vision:
        vision_client = get_sync_vision_client()
        if vision_client is not None:
            return MarkItDown(
                llm_client=vision_client,
                llm_model=settings.VISION_LLM_MODEL,
            )
    return MarkItDown()


def _detect_pdf_figure_pages(file_path: str) -> list[tuple[int, bool]]:
    """Return list of (0-indexed page_idx, has_large_image) likely containing visuals."""
    min_dim = float(settings.PDF_VISION_MIN_IMAGE_DIM)
    max_pages = max(0, settings.PDF_VISION_MAX_PAGES)
    if max_pages == 0:
        return []

    candidate_pages: list[tuple[int, bool]] = []
    with pdfplumber.open(file_path) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            try:
                has_large_image = any(
                    abs(float(img.get("width", 0) or 0)) >= min_dim
                    and abs(float(img.get("height", 0) or 0)) >= min_dim
                    for img in (page.images or [])
                )
                has_vector_diagram = len(page.curves or []) >= _MIN_VECTOR_CURVES
                has_caption = False
                if not (has_large_image or has_vector_diagram):
                    page_text = page.extract_text() or ""
                    has_caption = bool(_FIGURE_CAPTION_RE.search(page_text))

                if has_large_image or has_vector_diagram or has_caption:
                    candidate_pages.append((page_idx, has_large_image))
                    logger.info(
                        "[PDF-Vision] Page %d flagged (large_image=%s, vector_curves=%d, caption_match=%s).",
                        page_idx + 1,
                        has_large_image,
                        len(page.curves or []),
                        has_caption,
                    )
            finally:
                page.close()

    if len(candidate_pages) > max_pages:
        logger.warning(
            "PDF '%s' has %d candidate figure pages; capping vision extraction to first %d pages "
            "(PDF_VISION_MAX_PAGES).",
            file_path,
            len(candidate_pages),
            max_pages,
        )
        candidate_pages = candidate_pages[:max_pages]

    return candidate_pages


def _render_pdf_page_to_jpeg_base64(pdf_doc: pdfium.PdfDocument, page_idx: int) -> str:
    """Render a PDF page to a bounded RGB JPEG encoded as base64.

    Computes a bounded scale from page dimensions before PDFium allocates the bitmap
    so large-format PDFs cannot spike memory, and serializes PDFium calls across threads.
    """
    with _PDFIUM_LOCK:
        page = pdf_doc[page_idx]
        bitmap = None
        try:
            page_w, page_h = page.get_size()
            longest_pt = max(float(page_w or 0), float(page_h or 0))
            if longest_pt > 0:
                bounded_scale = min(
                    float(settings.PDF_VISION_RENDER_SCALE),
                    _MAX_RENDER_DIMENSION / longest_pt,
                )
            else:
                bounded_scale = float(settings.PDF_VISION_RENDER_SCALE)

            bitmap = page.render(scale=bounded_scale)
            pil_image = bitmap.to_pil().convert("RGB")
        finally:
            if bitmap is not None:
                bitmap.close()
            page.close()

    # Safety clamp for rounding (+1px) and encode outside the PDFium lock
    width, height = pil_image.size
    longest = max(width, height)
    if longest > _MAX_RENDER_DIMENSION:
        ratio = _MAX_RENDER_DIMENSION / float(longest)
        new_size = (max(1, int(width * ratio)), max(1, int(height * ratio)))
        pil_image = pil_image.resize(new_size)

    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


_NO_VISUALS_RE = re.compile(r"^\s*(?:no[\s_]*visuals?|none|n/?a)\b", flags=re.IGNORECASE)
_MIN_VISUAL_DESCRIPTION_CHARS = 40


def _describe_pdf_page_with_vision(
    page_number: int,
    image_b64: str,
    *,
    has_large_image: bool = False,
) -> str:
    """Call the configured Vision LLM to describe visuals on a rendered PDF page."""
    vision_client = get_sync_vision_client()
    if vision_client is None:
        return ""

    if has_large_image:
        # We already verified a large raster image exists on this page, so don't invite an early bailout.
        prompt = (
            f"This rendered PDF page (page {page_number}) contains an embedded figure, diagram, chart, or image. "
            "Describe every scientific/technical visual on this page in detail (ignore unrelated body paragraphs, "
            "headers, and tiny publisher icons):\n"
            "1. Exact figure number, title, and caption if visible.\n"
            "2. All labeled blocks, stages, layers, components, axes, legends, and numeric values.\n"
            "3. All arrows, connections, and data/process flow step by step.\n"
            "4. A concise takeaway of what the figure demonstrates."
        )
    else:
        prompt = (
            f"Examine this rendered PDF page (page {page_number}). "
            "ONLY describe actual scientific/technical visuals: figures, architecture diagrams, "
            "flowcharts, charts, plots, or photographs. "
            "COMPLETELY IGNORE body paragraphs (including the abstract), text tables, page headers/footers, "
            "publisher logos, journal banners, QR codes, and tiny icons. "
            "If there is NO actual figure, diagram, chart, plot, or photograph on this page, "
            "reply with ONLY the exact word: NO_VISUALS\n"
            "Otherwise, for each visual on the page:\n"
            "1. State its exact figure number, title, or caption if visible.\n"
            "2. List all labeled blocks, stages, components, axes, legends, and numeric values.\n"
            "3. Explain arrows, connections, and data/process flow step by step.\n"
            "4. Give a concise takeaway of what the visual demonstrates."
        )

    max_attempts = 1 + max(0, settings.VISION_MAX_RETRIES)
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        try:
            response = vision_client.chat.completions.create(
                model=settings.VISION_LLM_MODEL,
                temperature=0.0,
                max_tokens=settings.PDF_VISION_MAX_TOKENS,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                            },
                        ],
                    }
                ],
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            content = response.choices[0].message.content or ""
            cleaned = strip_thinking(content)
            stripped_check = cleaned.strip("`.* \n\r\t")
            is_no_visuals = (
                not stripped_check
                or bool(_NO_VISUALS_RE.match(stripped_check))
                or len(stripped_check) < _MIN_VISUAL_DESCRIPTION_CHARS
            )
            if is_no_visuals:
                logger.info(
                    "[PDF-Vision] Page %d -> SKIPPED (%d chars, preview=%r) in %.0fms (model=%s).",
                    page_number,
                    len(cleaned),
                    stripped_check[:80],
                    elapsed_ms,
                    settings.VISION_LLM_MODEL,
                )
                return ""
            logger.info(
                "[PDF-Vision] Page %d -> DESCRIBED (%d chars) in %.0fms (model=%s).",
                page_number,
                len(cleaned),
                elapsed_ms,
                settings.VISION_LLM_MODEL,
            )
            return cleaned
        except Exception as exc:
            last_error = exc
            logger.warning(
                "PDF vision failed for page %d (attempt %d/%d, model=%s): %s",
                page_number,
                attempt,
                max_attempts,
                settings.VISION_LLM_MODEL,
                exc,
            )
            if attempt < max_attempts:
                time.sleep(settings.VISION_RETRY_DELAY_SECONDS * attempt)

    logger.warning(
        "Skipping visual description for PDF page %d after %d failed attempts: %s",
        page_number,
        max_attempts,
        last_error,
    )
    return ""


def _extract_pdf_visual_sections(file_path: str) -> list[tuple[int, str]]:
    """Detect figure-bearing PDF pages, render via pypdfium2, and return (page_number, markdown) pairs."""
    if not (settings.VISION_ENABLED and settings.PDF_VISION_ENABLED):
        return []
    if get_sync_vision_client() is None:
        return []

    try:
        candidate_pages = _detect_pdf_figure_pages(file_path)
    except Exception as exc:
        logger.warning("PDF figure-page detection failed for '%s': %s", file_path, exc)
        return []

    if not candidate_pages:
        logger.info("No candidate figure pages detected in PDF '%s'.", file_path)
        return []

    logger.info(
        "Detected %d candidate figure page(s) in '%s': %s",
        len(candidate_pages),
        file_path,
        [p + 1 for p, _ in candidate_pages],
    )

    sections: list[tuple[int, str]] = []
    pdf_doc = None
    try:
        with _PDFIUM_LOCK:
            pdf_doc = pdfium.PdfDocument(file_path)
        for page_idx, has_large_image in candidate_pages:
            page_number = page_idx + 1
            t_render = time.perf_counter()
            try:
                image_b64 = _render_pdf_page_to_jpeg_base64(pdf_doc, page_idx)
                logger.info(
                    "[PDF-Vision] Rendered page %d in %.0fms (jpeg ~%d KB, has_large_image=%s).",
                    page_number,
                    (time.perf_counter() - t_render) * 1000,
                    (len(image_b64) * 3) // (4 * 1024),
                    has_large_image,
                )
            except Exception as exc:
                logger.warning("Failed to render PDF page %d of '%s': %s", page_number, file_path, exc)
                continue

            description = _describe_pdf_page_with_vision(
                page_number,
                image_b64,
                has_large_image=has_large_image,
            )
            if description:
                sections.append(
                    (page_number, f"### [Visual Description — Page {page_number}]\n\n{description}")
                )
    except Exception as exc:
        logger.warning("PDF visual rendering failed for '%s': %s", file_path, exc)
    finally:
        if pdf_doc is not None:
            with _PDFIUM_LOCK:
                pdf_doc.close()

    if sections:
        logger.info("Added %d PDF visual description section(s) for '%s'.", len(sections), file_path)
    return sections


def _extract_pdf_visual_descriptions(file_path: str) -> str:
    """Format PDF visual description sections as a single Markdown block."""
    sections = _extract_pdf_visual_sections(file_path)
    if not sections:
        return ""
    return "\n\n---\n\n" + "\n\n---\n\n".join(text for _, text in sections)


_VISUAL_SECTION_SPLIT_RE = re.compile(r"(?=^### \[Visual Description — Page \d+\])", flags=re.MULTILINE)


def _split_document_into_chunks(
    full_text: str,
    chunk_size: int,
    chunk_overlap: int,
    chunk_method: str,
) -> list[str]:
    """Chunk text while keeping each [Visual Description — Page N] section intact."""
    if chunk_method == "character":
        text_splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )
    else:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    parts = _VISUAL_SECTION_SPLIT_RE.split(full_text)
    if len(parts) == 1:
        return text_splitter.split_text(full_text)

    chunks: list[str] = []
    # Keep visual blocks up to 2x chunk_size intact so titles never separate from their body
    max_visual_chunk = max(chunk_size * 2, 1800)

    for part in parts:
        cleaned = part.strip().rstrip("-").strip()
        if not cleaned:
            continue
        if cleaned.startswith("### [Visual Description — Page "):
            if len(cleaned) <= max_visual_chunk:
                chunks.append(cleaned)
            else:
                header = cleaned.splitlines()[0]
                body = cleaned[len(header):].lstrip("\r\n")
                header_prefix = f"{header}\n\n"
                cont_prefix = f"{header} (continued)\n\n"
                reserved = max(len(header_prefix), len(cont_prefix))
                body_limit = max(200, max_visual_chunk - reserved)
                body_overlap = min(chunk_overlap, max(0, body_limit // 4))
                # Always use RecursiveCharacterTextSplitter so long visual paragraphs stay length-bounded
                visual_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=body_limit,
                    chunk_overlap=body_overlap,
                    length_function=len,
                    is_separator_regex=False,
                )
                sub_bodies = visual_splitter.split_text(body) if body else [""]
                for idx, sub_body in enumerate(sub_bodies):
                    prefix = header_prefix if idx == 0 else cont_prefix
                    chunks.append(f"{prefix}{sub_body}".strip())
        else:
            chunks.extend(text_splitter.split_text(cleaned))

    return chunks


_SHADOW_GLYPH_RE = re.compile(r"(.)\1(.)\2(.)\3")
_PROSE_SPACE_RATIO_THRESHOLD = 0.11


def _text_space_ratio(text: str) -> float:
    """Measure spaces per char on non-table prose lines to detect collapsed PDF word spacing."""
    prose_lines = [
        line.strip()
        for line in (text or "").splitlines()
        if line.strip() and not line.lstrip().startswith("|") and not set(line.strip()) <= set("-| :")
    ]
    prose = " ".join(prose_lines)
    if len(prose) < 40:
        return 1.0
    return prose.count(" ") / len(prose)


def _has_shadow_glyph_noise(text: str) -> bool:
    """Detect fake-bold doubled glyphs common in Elsevier/IEEE PDFs (e.g. 'TTaabb', '©©2200')."""
    sample = (text or "")[:12000]
    matches = _SHADOW_GLYPH_RE.findall(sample)
    # Require several distinct non-space/non-dash triples to avoid matching table borders or ellipses
    real_triples = [
        m for m in matches if all(ch not in " \t\r\n-_=.|*" for ch in m)
    ]
    return len(real_triples) >= 2


def _normalize_pdf_text(text: str) -> str:
    """Normalize line endings, collapse consecutive duplicate lines, and compact blank lines."""
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    out_lines: list[str] = []
    prev_non_empty: str | None = None
    blank_run = 0

    for line in normalized.splitlines():
        stripped = line.strip()
        if not stripped:
            blank_run += 1
            if blank_run <= 2:
                out_lines.append("")
            continue
        blank_run = 0
        if stripped == prev_non_empty and len(stripped) > 20:
            continue
        out_lines.append(line.rstrip())
        prev_non_empty = stripped

    return "\n".join(out_lines).strip()


def _extract_pdf_text_pdfium(file_path: str) -> str:
    """Extract PDF text using PDFium (stronger two-column spacing than pdfplumber/pdfminer)."""
    pages_text: list[str] = []
    pdf_doc = None
    try:
        with _PDFIUM_LOCK:
            pdf_doc = pdfium.PdfDocument(file_path)
            page_count = len(pdf_doc)
        for page_idx in range(page_count):
            with _PDFIUM_LOCK:
                page = pdf_doc[page_idx]
                textpage = None
                try:
                    textpage = page.get_textpage()
                    page_text = textpage.get_text_range() or ""
                finally:
                    if textpage is not None:
                        textpage.close()
                    page.close()
            cleaned = page_text.strip()
            if cleaned:
                pages_text.append(cleaned)
    finally:
        if pdf_doc is not None:
            with _PDFIUM_LOCK:
                pdf_doc.close()
    return "\n\n".join(pages_text).strip()


def _extract_pdf_text_clean(file_path: str) -> str:
    """Extract PDF text via MarkItDown, switching to PDFium when academic two-column spacing degrades."""
    text_converter = _build_md_converter(use_vision=False)
    result = text_converter.convert(file_path)
    md_text = (result.text_content or "").strip()

    md_ratio = _text_space_ratio(md_text)
    md_shadow = _has_shadow_glyph_noise(md_text)
    if md_ratio >= _PROSE_SPACE_RATIO_THRESHOLD and not md_shadow:
        return _normalize_pdf_text(md_text)

    try:
        pdfium_text = _extract_pdf_text_pdfium(file_path)
    except Exception as exc:
        logger.warning("[PDF-Text] PDFium fallback failed for '%s': %s", file_path, exc)
        return _normalize_pdf_text(md_text)

    pdfium_ratio = _text_space_ratio(pdfium_text)
    pdfium_shadow = _has_shadow_glyph_noise(pdfium_text)
    use_pdfium = bool(pdfium_text) and (
        pdfium_ratio > md_ratio + 0.015 or (md_shadow and not pdfium_shadow and pdfium_ratio >= md_ratio)
    )

    if use_pdfium:
        logger.info(
            "[PDF-Text] Using PDFium for '%s' (md_space=%.3f -> pdfium_space=%.3f | shadow=%s -> %s).",
            file_path,
            md_ratio,
            pdfium_ratio,
            md_shadow,
            pdfium_shadow,
        )
        return _normalize_pdf_text(pdfium_text)

    logger.info(
        "[PDF-Text] Keeping MarkItDown for '%s' (md_space=%.3f | pdfium_space=%.3f | shadow=%s).",
        file_path,
        md_ratio,
        pdfium_ratio,
        md_shadow,
    )
    return _normalize_pdf_text(md_text)


def _convert_with_vision_retry(file_path: str, file_type: str) -> str:
    """Convert a file using MarkItDown with vision retries and text-only fallback.

    - PDFs: MarkItDown extracts text/tables (with PDFium fallback for squished two-column
      academic layouts); smart page rendering adds Vision LLM descriptions for pages
      containing images, captions, or vector diagrams.
    - Standalone images: retry up to VISION_MAX_RETRIES times, then raise an error.
    - Other documents: warn, retry up to VISION_MAX_RETRIES times, then fall back to
      text-only MarkItDown extraction so the upload still succeeds.
    """
    if file_type == "application/pdf":
        base_text = _extract_pdf_text_clean(file_path)
        visual_text = _extract_pdf_visual_descriptions(file_path)
        return (base_text + visual_text).strip()

    is_image = file_type in IMAGE_TYPES
    vision_enabled = settings.VISION_ENABLED and bool(settings.VISION_LLM_MODEL.strip())

    if is_image and not vision_enabled:
        raise ValueError(
            "Image upload requires a Vision LLM, but VISION_ENABLED is false or VISION_LLM_MODEL is empty."
        )

    if vision_enabled:
        max_attempts = 1 + max(0, settings.VISION_MAX_RETRIES)
        md_converter = _build_md_converter(use_vision=True)
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                result = md_converter.convert(file_path)
                return result.text_content.strip()
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Vision extraction failed for '%s' (attempt %d/%d, model=%s): %s",
                    file_path,
                    attempt,
                    max_attempts,
                    settings.VISION_LLM_MODEL,
                    exc,
                )
                if attempt < max_attempts:
                    delay = settings.VISION_RETRY_DELAY_SECONDS * attempt
                    time.sleep(delay)

        if is_image:
            raise RuntimeError(
                f"Vision extraction failed for image after {max_attempts} attempts "
                f"(model='{settings.VISION_LLM_MODEL}'): {last_error}"
            ) from last_error

        logger.warning(
            "Falling back to text-only extraction for '%s' after %d failed vision attempts.",
            file_path,
            max_attempts,
        )

    # Text-only conversion (default when vision is disabled or after fallback)
    text_converter = _build_md_converter(use_vision=False)
    result = text_converter.convert(file_path)
    return result.text_content.strip()


def extract_text_from_file(file_path: str, file_type: str) -> str:
    """Convert any uploaded document to structured Markdown for RAG-optimized chunking.

    Uses Microsoft's MarkItDown to parse layout, tables, headers, and multi-column formats.
    When VISION_ENABLED is true:
    - Standalone images & supported Office visuals go through MarkItDown + Vision LLM.
    - PDFs run smart figure-page detection (pdfplumber) + page rendering (pypdfium2) + Vision LLM.
    """
    if file_type not in SUPPORTED_TYPES:
        raise ValueError(
            f"Unsupported file type: {file_type}. Supported types: {', '.join(sorted(SUPPORTED_TYPES))}"
        )

    text = _convert_with_vision_retry(file_path, file_type)
    if not text:
        raise ValueError("No text could be extracted from the file. It may be empty or corrupted.")

    return text


async def process_document(
    db: AsyncSession,
    dataset_id: int,
    file_name: str,
    file_path: str,
    file_type: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
    chunk_method: str = "recursive",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
):
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"Chunk overlap ({chunk_overlap}) must be strictly smaller than chunk size ({chunk_size})."
        )

    # 1. Create DB Document
    db_doc = Document(
        dataset_id=dataset_id,
        file_name=file_name,
        file_type=file_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_method=chunk_method,
        embedding_model=embedding_model,
    )
    db.add(db_doc)
    await db.commit()
    await db.refresh(db_doc)

    try:
        t_start = time.perf_counter()
        logger.info(
            "[Ingest] Start file=%r | type=%s | dataset=%s | chunk=%d/%d (%s) | emb=%s",
            file_name,
            file_type,
            dataset_id,
            chunk_size,
            chunk_overlap,
            chunk_method,
            embedding_model,
        )

        # 2. Extract Text + Visual Descriptions in worker thread so event loop stays responsive
        t_ext = time.perf_counter()
        full_text = await asyncio.to_thread(extract_text_from_file, file_path, file_type)
        logger.info(
            "[Ingest] Extracted %d chars from %r in %.0fms.",
            len(full_text),
            file_name,
            (time.perf_counter() - t_ext) * 1000,
        )

        # 3. Chunking (keeps each [Visual Description — Page N] intact with its title)
        chunks = _split_document_into_chunks(full_text, chunk_size, chunk_overlap, chunk_method)
        visual_chunk_count = sum(1 for c in chunks if c.startswith("### [Visual Description — Page "))
        logger.info(
            "[Ingest] Created %d chunk(s) (%d visual) for %r.",
            len(chunks),
            visual_chunk_count,
            file_name,
        )

        if not chunks:
            return db_doc

        # 4. Generate Embeddings
        t_emb = time.perf_counter()
        batch_size = 100
        points = []
        chunk_metadata_list = []

        for i in range(0, len(chunks), batch_size):
            chunk_batch = chunks[i : i + batch_size]
            embeddings = await generate_embeddings(chunk_batch, model_name=embedding_model)

            for j, text_chunk in enumerate(chunk_batch):
                global_idx = i + j
                qdrant_id = str(uuid.uuid4())

                chunk_meta = ChunkMetadata(
                    document_id=db_doc.id,
                    qdrant_point_id=qdrant_id,
                    chunk_index=global_idx,
                    text_content=text_chunk,
                )
                chunk_metadata_list.append(chunk_meta)

                points.append(
                    PointStruct(
                        id=qdrant_id,
                        vector=embeddings[j],
                        payload={
                            "dataset_id": dataset_id,
                            "document_id": db_doc.id,
                            "file_name": file_name,
                            "chunk_index": global_idx,
                            "text": text_chunk,
                        },
                    )
                )

        # 5. Save to Postgres
        db.add_all(chunk_metadata_list)
        await db.commit()

        # 6. Save to Qdrant
        await vector_store.initialize_collection(embedding_model)
        await vector_store.upsert_points(points, embedding_model)

        logger.info(
            "[Ingest] Done file=%r | doc_id=%s | chunks=%d | emb+upsert=%.0fms | total=%.0fms",
            file_name,
            db_doc.id,
            len(chunks),
            (time.perf_counter() - t_emb) * 1000,
            (time.perf_counter() - t_start) * 1000,
        )
        return db_doc

    except Exception as e:
        # Rollback the document creation if anything fails
        await db.delete(db_doc)
        await db.commit()
        raise e
