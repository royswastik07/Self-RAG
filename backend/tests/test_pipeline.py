"""Automated unit tests for the Self-RAG local Ollama & multimodal pipeline.

Run with pytest (recommended):
    cd backend && pytest tests/test_pipeline.py
Or directly without pytest installed:
    cd backend && python tests/test_pipeline.py
"""

import asyncio
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import APIConnectionError
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.config import Settings, settings
from services import ingestion, memory
from services.llm_client import (
    _InlineThinkSplitter,
    _make_schema_strict,
    chat_completion,
    check_llm_health,
    extract_json_object,
    stream_chat_completion,
    strip_code_fences,
    strip_thinking,
    structured_completion,
)
from services.reflection import QueryRewriteOutput, ReflectionOutput, reflection_service


def test_config_defaults():
    with patch.dict(os.environ, {}, clear=True):
        isolated = Settings(_env_file=None)
    assert isolated.LLM_BASE_URL == "http://localhost:11434/v1"
    assert isolated.LLM_MODEL == "qwen3:4b"
    assert isolated.LLM_DISABLE_THINKING is False
    assert isolated.REFLECTION_DISABLE_THINKING is True
    assert isolated.MEMORY_DISABLE_THINKING is True
    assert isolated.VISION_ENABLED is True
    assert isolated.VISION_LLM_MODEL == "qwen2.5vl:3b"
    assert isolated.EMBEDDING_DEVICE == "cpu"
    assert isolated.RERANKER_DEVICE == "cuda"
    assert isolated.RERANKER_FP16 is True
    assert isolated.HYBRID_SEARCH_ENABLED is True
    assert isolated.RRF_K == 60
    assert isolated.PRE_GEN_REWRITE_ENABLED is True
    assert isolated.VISION_MAX_RETRIES >= 1


def test_strip_thinking_and_preserves_code_blocks():
    raw = "<think>Let me analyze\nstep 1</think>\nHere is code:\n```python\nprint('hi')\n```"
    cleaned = strip_thinking(raw)
    assert "<think>" not in cleaned
    assert "```python" in cleaned
    assert "print('hi')" in cleaned

    truncated = "Answer start <think>unclosed reasoning"
    assert strip_thinking(truncated) == "Answer start"


def test_strip_code_fences():
    assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences('```\n{"a": 1}\n```') == '{"a": 1}'


def test_extract_json_object():
    assert extract_json_object('{"supported": true}') == {"supported": True}

    raw = (
        "<think>Thinking about {draft} vs context</think>\n"
        "```json\n"
        '{"supported": true, "confidence": 0.9, "retrieve_again": false, "new_query": "", "reason": "ok {exact}"}\n'
        "```"
    )
    parsed = extract_json_object(raw)
    assert parsed["supported"] is True
    assert parsed["reason"] == "ok {exact}"

    prose = 'Not {"supported": false}. Final output: {"supported": true, "reason": "done"} Thanks!'
    assert extract_json_object(prose) == {"supported": True, "reason": "done"}

    # Stray quotation mark in prose BEFORE JSON object must not break scanning
    assert extract_json_object('The screen is 6" wide. {"width": 6}') == {"width": 6}
    assert extract_json_object('Note "x": {"nested": {"quote": "a\\"b"}}') == {"nested": {"quote": 'a"b'}}

    for bad in ["", "<think>only thinking", '["a", "b"]', "no json here"]:
        try:
            extract_json_object(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass


def test_inline_think_splitter_across_boundaries():
    splitter = _InlineThinkSplitter()
    pieces = ["Hello ", "<thi", "nk>secret ", "reason", "</th", "ink>", "World!"]
    events = []
    for p in pieces:
        events.extend(splitter.feed(p))
    events.extend(splitter.flush())

    thinking = "".join(text for kind, text in events if kind == "thinking")
    content = "".join(text for kind, text in events if kind == "content")
    assert thinking == "secret reason"
    assert content == "Hello World!"


def test_schema_strict():
    schema = _make_schema_strict(ReflectionOutput.model_json_schema())
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"supported", "confidence", "retrieve_again", "new_query", "reason"}


def test_reflection_and_pregen_rewrite():
    async def _run():
        # Contradictory model output (supported=True & retrieve_again=True) is normalized
        mock_result = ReflectionOutput(
            supported=True,
            confidence=0.95,
            retrieve_again=True,
            new_query="unused query",
            reason="Directly supported",
        )
        with patch("services.reflection.structured_completion", new=AsyncMock(return_value=mock_result)):
            res = await reflection_service.evaluate_and_reflect("q", "ctx", "ans")
        assert res["supported"] is True
        assert res["retrieve_again"] is False
        assert res["new_query"] == ""

        # Parse error returns safe fallback
        with patch("services.reflection.structured_completion", new=AsyncMock(side_effect=ValueError("bad json"))):
            res = await reflection_service.evaluate_and_reflect("q", "ctx", "ans")
        assert res["supported"] is False
        assert res["confidence"] == 0.0
        assert "bad json" in res["reason"]

        # Connectivity RuntimeError propagates so routes.py returns HTTP 503
        with patch("services.reflection.structured_completion", new=AsyncMock(side_effect=RuntimeError("ollama down"))):
            try:
                await reflection_service.evaluate_and_reflect("q", "ctx", "ans")
                raise AssertionError("Expected RuntimeError to propagate")
            except RuntimeError as exc:
                assert "ollama down" in str(exc)

        # Pre-gen query rewrite gate uses disable_thinking=True
        rw_out = QueryRewriteOutput(new_query="YOLOv11 CapsNet methodology", reason="Add domain terms")
        with patch("services.reflection.structured_completion", new=AsyncMock(return_value=rw_out)) as mock_sc:
            rw = await reflection_service.rewrite_query_for_retrieval("explain methodology", "mem", "prev")
        assert rw["new_query"] == "YOLOv11 CapsNet methodology"
        assert mock_sc.await_args.kwargs["disable_thinking"] is True

        with patch("services.reflection.structured_completion", new=AsyncMock(side_effect=ValueError("bad json"))):
            rw_bad = await reflection_service.rewrite_query_for_retrieval("explain methodology")
        assert rw_bad["new_query"] == ""

        with patch("services.reflection.structured_completion", new=AsyncMock(side_effect=RuntimeError("ollama down"))):
            try:
                await reflection_service.rewrite_query_for_retrieval("explain methodology")
                raise AssertionError("Expected RuntimeError to propagate from rewrite")
            except RuntimeError as exc:
                assert "ollama down" in str(exc)

    asyncio.run(_run())


def test_structured_completion_fallback_and_truncation_recovery():
    async def _run():
        bad_resp = SimpleNamespace(
            model="qwen3:4b",
            choices=[SimpleNamespace(message=SimpleNamespace(content="Oops no json"), finish_reason="stop")],
        )
        good_resp = SimpleNamespace(
            model="qwen3:4b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            "<think>check</think>\n```json\n"
                            '{"supported": true, "confidence": 0.88, "retrieve_again": false, "new_query": "", "reason": "ok"}'
                            "\n```"
                        )
                    ),
                    finish_reason="stop",
                )
            ],
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=[bad_resp, good_resp])))
        )
        with patch("services.llm_client.get_async_llm_client", return_value=fake_client):
            parsed = await structured_completion(
                [{"role": "user", "content": "test"}],
                ReflectionOutput,
                schema_name="self_rag_reflection",
            )
        assert parsed.supported is True
        assert parsed.confidence == 0.88
        assert fake_client.chat.completions.create.await_count == 2
        for call in fake_client.chat.completions.create.await_args_list:
            assert "extra_body" not in call.kwargs

        # Truncation during reasoning switches remaining attempts to reasoning_effort='none'
        truncated_resp = SimpleNamespace(
            model="qwen3:4b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="", reasoning_content="very long thoughts..."),
                    finish_reason="length",
                )
            ],
        )
        recovered_resp = SimpleNamespace(
            model="qwen3:4b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"supported": true, "confidence": 0.9, "retrieve_again": false, "new_query": "", "reason": "ok"}'
                    ),
                    finish_reason="stop",
                )
            ],
        )
        fake_client_trunc = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(side_effect=[truncated_resp, recovered_resp]))
            )
        )
        with patch("services.llm_client.get_async_llm_client", return_value=fake_client_trunc):
            parsed2 = await structured_completion(
                [{"role": "user", "content": "test"}],
                ReflectionOutput,
                schema_name="self_rag_reflection",
            )
        assert parsed2.supported is True
        assert fake_client_trunc.chat.completions.create.await_args_list[1].kwargs["extra_body"] == {
            "reasoning_effort": "none"
        }

    asyncio.run(_run())


def test_chat_completion_recovery_streaming_and_health():
    async def _run():
        inline_trunc = SimpleNamespace(
            model="qwen3:4b",
            choices=[SimpleNamespace(message=SimpleNamespace(content="<think>unfinished reasoning"), finish_reason="length")],
        )
        ok_reply = SimpleNamespace(
            model="qwen3:4b",
            choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered answer."), finish_reason="stop")],
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=[inline_trunc, ok_reply])))
        )
        with patch("services.llm_client.get_async_llm_client", return_value=fake_client):
            ans = await chat_completion([{"role": "user", "content": "hi"}])
        assert ans == "Recovered answer."

        conn_err = APIConnectionError(request=httpx.Request("POST", "http://localhost:11434/v1/chat/completions"))
        fake_client_err = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=[inline_trunc, conn_err])))
        )
        with patch("services.llm_client.get_async_llm_client", return_value=fake_client_err):
            try:
                await chat_completion([{"role": "user", "content": "hi"}])
                raise AssertionError("Expected RuntimeError on retry connection error")
            except RuntimeError as exc:
                assert "Could not reach LLM server" in str(exc)

        fake_client_empty = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=[inline_trunc, inline_trunc])))
        )
        with patch("services.llm_client.get_async_llm_client", return_value=fake_client_empty):
            try:
                await chat_completion([{"role": "user", "content": "hi"}])
                raise AssertionError("Expected RuntimeError on repeated truncation")
            except RuntimeError as exc:
                assert "truncated at max_tokens" in str(exc)

        # Streaming separates reasoning_content and inline <think> deltas cleanly,
        # and explicitly closes the provider stream when the consumer stops early.
        stream_closed = False

        class FakeAsyncStream:
            def __init__(self, items):
                self._items = iter(items)

            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    return next(self._items)
                except StopIteration as exc:
                    raise StopAsyncIteration from exc

            async def close(self):
                nonlocal stream_closed
                stream_closed = True

        stream_items = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content="plan ", content=None), finish_reason=None)]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content="<think>more</think>Final "), finish_reason=None)]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content="answer."), finish_reason="stop")]),
        ]
        fake_stream_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=FakeAsyncStream(stream_items))))
        )
        with patch("services.llm_client.get_async_llm_client", return_value=fake_stream_client):
            collected = [item async for item in stream_chat_completion([{"role": "user", "content": "hi"}])]
        assert "".join(t for k, t in collected if k == "thinking") == "plan more"
        assert "".join(t for k, t in collected if k == "content") == "Final answer."
        assert stream_closed is True

        # Whitespace-only content before unclosed <think> on length limit triggers recovery
        ws_trunc_items = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content="\n<think>unfinished"), finish_reason="length")]),
        ]
        ws_ok_items = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content="Recovered stream."), finish_reason="stop")]),
        ]
        fake_ws_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(side_effect=[FakeAsyncStream(ws_trunc_items), FakeAsyncStream(ws_ok_items)])
                )
            )
        )
        with patch("services.llm_client.get_async_llm_client", return_value=fake_ws_client):
            ws_collected = [item async for item in stream_chat_completion([{"role": "user", "content": "hi"}])]
        assert "".join(t for k, t in ws_collected if k == "content").strip() == "Recovered stream."
        assert fake_ws_client.chat.completions.create.await_count == 2

        # check_llm_health validates vision separately when same URL uses different API keys
        seen_auth_headers: list[str] = []

        class FakeHttpClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def get(self, url, headers=None):
                seen_auth_headers.append((headers or {}).get("Authorization", ""))
                resp = MagicMock()
                resp.raise_for_status.return_value = None
                resp.json.return_value = {"data": [{"id": "qwen3:4b"}, {"id": "qwen2.5vl:3b"}]}
                return resp

        with (
            patch.object(settings, "LLM_BASE_URL", "http://localhost:11434/v1"),
            patch.object(settings, "LLM_API_KEY", "text-key"),
            patch.object(settings, "VISION_BASE_URL", "http://localhost:11434/v1"),
            patch.object(settings, "VISION_API_KEY", "vision-key"),
            patch("services.llm_client.httpx.AsyncClient", FakeHttpClient),
        ):
            health = await check_llm_health()
        assert health["configured_llm_present"] is True
        assert health["configured_vision_present"] is True
        assert seen_auth_headers == ["Bearer text-key", "Bearer vision-key"]

    asyncio.run(_run())


def test_pdf_text_spacing_and_normalization():
    squished = "samples.Thisworkpresentsathree-stagehybridmodelcombiningYouOnlyLookOnce" * 2
    spaced = "This work presents a three-stage hybrid model combining You Only Look Once for detection."
    assert ingestion._text_space_ratio(squished) < ingestion._PROSE_SPACE_RATIO_THRESHOLD
    assert ingestion._text_space_ratio(spaced) > ingestion._PROSE_SPACE_RATIO_THRESHOLD

    assert ingestion._has_shadow_glyph_noise("TTaabbllee AA..11 ©©22002255") is True
    assert ingestion._has_shadow_glyph_noise("Normal academic prose without doubled glyphs.") is False

    # Normalization preserves legitimate repeated rows while collapsing excessive blank lines
    normalized = ingestion._normalize_pdf_text("Widget A 1 USD 10.00\r\nWidget A 1 USD 10.00\r\n\r\n\r\n\r\nNext")
    assert normalized.count("Widget A 1 USD 10.00") == 2
    assert "\r" not in normalized
    assert "\n\n\n\n" not in normalized

    # _extract_pdf_text_clean switches to PDFium when MarkItDown prose spacing collapses
    fake_md = MagicMock()
    fake_md.convert.return_value = SimpleNamespace(text_content=squished)
    with (
        patch("services.ingestion._build_md_converter", return_value=fake_md),
        patch("services.ingestion._extract_pdf_text_pdfium", return_value=spaced),
    ):
        assert ingestion._extract_pdf_text_clean("paper.pdf") == spaced


def test_ingestion_vision_rendering_and_chunking():
    vision_conv = MagicMock()
    vision_conv.convert.side_effect = RuntimeError("ollama timeout")
    text_conv = MagicMock()
    text_conv.convert.return_value = SimpleNamespace(text_content="  text fallback content  ")

    def fake_builder(use_vision=True):
        return vision_conv if use_vision else text_conv

    with (
        patch.object(settings, "VISION_RETRY_DELAY_SECONDS", 0.0),
        patch.object(settings, "VISION_MAX_RETRIES", 2),
        patch("services.ingestion._build_md_converter", side_effect=fake_builder),
    ):
        out = ingestion.extract_text_from_file(
            "deck.pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )
    assert out == "text fallback content"
    assert vision_conv.convert.call_count == 3
    assert text_conv.convert.call_count == 1

    # PDF path combines clean text extraction + visual description block
    with (
        patch("services.ingestion._extract_pdf_text_clean", return_value="Paper body text."),
        patch(
            "services.ingestion._extract_pdf_visual_descriptions",
            return_value="\n\n---\n\n### [Visual Description — Page 4]\n\nFig. 2 YOLO-CapsNet pipeline.",
        ),
    ):
        pdf_out = ingestion.extract_text_from_file("paper.pdf", "application/pdf")
    assert "Paper body text." in pdf_out
    assert "### [Visual Description — Page 4]" in pdf_out

    # Punctuated NO_VISUALS or tiny fragment is skipped; has_large_image omits NO_VISUALS bailout
    fake_vclient = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=MagicMock())))
    for short_reply in ["<think>plain</think>\nNO_VISUALS", "NO_VISUALS.", "**NO_VISUALS**", "No visuals found", "tiny"]:
        fake_vclient.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=short_reply))])
        ]
        with patch("services.ingestion.get_sync_vision_client", return_value=fake_vclient):
            assert ingestion._describe_pdf_page_with_vision(1, "abc") == ""

    fake_vclient.chat.completions.create.reset_mock()
    ok_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Fig. 2: Proposed YOLO-CapsNet Hybrid Model shows YOLOv11 -> Cropped ROI -> CapsNet."
                )
            )
        ]
    )
    fake_vclient.chat.completions.create.side_effect = [RuntimeError("transient"), ok_resp]
    with (
        patch.object(settings, "VISION_RETRY_DELAY_SECONDS", 0.0),
        patch.object(settings, "VISION_MAX_RETRIES", 2),
        patch("services.ingestion.get_sync_vision_client", return_value=fake_vclient),
    ):
        desc = ingestion._describe_pdf_page_with_vision(4, "abc", has_large_image=True)
    assert "YOLO-CapsNet" in desc
    assert fake_vclient.chat.completions.create.call_count == 2
    sent_prompt = fake_vclient.chat.completions.create.call_args.kwargs["messages"][0]["content"][0]["text"]
    assert "NO_VISUALS" not in sent_prompt

    # Standalone image raises RuntimeError after retries
    vision_conv.convert.reset_mock()
    text_conv.convert.reset_mock()
    with (
        patch.object(settings, "VISION_RETRY_DELAY_SECONDS", 0.0),
        patch.object(settings, "VISION_MAX_RETRIES", 1),
        patch("services.ingestion._build_md_converter", side_effect=fake_builder),
    ):
        try:
            ingestion.extract_text_from_file("chart.png", "image/png")
            raise AssertionError("Expected RuntimeError for standalone image failure")
        except RuntimeError as exc:
            assert "Vision extraction failed for image" in str(exc)
    assert vision_conv.convert.call_count == 2
    assert text_conv.convert.call_count == 0

    # Visual chunk stays intact up to 2x chunk_size; character overflow still uses recursive splitting
    fig_body = "Fig. 2: Proposed YOLO-CapsNet Hybrid Model. " + ("Stage flow details. " * 60)
    chunks = ingestion._split_document_into_chunks(
        f"Body.\n\n---\n\n### [Visual Description — Page 4]\n\n{fig_body}",
        chunk_size=1000,
        chunk_overlap=200,
        chunk_method="recursive",
    )
    visual_chunks = [c for c in chunks if "### [Visual Description — Page 4]" in c]
    assert len(visual_chunks) == 1

    ov_chunks = ingestion._split_document_into_chunks(
        f"Intro.\n\n---\n\n### [Visual Description — Page 5]\n\n{'word ' * 550}",
        chunk_size=1000,
        chunk_overlap=200,
        chunk_method="character",
    )
    vis_ov = [c for c in ov_chunks if c.startswith("### [Visual Description — Page 5]")]
    assert len(vis_ov) >= 2
    assert "(continued)" in vis_ov[1]
    assert all(len(c) <= 2000 for c in vis_ov)
    assert len(vis_ov[0]) > 100

    # Bounded scale computed BEFORE PDFium allocates the bitmap
    fake_bitmap = MagicMock()
    fake_bitmap.to_pil.return_value = Image.new("RGB", (1600, 1600))
    fake_page = MagicMock()
    fake_page.get_size.return_value = (14400, 14400)
    fake_page.render.return_value = fake_bitmap
    fake_pdf = MagicMock()
    fake_pdf.__getitem__.return_value = fake_page
    assert ingestion._render_pdf_page_to_jpeg_base64(fake_pdf, 0)
    assert fake_page.render.call_args.kwargs["scale"] <= 1600 / 14400 + 1e-9
    fake_bitmap.close.assert_called_once()
    fake_page.close.assert_called_once()


def test_memory_preserves_state_and_caps_prompt():
    async def _run():
        fake_msg = SimpleNamespace(user_query="Q", final_answer="A" * 2000)
        fake_scalars = MagicMock()
        fake_scalars.all.return_value = [fake_msg]
        fake_result = MagicMock()
        fake_result.scalars.return_value = fake_scalars
        fake_db = SimpleNamespace(execute=AsyncMock(return_value=fake_result), commit=AsyncMock())
        fake_session = SimpleNamespace(
            id="sess-1",
            rolling_summary="Existing summary",
            entity_register=json.dumps({"Org": "Acme"}),
        )

        mock_chat = AsyncMock(side_effect=["   ", "not valid json"])
        with patch("services.memory.chat_completion", new=mock_chat):
            await memory._run_summarizer(fake_session, fake_db)

        assert fake_session.rolling_summary == "Existing summary"
        assert json.loads(fake_session.entity_register) == {"Org": "Acme"}
        assert mock_chat.await_count == 2
        for call in mock_chat.await_args_list:
            assert call.kwargs["disable_thinking"] is True
        # Answer text is capped inside the summarizer prompt to avoid repeat loops
        summary_prompt = mock_chat.await_args_list[0].kwargs["messages"][0]["content"]
        assert "A" * (memory.MAX_MEMORY_ANSWER_CHARS + 50) not in summary_prompt

    asyncio.run(_run())


def test_reranker_device_resolution_and_fp16_kwargs():
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = MagicMock()
    with patch.dict(sys.modules, {"sentence_transformers": fake_st}):
        sys.modules.pop("services.reranker", None)
        import services.reranker as r
        import torch
        import transformers

        with patch.object(torch.cuda, "is_available", return_value=False):
            assert r._resolve_reranker_device("cuda") == "cpu"
            assert r._build_model_kwargs("cpu") == {}
        with patch.object(torch.cuda, "is_available", return_value=True):
            assert r._resolve_reranker_device("cuda") == "cuda"
            assert r._resolve_reranker_device("auto") == "cuda"
            expected_key = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
            assert r._build_model_kwargs("cuda") == {expected_key: torch.float16}


def test_hybrid_bm25_and_rrf():
    from services.hybrid_search import bm25_rank_chunks, reciprocal_rank_fusion, tokenize_for_bm25

    tokens = tokenize_for_bm25("Explain ISO 27001 clause 7.3 and YOLO-CapsNet AP75 please")
    assert "27001" in tokens
    assert "7.3" in tokens
    assert "yolo-capsnet" in tokens
    assert "capsnet" in tokens
    assert "ap75" in tokens
    assert "please" not in tokens

    corpus = [
        {"key": "1_0", "text": "General overview of machine learning workflows in healthcare."},
        {"key": "1_1", "text": "Clause 7.3 Awareness requires personnel to know the information security policy."},
        {"key": "1_2", "text": "Table 3 reports AP50 of 95.68% and AP75 of 63.67% for the ProposedModel."},
    ]
    ranked = bm25_rank_chunks("ISO 27001 7.3 awareness", corpus, top_k=5)
    assert ranked[0][0] == "1_1"
    assert all(score > 0 for _, score in ranked)
    assert bm25_rank_chunks("completelyabsenttoken", corpus) == []

    # Document appearing in both dense and BM25 lists outranks single-list docs
    fused = reciprocal_rank_fusion(
        [["d1", "d2", "d3"], ["d3", "d4", "d1"]],
        k=60,
        weights=[1.0, 1.0],
    )
    top_two = {fused[0][0], fused[1][0]}
    assert top_two == {"d1", "d3"}
    assert fused[0][1] > fused[2][1]

    # Duplicates inside a single list are ignored
    fused_dedup = reciprocal_rank_fusion([["a", "a", "b"]], k=60)
    assert fused_dedup[0][0] == "a"
    assert abs(fused_dedup[0][1] - (1.0 / 61)) < 1e-12


def test_retrieval_service_hybrid_and_dataset_filter():
    async def _run():
        fake_st = types.ModuleType("sentence_transformers")
        fake_st.CrossEncoder = MagicMock()
        fake_st.SentenceTransformer = MagicMock()
        with patch.dict(sys.modules, {"sentence_transformers": fake_st}):
            sys.modules.pop("services.reranker", None)
            sys.modules.pop("services.retrieval", None)
            from services.retrieval import RetrievalService
            from services.vector_store import VectorStore

            # Verify VectorStore.search passes a dataset_id Filter instead of ignoring it
            vs = VectorStore()
            vs.client = MagicMock()
            col_list = SimpleNamespace(collections=[SimpleNamespace(name="documents")])
            vs.client.get_collections = AsyncMock(return_value=col_list)
            vs.client.query_points = AsyncMock(return_value=SimpleNamespace(points=[]))
            await vs.search([0.1, 0.2], limit=5, dataset_id=42)
            assert vs.client.query_points.await_args.kwargs["query_filter"] is not None

            # Verify hybrid retrieval rescues an exact-match BM25 chunk missed by dense search
            svc = RetrievalService()
            dense_point = SimpleNamespace(
                payload={"document_id": 1, "chunk_index": 0, "file_name": "paper.pdf", "text": "General lung CT text."}
            )
            bm25_corpus = [
                {"key": "1_0", "chunk_index": 0, "file_name": "paper.pdf", "text": "General lung CT text."},
                {"key": "1_5", "chunk_index": 5, "file_name": "paper.pdf", "text": "Clause 7.3 AP75 exact value 63.67%."},
            ]
            seen_texts: list[str] = []

            async def fake_rerank(query, texts, top_k=5):
                seen_texts.extend(texts)
                return [(i, 0.9 - i * 0.1) for i in range(min(top_k, len(texts)))]

            with (
                patch("services.retrieval.generate_embedding", new=AsyncMock(return_value=[0.1, 0.2])),
                patch("services.retrieval.vector_store.search", new=AsyncMock(return_value=[dense_point])),
                patch.object(svc, "_load_bm25_corpus", new=AsyncMock(return_value=bm25_corpus)),
                patch("services.retrieval.reranker_service.rerank", new=AsyncMock(side_effect=fake_rerank)),
            ):
                results = await svc.retrieve_and_rerank("AP75 7.3", dataset_id=1, db=MagicMock())

            assert any("63.67%" in t for t in seen_texts)
            assert len(results) == 2

    asyncio.run(_run())


def test_bib_preview_filter():
    # Mock CrossEncoder so CI never downloads the 2.2 GB reranker model just to test the regex
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = MagicMock()
    fake_st.SentenceTransformer = MagicMock()
    with patch.dict(sys.modules, {"sentence_transformers": fake_st}):
        sys.modules.pop("services.reranker", None)
        sys.modules.pop("services.retrieval", None)
        sys.modules.pop("api.routes", None)
        from api.routes import _BIB_PREVIEW_RE

    assert _BIB_PREVIEW_RE.search("[20] Huang,Y.S.,Chou,P.R.")
    assert _BIB_PREVIEW_RE.search("CCBY-NC-ND")
    assert _BIB_PREVIEW_RE.search("All rights reserved")
    assert not _BIB_PREVIEW_RE.search("Lung cancer detection using YOLOv11 and CapsNet")


def main():
    tests = [
        test_config_defaults,
        test_strip_thinking_and_preserves_code_blocks,
        test_strip_code_fences,
        test_extract_json_object,
        test_inline_think_splitter_across_boundaries,
        test_schema_strict,
        test_reflection_and_pregen_rewrite,
        test_structured_completion_fallback_and_truncation_recovery,
        test_chat_completion_recovery_streaming_and_health,
        test_pdf_text_spacing_and_normalization,
        test_ingestion_vision_rendering_and_chunking,
        test_memory_preserves_state_and_caps_prompt,
        test_reranker_device_resolution_and_fp16_kwargs,
        test_hybrid_bm25_and_rrf,
        test_retrieval_service_hybrid_and_dataset_filter,
        test_bib_preview_filter,
    ]
    for fn in tests:
        fn()
    print(f"ALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
