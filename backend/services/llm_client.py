import json
import logging
import re
import time
from typing import Any, AsyncIterator, Optional, Type, TypeVar

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    OpenAI,
)
from pydantic import BaseModel, ValidationError

from core.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)

_async_client: Optional[AsyncOpenAI] = None
_async_client_key: Optional[tuple[str, str, float]] = None

_sync_vision_client: Optional[OpenAI] = None
_sync_vision_client_key: Optional[tuple[str, str, float]] = None


def _effective_vision_base_url() -> str:
    return (settings.VISION_BASE_URL or settings.LLM_BASE_URL).strip()


def _effective_vision_api_key() -> str:
    return (settings.VISION_API_KEY or settings.LLM_API_KEY or "ollama").strip()


def get_async_llm_client() -> AsyncOpenAI:
    """Return a cached AsyncOpenAI client configured from settings."""
    global _async_client, _async_client_key
    base_url = settings.LLM_BASE_URL.strip()
    api_key = (settings.LLM_API_KEY or "ollama").strip()
    timeout = float(settings.LLM_TIMEOUT_SECONDS)
    key = (base_url, api_key, timeout)

    if _async_client is None or _async_client_key != key:
        _async_client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )
        _async_client_key = key
    return _async_client


def get_sync_vision_client() -> Optional[OpenAI]:
    """Return a cached sync OpenAI client for MarkItDown vision, or None if disabled."""
    global _sync_vision_client, _sync_vision_client_key
    if not settings.VISION_ENABLED or not settings.VISION_LLM_MODEL.strip():
        return None

    base_url = _effective_vision_base_url()
    api_key = _effective_vision_api_key()
    timeout = float(settings.VISION_TIMEOUT_SECONDS)
    key = (base_url, api_key, timeout)

    if _sync_vision_client is None or _sync_vision_client_key != key:
        # max_retries=0 so ingestion.py controls retry logging and text-only fallback
        _sync_vision_client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )
        _sync_vision_client_key = key
    return _sync_vision_client


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks (including an unclosed trailing block)."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def strip_code_fences(text: str) -> str:
    """Strip a surrounding markdown code fence if the whole string is fenced."""
    if not text:
        return ""
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _preview(text: str, limit: int = 240) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "..."


def _iter_balanced_json_objects(text: str) -> list[str]:
    """Find balanced top-level {...} substrings while respecting JSON strings/escapes."""
    candidates: list[str] = []
    depth = 0
    start: Optional[int] = None
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"' and depth > 0:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : idx + 1])
                start = None

    return candidates


def extract_json_object(raw: str) -> dict[str, Any]:
    """Extract and parse a JSON object from LLM output.

    Handles thinking tags, markdown code fences, and surrounding prose.
    Raises ValueError with a short preview if no valid JSON object is found.
    """
    cleaned = strip_code_fences(strip_thinking(raw))
    if not cleaned:
        raise ValueError("LLM returned empty content (possibly truncated during thinking).")

    # Fast path: the entire cleaned content is valid JSON
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}: {_preview(cleaned)}")
    except json.JSONDecodeError:
        pass

    # Fallback: scan balanced {...} spans (prefer latest valid dict when reasoning leaks prose)
    candidates = _iter_balanced_json_objects(cleaned)
    for candidate in reversed(candidates):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise ValueError(f"No valid JSON object found in LLM output: {_preview(cleaned)}")


def _make_schema_strict(node: Any) -> Any:
    """Recursively ensure object JSON schemas set additionalProperties=False."""
    if isinstance(node, dict):
        result = {k: _make_schema_strict(v) for k, v in node.items()}
        if result.get("type") == "object" and "properties" in result:
            result.setdefault("additionalProperties", False)
        return result
    if isinstance(node, list):
        return [_make_schema_strict(item) for item in node]
    return node


def _build_request_kwargs(
    messages: list[dict[str, Any]],
    *,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    response_format: Optional[dict[str, Any]] = None,
    disable_thinking: Optional[bool] = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model or settings.LLM_MODEL,
        "messages": messages,
        "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if response_format is not None:
        kwargs["response_format"] = response_format
    should_disable_thinking = settings.LLM_DISABLE_THINKING if disable_thinking is None else disable_thinking
    if should_disable_thinking:
        kwargs["extra_body"] = {"reasoning_effort": "none"}
    return kwargs


def _extract_message_details(response: Any, *, elapsed_ms: float = 0.0, tag: str = "chat") -> tuple[str, bool, bool]:
    """Return (content, hit_length_limit, has_reasoning) and log compact telemetry."""
    choice = response.choices[0]
    message = choice.message
    content = message.content or ""
    finish_reason = getattr(choice, "finish_reason", None)
    reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
    reasoning_chars = len(str(reasoning)) if reasoning else 0
    has_reasoning = reasoning_chars > 0
    hit_length_limit = finish_reason == "length"

    usage = getattr(response, "usage", None)
    prompt_toks = getattr(usage, "prompt_tokens", None) if usage else None
    comp_toks = getattr(usage, "completion_tokens", None) if usage else None
    tok_info = f" | tok={prompt_toks}->{comp_toks}" if (prompt_toks is not None or comp_toks is not None) else ""

    logger.info(
        "[LLM:%s] model=%s | %.0fms | finish=%s | content=%dch | reasoning=%dch%s",
        tag,
        getattr(response, "model", settings.LLM_MODEL),
        elapsed_ms,
        finish_reason,
        len(content),
        reasoning_chars,
        tok_info,
    )
    if hit_length_limit:
        logger.warning(
            "[LLM:%s] hit max_tokens limit (model=%s, content_chars=%d, has_reasoning=%s).",
            tag,
            getattr(response, "model", settings.LLM_MODEL),
            len(content),
            has_reasoning,
        )
    return content, hit_length_limit, has_reasoning


async def _create_completion(client: AsyncOpenAI, kwargs: dict[str, Any]) -> Any:
    """Call chat.completions.create with consistent connection/timeout error conversion."""
    try:
        return await client.chat.completions.create(**kwargs)
    except (APIConnectionError, APITimeoutError) as exc:
        raise RuntimeError(
            f"Could not reach LLM server at {settings.LLM_BASE_URL} "
            f"for model '{kwargs['model']}'. Ensure Ollama is running and the model is pulled."
        ) from exc


def _should_recover_from_truncation(
    raw_text: str,
    hit_limit: bool,
    has_reasoning: bool,
    keep_thinking: bool,
) -> bool:
    """Return True if a length-truncated response left no usable answer due to thinking."""
    if not hit_limit:
        return False
    cleaned = raw_text.strip() if keep_thinking else strip_thinking(raw_text)
    if cleaned:
        return False
    has_inline_thinking = "<think>" in (raw_text or "").lower()
    return has_reasoning or has_inline_thinking


async def chat_completion(
    messages: list[dict[str, Any]],
    *,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    response_format: Optional[dict[str, Any]] = None,
    keep_thinking: bool = False,
    disable_thinking: Optional[bool] = None,
) -> str:
    """Run an async chat completion against the configured OpenAI-compatible server."""
    client = get_async_llm_client()
    kwargs = _build_request_kwargs(
        messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,
        disable_thinking=disable_thinking,
    )

    t0 = time.perf_counter()
    response = await _create_completion(client, kwargs)

    raw_text, hit_limit, has_reasoning = _extract_message_details(
        response,
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        tag="chat",
    )
    thinking_already_disabled = settings.LLM_DISABLE_THINKING if disable_thinking is None else disable_thinking
    if (
        _should_recover_from_truncation(raw_text, hit_limit, has_reasoning, keep_thinking)
        and settings.STRUCTURED_DISABLE_THINKING_ON_TRUNCATION
        and not thinking_already_disabled
    ):
        logger.warning(
            "Thinking exhausted max_tokens with no usable content; retrying once with reasoning_effort='none'."
        )
        retry_kwargs = _build_request_kwargs(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            disable_thinking=True,
        )
        t1 = time.perf_counter()
        response = await _create_completion(client, retry_kwargs)
        raw_text, hit_limit, _ = _extract_message_details(
            response,
            elapsed_ms=(time.perf_counter() - t1) * 1000,
            tag="chat:no_think_retry",
        )

    final_text = raw_text.strip() if keep_thinking else strip_thinking(raw_text)
    if hit_limit and not final_text:
        raise RuntimeError(
            f"LLM response from model '{kwargs['model']}' was truncated at max_tokens "
            "before producing a usable answer."
        )
    return final_text


class _InlineThinkSplitter:
    """Incrementally splits inline <think>...</think> blocks across streamed chunks."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, text: str) -> list[tuple[str, str]]:
        self._buf += text
        out: list[tuple[str, str]] = []
        while self._buf:
            tag = self._CLOSE if self._in_think else self._OPEN
            kind = "thinking" if self._in_think else "content"
            idx = self._buf.lower().find(tag)
            if idx != -1:
                if idx > 0:
                    out.append((kind, self._buf[:idx]))
                self._buf = self._buf[idx + len(tag):]
                self._in_think = not self._in_think
                continue

            # Hold back any trailing suffix that could be a partial tag prefix
            max_prefix = min(len(tag) - 1, len(self._buf))
            hold = 0
            lower_buf = self._buf.lower()
            for k in range(max_prefix, 0, -1):
                if tag.startswith(lower_buf[-k:]):
                    hold = k
                    break

            emit_end = len(self._buf) - hold
            if emit_end > 0:
                out.append((kind, self._buf[:emit_end]))
                self._buf = self._buf[emit_end:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        kind = "thinking" if self._in_think else "content"
        rest, self._buf = self._buf, ""
        return [(kind, rest)]


async def stream_chat_completion(
    messages: list[dict[str, Any]],
    *,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    disable_thinking: Optional[bool] = None,
) -> AsyncIterator[tuple[str, str]]:
    """Stream (kind, delta) tuples where kind is 'thinking' or 'content'."""
    client = get_async_llm_client()
    thinking_already_disabled = settings.LLM_DISABLE_THINKING if disable_thinking is None else disable_thinking

    for attempt in range(2):
        use_disable = disable_thinking if attempt == 0 else True
        kwargs = _build_request_kwargs(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            disable_thinking=use_disable,
        )
        kwargs["stream"] = True

        t0 = time.perf_counter()
        content_chars = 0
        has_usable_content = False
        reasoning_chars = 0
        finish_reason: Optional[str] = None
        splitter = _InlineThinkSplitter()
        tag = "chat:stream" if attempt == 0 else "chat:stream_no_think_retry"

        stream = await _create_completion(client, kwargs)
        try:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason
                delta = choice.delta
                if delta is None:
                    continue

                reasoning_delta = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                if reasoning_delta:
                    text = str(reasoning_delta)
                    reasoning_chars += len(text)
                    yield ("thinking", text)

                content_delta = getattr(delta, "content", None)
                if content_delta:
                    for kind, piece in splitter.feed(str(content_delta)):
                        if not piece:
                            continue
                        if kind == "thinking":
                            reasoning_chars += len(piece)
                        else:
                            content_chars += len(piece)
                            if piece.strip():
                                has_usable_content = True
                        yield (kind, piece)

            for kind, piece in splitter.flush():
                if not piece:
                    continue
                if kind == "thinking":
                    reasoning_chars += len(piece)
                else:
                    content_chars += len(piece)
                    if piece.strip():
                        has_usable_content = True
                yield (kind, piece)
        except (APIConnectionError, APITimeoutError) as exc:
            raise RuntimeError(
                f"Lost connection to LLM server at {settings.LLM_BASE_URL} "
                f"while streaming model '{kwargs['model']}'."
            ) from exc
        finally:
            close_method = getattr(stream, "close", None) or getattr(stream, "aclose", None)
            if close_method is not None:
                await close_method()

        logger.info(
            "[LLM:%s] model=%s | %.0fms | finish=%s | content=%dch | reasoning=%dch",
            tag,
            kwargs["model"],
            (time.perf_counter() - t0) * 1000,
            finish_reason,
            content_chars,
            reasoning_chars,
        )

        if (
            attempt == 0
            and finish_reason == "length"
            and not has_usable_content
            and reasoning_chars > 0
            and settings.STRUCTURED_DISABLE_THINKING_ON_TRUNCATION
            and not thinking_already_disabled
        ):
            logger.warning(
                "Streamed thinking exhausted max_tokens with no usable content; retrying with reasoning_effort='none'."
            )
            continue

        if finish_reason == "length" and not has_usable_content:
            raise RuntimeError(
                f"LLM stream from model '{kwargs['model']}' was truncated at max_tokens "
                "before producing a usable answer."
            )
        break


async def structured_completion(
    messages: list[dict[str, Any]],
    schema_model: Type[T],
    *,
    schema_name: str,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    disable_thinking: Optional[bool] = None,
) -> T:
    """Run a chat completion and validate the result against a Pydantic schema.

    Uses a 3-tier strategy so thinking-enabled small local models work reliably:
    1. Strict OpenAI `json_schema` response_format
    2. `json_object` response_format + defensive extraction
    3. Plain prompt nudge + defensive extraction

    If a thinking-enabled attempt truncates with empty content, remaining fallback
    attempts automatically switch to reasoning_effort='none' so JSON completes cleanly.
    """
    client = get_async_llm_client()
    strict_schema = _make_schema_strict(schema_model.model_json_schema())
    schema_json_hint = json.dumps(strict_schema)

    attempts: list[tuple[str, Optional[dict[str, Any]], list[dict[str, Any]]]] = [
        (
            "json_schema",
            {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": strict_schema,
                },
            },
            messages,
        ),
        (
            "json_object",
            {"type": "json_object"},
            messages,
        ),
        (
            "plain_json_nudge",
            None,
            [
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a single valid JSON object matching this schema, "
                        f"with no extra prose:\n{schema_json_hint}"
                    ),
                },
            ],
        ),
    ]

    last_error: Optional[Exception] = None
    attempt_disable_thinking: Optional[bool] = disable_thinking

    for mode, response_format, attempt_messages in attempts:
        kwargs = _build_request_kwargs(
            attempt_messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            disable_thinking=attempt_disable_thinking,
        )
        t0 = time.perf_counter()
        try:
            response = await client.chat.completions.create(**kwargs)
        except (APIConnectionError, APITimeoutError) as exc:
            raise RuntimeError(
                f"Could not reach LLM server at {settings.LLM_BASE_URL} "
                f"for model '{kwargs['model']}'. Ensure Ollama is running and the model is pulled."
            ) from exc
        except (BadRequestError, APIStatusError) as exc:
            last_error = exc
            logger.warning(
                "Structured completion mode '%s' rejected for schema '%s': %s",
                mode,
                schema_name,
                exc,
            )
            continue

        raw_text, hit_limit, has_reasoning = _extract_message_details(
            response,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            tag=f"{schema_name}:{mode}",
        )
        if (
            _should_recover_from_truncation(raw_text, hit_limit, has_reasoning, keep_thinking=False)
            and settings.STRUCTURED_DISABLE_THINKING_ON_TRUNCATION
            and not attempt_disable_thinking
        ):
            logger.warning(
                "Structured completion '%s' exhausted max_tokens while thinking; "
                "switching remaining attempts to reasoning_effort='none'.",
                schema_name,
            )
            attempt_disable_thinking = True

        try:
            parsed = extract_json_object(raw_text)
            return schema_model.model_validate(parsed)
        except (ValueError, ValidationError) as exc:
            last_error = exc
            logger.warning(
                "Structured completion parse/validation failed (schema='%s', mode='%s'): %s | raw=%s",
                schema_name,
                mode,
                exc,
                _preview(raw_text),
            )

    raise ValueError(
        f"Failed to produce valid '{schema_name}' JSON after {len(attempts)} attempts: {last_error}"
    ) from last_error


def _model_present(target: str, available: list[str]) -> bool:
    if not target:
        return False
    target_norm = target.strip().lower()
    for name in available:
        avail_norm = name.strip().lower()
        if avail_norm == target_norm:
            return True
        if ":" not in target_norm and avail_norm == f"{target_norm}:latest":
            return True
    return False


async def check_llm_health(timeout_seconds: float = 5.0) -> dict[str, Any]:
    """Check whether the configured OpenAI-compatible server is reachable and has required models."""
    base_url = settings.LLM_BASE_URL.strip().rstrip("/")
    api_key = (settings.LLM_API_KEY or "ollama").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    result: dict[str, Any] = {
        "reachable": False,
        "base_url": base_url,
        "configured_llm_model": settings.LLM_MODEL,
        "configured_vision_model": settings.VISION_LLM_MODEL if settings.VISION_ENABLED else None,
        "thinking_enabled": not settings.LLM_DISABLE_THINKING,
        "vision_enabled": settings.VISION_ENABLED,
        "configured_llm_present": False,
        "configured_vision_present": False if settings.VISION_ENABLED else None,
        "available_models": [],
        "error": None,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.get(f"{base_url}/models", headers=headers)
            resp.raise_for_status()
            payload = resp.json()
            models = [
                item.get("id", "")
                for item in payload.get("data", [])
                if isinstance(item, dict) and item.get("id")
            ]
            result["reachable"] = True
            result["available_models"] = models
            result["configured_llm_present"] = _model_present(settings.LLM_MODEL, models)

            if settings.VISION_ENABLED:
                vision_base = _effective_vision_base_url().rstrip("/")
                v_key = _effective_vision_api_key()
                if vision_base == base_url and v_key == api_key:
                    vision_models = models
                else:
                    v_headers = {"Authorization": f"Bearer {v_key}"} if v_key else {}
                    v_resp = await client.get(f"{vision_base}/models", headers=v_headers)
                    v_resp.raise_for_status()
                    v_payload = v_resp.json()
                    vision_models = [
                        item.get("id", "")
                        for item in v_payload.get("data", [])
                        if isinstance(item, dict) and item.get("id")
                    ]
                result["configured_vision_present"] = _model_present(
                    settings.VISION_LLM_MODEL, vision_models
                )
    except Exception as exc:
        result["error"] = str(exc)

    return result
