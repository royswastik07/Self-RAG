import logging
from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field

from core.config import settings
from services.llm_client import structured_completion

logger = logging.getLogger(__name__)


class ReflectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supported: bool
    confidence: float = Field(ge=0.0, le=1.0)
    retrieve_again: bool
    new_query: str
    reason: str


class QueryRewriteOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_query: str
    reason: str


class ReflectionService:
    async def rewrite_query_for_retrieval(
        self,
        query: str,
        memory_context: str = "",
        retrieved_preview: str = "",
    ) -> Dict[str, str]:
        """Rewrite an underspecified query before spending tokens on draft generation."""
        memory_block = f"{memory_context}\n\n" if memory_context else ""
        preview_block = f"Initial weak chunk previews:\n{retrieved_preview}\n\n" if retrieved_preview else ""

        prompt = f"""{memory_block}{preview_block}The initial vector search returned weak matches for the user's query below.
Rewrite it into a specific, self-contained search query rich in the relevant domain terms from the conversation memory or main document content (do NOT answer the question).
IMPORTANT: Ignore bibliography/reference list entries (e.g., `[20] Author, 2022...`), publisher notices, and copyright lines — focus ONLY on the uploaded document's own topic, model, and methods.

User Query: {query}

Return ONLY a valid JSON object matching:
{{
  "new_query": str,
  "reason": str
}}"""

        messages = [
            {"role": "system", "content": "You are a precise JSON-only search query rewriter for RAG retrieval."},
            {"role": "user", "content": prompt},
        ]

        try:
            parsed = await structured_completion(
                messages,
                QueryRewriteOutput,
                schema_name="self_rag_query_rewrite",
                model=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=512,
                disable_thinking=settings.REFLECTION_DISABLE_THINKING,
            )
            result = {
                "new_query": parsed.new_query.strip(),
                "reason": parsed.reason.strip(),
            }
            logger.info(
                "[PreGenRewrite] %r -> %r | reason=%s",
                query[:100],
                result["new_query"][:120],
                result["reason"][:140],
            )
            return result
        except RuntimeError:
            raise
        except Exception as exc:
            logger.warning("Pre-generation query rewrite failed; continuing to normal generation: %s", exc)
            return {"new_query": "", "reason": f"Pre-gen rewrite failed: {exc}"}

    async def evaluate_and_reflect(
        self,
        query: str,
        context: str,
        draft_answer: str,
    ) -> Dict[str, Any]:
        """Use the configured LLM to reflect on retrieved context and draft answer.

        Returns a validated dict determining whether the draft answer is supported,
        a confidence score in [0.0, 1.0], and whether re-retrieval is needed.
        """
        prompt = f"""
You are an advanced Self-RAG reflection system. Your job is to evaluate if a generated answer is fully supported by the retrieved context.

User Query: {query}

Retrieved Context:
{context}

Draft Answer:
{draft_answer}

Evaluate the following (note: sections labeled `[Visual Description — Page N]` are authoritative vision-model descriptions extracted from figures, diagrams, and charts in the uploaded documents):
1. Is the draft answer fully supported by the context without hallucinating?
2. If it is NOT supported, or if the context lacks information to answer the query, suggest a new search query to retrieve better information.

Return ONLY a valid JSON object with the following schema, and no other text or markdown formatting:
{{
  "supported": bool,
  "confidence": float,
  "retrieve_again": bool,
  "new_query": str,
  "reason": str
}}
"""

        messages = [
            {"role": "system", "content": "You are a precise JSON-only outputting evaluator."},
            {"role": "user", "content": prompt},
        ]

        try:
            parsed = await structured_completion(
                messages,
                ReflectionOutput,
                schema_name="self_rag_reflection",
                model=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.REFLECTION_MAX_TOKENS,
                disable_thinking=settings.REFLECTION_DISABLE_THINKING,
            )
            result = parsed.model_dump()
            # Prevent contradictory outputs from smaller local models
            if result["supported"]:
                result["retrieve_again"] = False
                result["new_query"] = ""
            else:
                result["new_query"] = result["new_query"].strip()
            logger.info(
                "[Reflect] supported=%s | conf=%.2f | retrieve_again=%s | new_query=%r | reason=%s",
                result["supported"],
                result["confidence"],
                result["retrieve_again"],
                result["new_query"],
                result["reason"][:160],
            )
            return result
        except RuntimeError:
            # Propagate connectivity/timeout errors so routes.py returns HTTP 503 instead of saving an evidence verdict.
            raise
        except Exception as exc:
            logger.warning("Reflection evaluation failed; returning safe fallback: %s", exc)
            return {
                "supported": False,
                "confidence": 0.0,
                "retrieve_again": False,
                "new_query": "",
                "reason": f"Reflection parse/eval failed: {exc}",
            }


reflection_service = ReflectionService()
