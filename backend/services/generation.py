from core.config import settings
from services.llm_client import chat_completion


class GenerationService:
    async def generate_answer(self, query: str, context: str, memory_context: str = "") -> str:
        """Generates a grounded answer based on the provided context and conversation memory."""
        memory_block = f"{memory_context}\n\n" if memory_context else ""

        prompt = f"""{memory_block}=== DOCUMENT CONTEXT ===
{context}
========================

Note: Sections labeled `[Visual Description — Page N]` are extracted descriptions of figures,
diagrams, charts, and images from the uploaded documents. Treat them as the authoritative
content of those figures when answering questions about pictures, diagrams, or visuals.

Based ONLY on the document context above (and conversation memory if provided),
answer the following question thoroughly. Only if the context truly lacks relevant
information to answer the question, say exactly:
"I could not find sufficient evidence in the uploaded documents."

Question: {query}"""

        answer = await chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise, grounded assistant with access to conversation memory and retrieved document context.",
                },
                {"role": "user", "content": prompt},
            ],
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
        )
        return answer.strip()


generation_service = GenerationService()
