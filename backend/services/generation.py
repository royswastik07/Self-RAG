from groq import AsyncGroq
from core.config import settings

client = AsyncGroq(api_key=settings.GROQ_API_KEY)

class GenerationService:
    async def generate_answer(self, query: str, context: str, memory_context: str = "") -> str:
        """
        Generates an answer based on the provided context and conversation memory.
        """
        memory_block = f"{memory_context}\n\n" if memory_context else ""

        prompt = f"""{memory_block}=== DOCUMENT CONTEXT ===
{context}
========================

Based ONLY on the document context above (and conversation memory if provided),
answer the following question. If the context does not contain sufficient
information, say exactly:
"I could not find sufficient evidence in the uploaded documents."

Question: {query}"""

        response = await client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a precise, grounded assistant with access to conversation memory and retrieved document context."},
                {"role": "user", "content": prompt}
            ],
            temperature=settings.LLM_TEMPERATURE
        )
        return response.choices[0].message.content.strip()

generation_service = GenerationService()

