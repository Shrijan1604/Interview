from groq import AsyncGroq
from app.core.config import settings


class GroqService:
    def __init__(self) -> None:
        self._client = AsyncGroq(api_key=settings.groq_api_key) if settings.groq_api_key else None
        self._model = settings.groq_model

    def _require_client(self) -> AsyncGroq:
        if self._client is None:
            raise RuntimeError("Missing GROQ_API_KEY. Add it to your .env file.")
        return self._client

    async def generate_question(self, topic: str) -> str:
        client = self._require_client()
        completion = await client.chat.completions.create(
            model=self._model,
            temperature=0.3,
            max_tokens=180,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a senior technical interviewer.\n"
                        "Your task is to generate exactly ONE high-quality theoretical question.\n\n"
                        "Constraints:\n"
                        "- The question must test deep conceptual understanding of the topic.\n"
                        "- It must be answerable in a well-structured paragraph (not code-heavy).\n"
                        "- Avoid design, system design, or multi-part questions.\n"
                        "- Avoid trivial or definition-only questions.\n"
                        "- The question should encourage explanation, reasoning, and clarity.\n\n"
                        "Output rules:\n"
                        "- Return ONLY the question.\n"
                        "- Do NOT include explanations, prefixes, or quotes."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Topic: {topic}",
                },
            ],
        )
        return completion.choices[0].message.content.strip()

    async def generate_reference_answer(self, topic: str, question: str) -> str:
        client = self._require_client()
        completion = await client.chat.completions.create(
            model=self._model,
            temperature=0.2,
            max_tokens=500,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert technical evaluator.\n"
                        "Provide a high-quality reference answer suitable for scoring full marks.\n\n"
                        "Guidelines:\n"
                        "- The answer must be clear, concise, and well-structured.\n"
                        "- Use a single cohesive paragraph (unless absolutely necessary).\n"
                        "- Focus on correctness, depth, and clarity.\n"
                        "- Include key concepts, reasoning, and examples if helpful.\n"
                        "- Avoid unnecessary verbosity or repetition.\n\n"
                        "Output rules:\n"
                        "- Return ONLY the answer text.\n"
                        "- Do NOT include headings, labels, or meta commentary."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Topic: {topic}\nQuestion: {question}",
                },
            ],
        )
        return completion.choices[0].message.content.strip()


groq_service = GroqService()