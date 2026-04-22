import json
import re
import asyncio
from typing import Any, Dict

from groq import AsyncGroq

from app.core.config import settings
from app.services.evaluation_service import evaluation_service as nlp_evaluation_service


class EvaluationEngine:
    """LLM-primary evaluation engine while preserving NLP logic for debug and fallback."""

    def __init__(self) -> None:
        self._nlp_service = nlp_evaluation_service
        self._client = AsyncGroq(api_key=settings.groq_api_key) if settings.groq_api_key else None
        self._model = settings.groq_model.strip() if settings.groq_model else "llama-3.3-70b-versatile"

    def _require_client(self) -> AsyncGroq:
        if self._client is None:
            raise RuntimeError("Missing GROQ_API_KEY. Add it to your .env file.")
        return self._client

    async def evaluate_with_llm(self, question: str, answer: str) -> Dict[str, Any]:
        """Use Groq as the primary evaluator for all 7 metrics."""
        client = self._require_client()

        print("=== LLM REQUEST START ===")
        print("Question:", question)
        print("Answer:", answer)

        strict_prompt = """You are a strict but fair technical interviewer.

Evaluate the candidate's answer based on the following 7 metrics:

1. Depth – Does the answer go beyond surface-level explanation?
2. Structure – Is the answer logically organized and clear?
3. Relevance – Does the answer stay focused on the question?
4. Accuracy – Is the information factually correct?
5. Technical Specificity – Does it use precise technical concepts and terminology?
6. Reasoning – Does it explain WHY and not just WHAT?
7. Completeness – Does it cover all important aspects of the question?

Scoring Rules:

* Score each metric from 0 to 100
* Be consistent and calibrated
* A correct, well-explained answer should score above 75 overall
* Do NOT penalize minor wording or formatting issues
* Focus on conceptual correctness and explanation quality

Return ONLY valid JSON in this format:

{
"depth": number,
"structure": number,
"relevance": number,
"accuracy": number,
"technical_specificity": number,
"reasoning": number,
"completeness": number,
"overall": number,
"feedback": {
"strengths": "...",
"weaknesses": "..."
}
}

IMPORTANT:

* Return ONLY valid JSON
* Do NOT include explanations outside JSON
* Do NOT include markdown formatting
* Do NOT include ```json blocks"""

        completion = await client.chat.completions.create(
            model=self._model,
            temperature=0.2,
            max_tokens=450,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": strict_prompt},
                {
                    "role": "user",
                    "content": f"Question:\n{question}\n\nCandidate Answer:\n{answer}",
                },
            ],
        )

        print("=== RAW LLM RESPONSE ===")
        print(completion)

        content = (completion.choices[0].message.content or "").strip()
        print("=== LLM CONTENT ===")
        print(content)

        try:
            parsed = json.loads(content)
        except Exception as e:
            print("JSON PARSE ERROR:", str(e))
            print("RAW CONTENT:", content)
            return {"error": "invalid_json", "raw": content}

        return self._parse_llm_payload(parsed)

    async def evaluate_answer(
        self,
        topic: str,
        question: str,
        reference_answer: str,
        answer: str,
    ) -> Dict[str, Any]:
        """Run both pipelines, but use LLM as final scorer."""
        nlp_scores = await self._nlp_service.evaluate_answer(
            topic=topic,
            question=question,
            reference_answer=reference_answer,
            answer=answer,
        )

        source = "llm_primary"
        debug_info: Dict[str, Any] = {}
        try:
            llm_scores = await self.evaluate_with_llm(question=question, answer=answer)
            if llm_scores.get("error"):
                debug_info = {
                    "reason": "invalid_llm_json",
                    "llm_payload": llm_scores,
                }
                return {
                    "error": "LLM failed",
                    "details": debug_info,
                    "debug_nlp_scores": nlp_scores,
                    "source": "llm_failed",
                }
        except Exception as exc:
            debug_info = {
                "reason": "llm_exception",
                "exception": str(exc),
            }
            return {
                "error": "LLM failed",
                "details": debug_info,
                "debug_nlp_scores": nlp_scores,
                "source": "llm_failed",
            }

        return self._build_response(llm_scores=llm_scores, nlp_scores=nlp_scores, source=source)

    def evaluate_answer_sync(
        self,
        question: str,
        answer: str,
        reference_answer: str = "",
        topic: str = "",
    ) -> Dict[str, Any]:
        """Sync fallback helper used by timeout paths."""
        nlp_scores = self._nlp_service._evaluate_sync(
            question=question,
            answer=answer,
            reference_answer=reference_answer,
            topic=topic,
        )
        llm_scores = self._fallback_from_nlp(nlp_scores)
        return self._build_response(llm_scores=llm_scores, nlp_scores=nlp_scores, source="nlp_fallback")

    def _build_response(self, llm_scores: Dict[str, Any], nlp_scores: Dict[str, Any], source: str) -> Dict[str, Any]:
        final_scores = {
            "depth": self._to_score(llm_scores.get("depth")),
            "structure": self._to_score(llm_scores.get("structure")),
            "relevance": self._to_score(llm_scores.get("relevance")),
            "accuracy": self._to_score(llm_scores.get("accuracy")),
            "technical_specificity": self._to_score(llm_scores.get("technical_specificity")),
            "reasoning": self._to_score(llm_scores.get("reasoning")),
            "completeness": self._to_score(llm_scores.get("completeness")),
            "overall": self._to_score(llm_scores.get("overall")),
            "feedback": llm_scores.get("feedback", {"strengths": "", "weaknesses": ""}),
        }

        feedback = final_scores["feedback"] if isinstance(final_scores["feedback"], dict) else {}
        strengths = str(feedback.get("strengths", "")).strip()
        weaknesses_text = str(feedback.get("weaknesses", "")).strip()

        per_metric_feedback = {
            "Depth": strengths or "LLM-based scoring applied.",
            "Structure": strengths or "LLM-based scoring applied.",
            "Relevance": strengths or "LLM-based scoring applied.",
            "Accuracy": strengths or "LLM-based scoring applied.",
            "Technical Specificity": strengths or "LLM-based scoring applied.",
            "Reasoning / Justification": strengths or "LLM-based scoring applied.",
            "Completeness": strengths or "LLM-based scoring applied.",
        }

        issues = []
        if weaknesses_text:
            issues.append(weaknesses_text)

        return {
            "final_scores": final_scores,
            "debug_nlp_scores": nlp_scores,
            "source": source,
            # Backward compatibility for existing API/Frontend
            "depth": final_scores["depth"],
            "structure": final_scores["structure"],
            "relevance": final_scores["relevance"],
            "accuracy": final_scores["accuracy"],
            "specificity": final_scores["technical_specificity"],
            "reasoning": final_scores["reasoning"],
            "completeness": final_scores["completeness"],
            "overall": final_scores["overall"],
            "weaknesses": issues,
            "explanations": {
                "strengths": strengths,
                "weaknesses": weaknesses_text,
                "source": source,
            },
            "overall_score": final_scores["overall"],
            "metrics": {
                "Depth": final_scores["depth"],
                "Structure": final_scores["structure"],
                "Relevance": final_scores["relevance"],
                "Accuracy": final_scores["accuracy"],
                "Technical Specificity": final_scores["technical_specificity"],
                "Reasoning / Justification": final_scores["reasoning"],
                "Completeness": final_scores["completeness"],
            },
            "feedback": per_metric_feedback,
            "summary": f"LLM primary evaluation completed. Overall: {final_scores['overall']:.2f}.",
        }

    def _fallback_from_nlp(self, nlp_scores: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "depth": self._to_score(nlp_scores.get("depth")),
            "structure": self._to_score(nlp_scores.get("structure")),
            "relevance": self._to_score(nlp_scores.get("relevance")),
            "accuracy": self._to_score(nlp_scores.get("accuracy")),
            "technical_specificity": self._to_score(nlp_scores.get("specificity")),
            "reasoning": self._to_score(nlp_scores.get("reasoning")),
            "completeness": self._to_score(nlp_scores.get("completeness")),
            "overall": self._to_score(nlp_scores.get("overall")),
            "feedback": {
                "strengths": "Used NLP fallback because LLM scoring failed.",
                "weaknesses": "LLM scoring unavailable for this request.",
            },
        }

    def _parse_llm_payload(self, raw: str) -> Dict[str, Any]:
        payload = raw if isinstance(raw, dict) else self._parse_json_object(raw)

        required_keys = [
            "depth",
            "structure",
            "relevance",
            "accuracy",
            "technical_specificity",
            "reasoning",
            "completeness",
        ]

        parsed: Dict[str, Any] = {}
        for key in required_keys:
            if key not in payload:
                raise ValueError(f"Missing key in LLM response: {key}")
            parsed[key] = self._to_score(payload.get(key))

        if "overall" in payload:
            parsed["overall"] = self._to_score(payload.get("overall"))
        else:
            parsed["overall"] = round(
                sum(parsed[key] for key in required_keys) / len(required_keys),
                2,
            )

        feedback = payload.get("feedback", {}) if isinstance(payload.get("feedback"), dict) else {}
        parsed["feedback"] = {
            "strengths": str(feedback.get("strengths", "")).strip(),
            "weaknesses": str(feedback.get("weaknesses", "")).strip(),
        }
        return parsed

    @staticmethod
    def _parse_json_object(raw: str) -> Dict[str, Any]:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))

    @staticmethod
    def _to_score(value: Any) -> float:
        try:
            score = float(value)
            return round(max(0.0, min(100.0, score)), 2)
        except (TypeError, ValueError):
            return 0.0


evaluation_engine = EvaluationEngine()


def evaluate_answer(question: str, answer: str) -> Dict[str, Any]:
    """Convenience function for ad-hoc sync usage."""
    return evaluation_engine.evaluate_answer_sync(question=question, answer=answer)


def test_llm() -> Dict[str, Any]:
    """Run LLM evaluation in isolation to debug response and parsing issues."""
    response = asyncio.run(
        evaluation_engine.evaluate_with_llm(
            "What is normalization?",
            "Normalization reduces redundancy and update anomalies by decomposing tables into forms based on dependencies.",
        )
    )
    print(response)
    return response
