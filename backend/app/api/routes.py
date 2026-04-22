from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    EvaluationRequest,
    EvaluationResponse,
    QuestionRequest,
    QuestionResponse,
)
from app.services.evaluation_engine import evaluation_engine as evaluation_service
from app.services.groq_service import groq_service
from app.store.session_store import session_store


router = APIRouter(prefix="/api", tags=["evaluation"])


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.post("/question", response_model=QuestionResponse)
async def generate_question(payload: QuestionRequest) -> QuestionResponse:
    topic = payload.topic.strip()
    try:
        question = await groq_service.generate_question(topic)
        reference_answer = await groq_service.generate_reference_answer(topic, question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate question: {exc}") from exc

    session_id = session_store.create_session(
        topic=topic,
        question=question,
        reference_answer=reference_answer,
    )
    return QuestionResponse(session_id=session_id, topic=topic, question=question)


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_answer(payload: EvaluationRequest) -> EvaluationResponse:
    context = session_store.get_session(payload.session_id)
    if context is None:
        raise HTTPException(status_code=404, detail="Session not found. Generate a question first.")

    answer = payload.answer.strip()
    if len(answer.split()) < 8:
        raise HTTPException(status_code=400, detail="Answer is too short to evaluate reliably.")

    result = await evaluation_service.evaluate_answer(
        topic=context.topic,
        question=context.question,
        reference_answer=context.reference_answer,
        answer=answer,
    )
    if isinstance(result, dict) and result.get("error"):
        raise HTTPException(status_code=502, detail=result)

    return EvaluationResponse(**result)
