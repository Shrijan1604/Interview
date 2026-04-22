from typing import Any, Dict

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=120)


class QuestionResponse(BaseModel):
    session_id: str
    topic: str
    question: str


class EvaluationRequest(BaseModel):
    session_id: str
    answer: str = Field(..., min_length=10, max_length=8000)


class EvaluationResponse(BaseModel):
    final_scores: Dict[str, Any]
    debug_nlp_scores: Dict[str, Any]
    source: str
    depth: float
    structure: float
    relevance: float
    accuracy: float
    specificity: float
    reasoning: float
    completeness: float
    overall: float
    weaknesses: list[str]
    explanations: Dict[str, str]
    overall_score: float
    metrics: Dict[str, float]
    feedback: Dict[str, str]
    summary: str
