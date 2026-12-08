from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.agents.graph import GroundedResponse
from app.services.chat import ask_question

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User IT support question")


@router.post("/chat", response_model=GroundedResponse)
def chat_endpoint(payload: ChatRequest) -> GroundedResponse:
    """Process an IT support question through the Corrective RAG pipeline."""
    try:
        result = ask_question(payload.question)
        return GroundedResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process chat request: {exc}",
        ) from exc
