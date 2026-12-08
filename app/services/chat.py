from typing import Any

from app.agents.graph import GroundedResponse, run_corrective_rag


def ask_question(question: str) -> dict[str, Any]:
    """Answer a Retail IT support question and return the structured GroundedResponse dict."""
    cleaned = (question or "").strip()
    if not cleaned:
        empty = GroundedResponse(
            answer="Please enter an IT support question.",
            citations=[],
            is_grounded=False,
            refusal_reason="Empty question provided.",
        )
        return empty.model_dump()

    result = run_corrective_rag(cleaned)
    return result["response"]


def ask_question_with_trace(question: str) -> dict[str, Any]:
    """Return both the structured GroundedResponse and retrieval trace for evaluations."""
    cleaned = (question or "").strip()
    if not cleaned:
        empty = GroundedResponse(
            answer="Please enter an IT support question.",
            citations=[],
            is_grounded=False,
            refusal_reason="Empty question provided.",
        )
        return {
            "response": empty.model_dump(),
            "retrieved_chunks": [],
            "retry_count": 0,
            "search_query": "",
        }
    return run_corrective_rag(cleaned)
