from unittest.mock import patch

from app.agents.graph import (
    GroundedResponse,
    RelevanceGrade,
    RewrittenQuery,
    route_after_grade,
    run_corrective_rag,
)
from app.api.routes import ChatRequest, chat_endpoint
from app.ingestion.chunker import split_documents
from app.ingestion.loader import load_pdfs
from main import app, health, home


def test_load_pdfs_and_split_documents():
    docs = load_pdfs()
    assert len(docs) == 12
    assert all({"source", "page", "text"} <= doc.keys() for doc in docs)

    chunks = split_documents(docs)
    assert len(chunks) >= 12
    assert all(chunk["page"] >= 1 and chunk["source"].endswith(".pdf") for chunk in chunks)


def test_route_after_grade_respects_max_one_retry():
    assert (
        route_after_grade(
            {"in_scope": False, "is_relevant": False, "retry_count": 0}
        )
        == "refuse_out_of_scope"
    )
    assert (
        route_after_grade(
            {"in_scope": True, "is_relevant": True, "retry_count": 0}
        )
        == "generate_cited_answer"
    )
    assert (
        route_after_grade(
            {"in_scope": True, "is_relevant": False, "retry_count": 0}
        )
        == "rewrite_query"
    )
    assert (
        route_after_grade(
            {"in_scope": True, "is_relevant": False, "retry_count": 1}
        )
        == "refuse_out_of_scope"
    )


def test_corrective_rag_rewrites_once_and_refuses_when_still_weak():
    fake_chunks = [
        {"source": "network_vpn_security_policy.pdf", "page": 2, "text": "VPN steps", "distance": 0.2}
    ]

    class FakeLLM:
        def __init__(self, schema):
            self.schema = schema

        def invoke(self, _messages):
            if self.schema is RelevanceGrade:
                return RelevanceGrade(
                    in_scope=True,
                    is_relevant=False,
                    reasoning="Chunks insufficient.",
                )
            if self.schema is RewrittenQuery:
                return RewrittenQuery(rewritten_query="VPN timeout troubleshooting")
            raise AssertionError(f"Unexpected schema {self.schema}")

    class FakeBaseLLM:
        def with_structured_output(self, schema):
            return FakeLLM(schema)

    with (
        patch("app.agents.graph.search_chunks", return_value=fake_chunks) as mock_search,
        patch("app.agents.graph._get_llm", return_value=FakeBaseLLM()),
    ):
        result = run_corrective_rag("Why does my VPN fail?")

    assert result["retry_count"] == 1
    assert mock_search.call_count == 2
    assert result["response"]["is_grounded"] is False
    assert result["response"]["citations"] == []


def test_fastapi_health_and_chat_endpoint():
    assert home() == {"message": "Retail AI Assistant API is running!"}
    assert health() == {"status": "ok"}

    openapi_paths = set(app.openapi()["paths"].keys())
    assert "/health" in openapi_paths
    assert "/api/chat" in openapi_paths

    mocked = GroundedResponse(
        answer="Restart the VPN client and switch gateway regions.",
        citations=[{"document": "network_vpn_security_policy.pdf", "page": 2}],
        is_grounded=True,
        refusal_reason=None,
    ).model_dump()

    with patch("app.api.routes.ask_question", return_value=mocked):
        response = chat_endpoint(ChatRequest(question="How do I fix VPN?"))

    assert isinstance(response, GroundedResponse)
    assert response.is_grounded is True
    assert response.citations[0].document == "network_vpn_security_policy.pdf"
    assert response.citations[0].page == 2
