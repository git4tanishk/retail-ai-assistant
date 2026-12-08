import sys

try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import streamlit as st

from app.config import DOCUMENTS_DIR, GEMINI_MODEL, get_gemini_api_key
from app.retrieval.vector_store import ensure_vector_store
from app.services.chat import ask_question

st.set_page_config(
    page_title="Retail IT Support Assistant",
    layout="centered",
)

st.markdown(
    """
<style>
    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1 {
        font-size: 1.8rem !important;
        font-weight: 600 !important;
    }
    .subtitle {
        color: #6b7280;
        margin-top: -8px;
        margin-bottom: 24px;
        font-size: 0.95rem;
    }
    div.stButton > button {
        border-radius: 8px;
        min-height: 44px;
        white-space: normal;
        text-align: left;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing IT policy documents...")
def init_knowledge_base() -> int:
    """Ensure ChromaDB is initialized and auto-ingested on startup."""
    return ensure_vector_store()


def render_citations(citations: list[dict], refusal_reason: str | None = None) -> None:
    """Render page-level source citations or refusal note cleanly."""
    if citations:
        with st.expander(f"Sources ({len(citations)})", expanded=False):
            for citation in citations:
                st.markdown(f"- `{citation['document']}` — Page {citation['page']}")
    elif refusal_reason:
        st.caption(f"Policy guardrail: {refusal_reason}")


st.title("Retail IT Support Assistant")
st.markdown(
    '<div class="subtitle">'
    "Company IT helpdesk backed by Corrective RAG, Pydantic guardrails, and page-level citations."
    "</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("System Status")
    api_key = get_gemini_api_key()
    if api_key:
        st.caption(f"Model: `{GEMINI_MODEL}`")
        try:
            chunk_count = init_knowledge_base()
            pdf_count = len(list(DOCUMENTS_DIR.glob("*.pdf")))
            st.caption(f"Policy PDFs: {pdf_count} | Indexed chunks: {chunk_count}")
        except Exception as exc:
            st.error(f"Vector store initialization failed: {exc}")
    else:
        st.error("GEMINI_API_KEY is missing. Configure it in .env or Streamlit Secrets.")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.selected_topic = None
        st.session_state.pending_question = None
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "selected_topic" not in st.session_state:
    st.session_state.selected_topic = None

TOPICS = {
    "Network & VPN": [
        "How do I troubleshoot my VPN connection?",
        "What should I do if my VPN keeps disconnecting?",
    ],
    "Account & Security": [
        "What should I do if I cannot approve my multi-factor authentication request?",
        "What should I do if I receive an unexpected MFA request?",
    ],
    "Laptops & POS Hardware": [
        "My company laptop is running slowly. What should I do?",
        "What should I do if my laptop overheats?",
    ],
    "Software & Service Desk": [
        "What is the company software installation policy?",
        "How can I contact the IT Service Desk and what are the SLA targets?",
    ],
}

if not st.session_state.messages:
    st.subheader("Common IT Support Topics")
    st.caption("Select a category to view common questions, or type your own below.")

    columns = st.columns(2)
    for index, topic in enumerate(TOPICS):
        with columns[index % 2]:
            if st.button(topic, key=f"topic_{index}", use_container_width=True):
                st.session_state.selected_topic = topic
                st.rerun()

    selected_topic = st.session_state.selected_topic
    if selected_topic:
        st.divider()
        col1, col2 = st.columns([4, 1])
        with col1:
            st.subheader(selected_topic)
        with col2:
            if st.button("Back", key="back_to_topics", use_container_width=True):
                st.session_state.selected_topic = None
                st.rerun()

        for index, question in enumerate(TOPICS[selected_topic]):
            if st.button(question, key=f"question_{index}", use_container_width=True):
                st.session_state.pending_question = question
                st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_citations(
                message.get("citations", []),
                message.get("refusal_reason"),
            )

typed_question = st.chat_input("Ask an IT support or policy question...")

if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None
else:
    question = typed_question

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not get_gemini_api_key():
            answer = "GEMINI_API_KEY is not configured. Add it to Streamlit Secrets or .env."
            citations: list[dict] = []
            refusal_reason: str | None = "Missing API key"
            st.error(answer)
        else:
            with st.spinner("Checking IT policy documents..."):
                try:
                    result = ask_question(question)
                    answer = result["answer"]
                    citations = result.get("citations", [])
                    refusal_reason = (
                        result.get("refusal_reason") if not result.get("is_grounded", False) else None
                    )
                except Exception as exc:
                    answer = f"Unable to process your request: {exc}"
                    citations = []
                    refusal_reason = "Runtime error"

            st.markdown(answer)
            render_citations(citations, refusal_reason)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "citations": citations,
            "refusal_reason": refusal_reason,
        }
    )
