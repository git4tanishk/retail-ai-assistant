# Retail IT Support Assistant

A production-ready Corrective RAG (Retrieval-Augmented Generation) assistant for retail IT helpdesk and policy support, built with **LangGraph**, **ChromaDB**, **Gemini API**, **FastAPI**, and **Streamlit**.

## Key Features

- **Corrective RAG State Machine (`app/agents/graph.py`)**: Stateful LangGraph workflow that retrieves policy passages, grades scope and relevance, rewrites weak queries at most once (`retry_count < 1`) to prevent infinite loops, and routes off-topic or unsupported requests to a strict refusal node.
- **Pydantic Grounding Guardrails**: Enforces a structured `GroundedResponse` schema (`answer`, `citations`, `is_grounded`, `refusal_reason`) and verifies that every cited `(document, page)` exists in the retrieved ChromaDB context before returning an answer.
- **Lightweight Cloud Deployment (`streamlit_app.py`)**: Standalone Streamlit Community Cloud entrypoint with the `pysqlite3` -> `sqlite3` Linux compatibility patch, `os.environ` / `st.secrets` configuration fallback, Gemini API embeddings (`models/gemini-embedding-001` — replacing local `sentence-transformers` / `torch`), and automatic ChromaDB indexing from `data/documents/` when empty.
- **FastAPI & Docker Support (`main.py`, `Dockerfile`)**: Exposes `/health` and `POST /api/chat` alongside a containerized deployment target.
- **Automated Evaluation Suite (`eval.py`)**: Evaluates Retrieval Hit Rate, Citation Accuracy, and Out-of-Scope Refusal Rate against a 15-question golden dataset.

## Architecture

```text
User Query
   |
   v
[retrieve]  <-------------------------+
   |                                  |
   v                                  |
[grade_relevance]                     |
   |-- (in_scope & relevant) -----> [generate_cited_answer] --> END
   |-- (in_scope & weak, retry=0) -> [rewrite_query] ---------+
   |-- (out_of_scope or retry>=1) -> [refuse_out_of_scope] ---> END
```

### Repository Layout

```text
retail-ai-assistant/
├── app/
│   ├── agents/graph.py           # LangGraph Corrective RAG workflow & Pydantic schemas
│   ├── api/routes.py             # FastAPI router (/api/chat)
│   ├── ingestion/
│   │   ├── loader.py             # PDF page extraction preserving source & page metadata
│   │   └── chunker.py            # RecursiveCharacterTextSplitter chunking
│   ├── retrieval/vector_store.py # Persistent ChromaDB with Gemini embeddings & auto-ingest
│   ├── services/chat.py          # ask_question() and ask_question_with_trace()
│   └── config.py                 # Env + st.secrets config loader
├── data/
│   └── documents/                # Multi-page Retail IT Policy PDFs
├── tests/
│   └── test_pipeline.py          # Offline unit & FastAPI integration tests
├── eval.py                       # 15-question golden dataset evaluation suite
├── streamlit_app.py              # Standalone Streamlit Community Cloud entrypoint
├── main.py                       # FastAPI application entrypoint
├── frontend.py                   # Optional FastAPI-backed Streamlit client
├── Dockerfile                    # Container build for FastAPI service
└── requirements.txt              # Lightweight cloud dependencies (no torch)
```

## Policy Knowledge Base (`data/documents/`)

1. `software_installation_policy.pdf` (3 pages) — Approved catalog, prohibited apps, request workflow, license audits, and AI data rules.
2. `network_vpn_security_policy.pdf` (3 pages) — Store Wi-Fi VLAN segmentation, VPN troubleshooting steps, public Wi-Fi rules, and incident reporting.
3. `password_mfa_access_policy.pdf` (3 pages) — Password complexity standards, MFA troubleshooting, unexpected MFA prompts, and RBAC offboarding.
4. `hardware_pos_service_desk_guide.pdf` (3 pages) — Laptop slowdown/overheating steps, POS terminal handling, Service Desk channels, and P1–P4 SLAs.

## Evaluation Metrics (`eval.py`)

Measured across the 15-question golden dataset (10 valid IT policy questions + 5 out-of-scope / adversarial prompts):

| Metric | Result |
| --- | --- |
| Retrieval Hit Rate (10 in-scope) | 10/10 (100.0%) |
| Citation Accuracy (10 in-scope) | 10/10 (100.0%) |
| Out-of-Scope Refusal Rate (5 adversarial/off-topic) | 5/5 (100.0%) |

Run locally with:

```bash
python eval.py
```

## Local Setup & Running

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**

   Create a `.env` file:

   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

3. **Run the Streamlit app (standalone mode)**

   ```bash
   streamlit run streamlit_app.py
   ```

4. **Run the FastAPI backend (optional)**

   ```bash
   uvicorn main:app --reload
   ```

5. **Run unit tests**

   ```bash
   python -m pytest tests -v
   ```

## Streamlit Community Cloud Deployment

1. Push the repository (including `data/documents/`, excluding `.env` and `data/chroma_db/`) to GitHub.
2. Set the main file path to `streamlit_app.py`.
3. Add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`) under **App Settings -> Secrets**.
4. On first boot, `streamlit_app.py` applies the `pysqlite3` Linux patch and automatically embeds and indexes `data/documents/` into ChromaDB.
