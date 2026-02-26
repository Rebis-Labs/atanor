# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

ATANOR is a production-grade RAG chatbot for Italian labor law (CCNL). It uses Corrective RAG (CRAG) via LangGraph, hybrid retrieval (dense + BM25 + RRF), local embeddings (BAAI/bge-m3), and a full evaluation harness (METIS).

## Common Commands

```bash
# Activate virtual environment (Python 3.12, at .venv/)
# Note: the legacy ./atanor/ venv uses Python 3.13 which has no torch wheels
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment
cp .env.example .env   # then add OPENROUTER_API_KEY

# Ingest PDFs from data/raw/ into the labor_law domain
python -c "from src.ingestion.embedder import ingest_directory; print(ingest_directory('data/raw', 'labor_law', 'default'))"

# Launch Streamlit UI
streamlit run app.py

# Run tests
pytest tests/ -v

# Run a single test file
pytest tests/test_ingestion.py -v

# Run METIS evaluation suite
python -m eval.run_eval --dataset eval/data/gold_dataset.jsonl

# Quick eval smoke test (3 items)
python -m eval.run_eval --dataset eval/data/gold_dataset.jsonl --max 3
```

## Architecture

The pipeline flows: **User input → Guardrails → CRAG Graph → Conversation Buffer → Audit Log**.

### CRAG Graph (`src/crag/graph.py`)
LangGraph state machine with nodes: RETRIEVE → GRADE_DOCUMENTS → DECIDE (conditional) → GENERATE → CHECK_HALLUCINATION (conditional) → CHECK_ANSWER (conditional). Cycles back to REWRITE up to `MAX_CRAG_REWRITES=2` times before refusing.

### Retrieval (`src/retrieval/retriever.py`)
`HybridRetriever` runs dense (ChromaDB cosine) + sparse (BM25Okapi) in parallel, then fuses with Reciprocal Rank Fusion (k=60). Returns top-5 `RetrievalResult` objects. Cross-encoder reranking is off by default (`ENABLE_RERANKER=False` in config.py).

### Ingestion (`src/ingestion/`)
`loader.py` (PyMuPDF) → `chunker.py` (800-token chunks, Jaccard dedup at 0.90 threshold) → `embedder.py` (BAAI/bge-m3 locally, batches of 100, idempotent by file_hash). ChromaDB collections named `atanor_{domain_id}_{tenant_id}`.

### Domain System (`src/domains/manager.py`)
Reads `domain_config.yaml`. `DomainManager` is a singleton loaded once per process. Switch domains via `dm.set_active_domain(domain_id)` — reconfigures the retriever's ChromaDB collection and system prompt. Add new domains by editing the YAML only.

### Generation (`src/generation/generator.py`)
OpenRouter API via `langchain-openai` `ChatOpenAI` with `openai_api_base=OPENROUTER_BASE_URL`. Model: `openai/gpt-4o-mini`. Returns `GenerationResult` (Pydantic). Streaming via `stream_generate()` for the UI.

### Memory (`src/memory/conversation.py`)
Ephemeral `ConversationBuffer` per session (5-turn window). Stored in Streamlit `session_state`. Exported as `[{role, content}]` dicts for LangChain message building.

### Audit & Export (`src/export/audit.py`)
Logs every Q&A as JSONL at `data/audit/audit_{tenant_id}.jsonl`. `export_session_pdf()` uses ReportLab to generate professional PDFs.

### Evaluation (`eval/`)
`run_evaluation()` in `metis.py` iterates a gold JSONL dataset, calls the CRAG pipeline, and computes metrics from `metrics.py`. CLI entry: `python -m eval.run_eval`.

## Key Configuration (`config.py`)

All tuneable values live in `config.py`. The most commonly adjusted:
- `EMBEDDING_DEVICE`: `cpu` | `mps` (Apple Silicon) | `cuda`
- `ENABLE_RERANKER`: cross-encoder reranking (off by default, v1.1 feature)
- `MAX_CRAG_REWRITES`: max query rewrite cycles (default 2)
- `CONVERSATION_BUFFER_SIZE`: turns kept in memory (default 5)

## Branch Strategy (Multi-Agent Development)

Multiple Claude Code agents may work on this codebase in parallel. Each works on its own feature branch to avoid conflicts.

| Branch | Owner | Purpose |
|--------|-------|---------|
| `main` | shared | Stable base. Only merge completed, tested feature branches here. |
| `feature/acquisition-pipeline` | Agent: Acquisition | Module 5.4 + 5.4b — Document & Jurisprudence ETL pipeline (`acquisition/` directory, source registry, crawlers, processors, indexer, scheduler). |
| `feature/core-improvements` | Agent: Core | Core RAG enhancements — changes to `config.py`, `src/crag/`, `src/retrieval/`, `src/ingestion/`, `eval/`. |

**Rules for agents:**
- NEVER commit directly to `main` except for CLAUDE.md coordination updates.
- Always work on your assigned feature branch.
- If you need something from another branch, ask the user to merge — do NOT cherry-pick or rebase across branches yourself.
- Before starting work, verify you are on the correct branch with `git branch --show-current`.
- The `acquisition/` directory is EXCLUSIVELY owned by `feature/acquisition-pipeline`. Core files under `src/`, `eval/`, `config.py` are owned by `feature/core-improvements`.
- If a cross-cutting change is needed (e.g., acquisition pipeline needs to modify `config.py`), document the needed change and ask the user to coordinate.

## Pydantic Models

Key models and where they live:
- `ChunkResult` — `src/ingestion/chunker.py`
- `RetrievalResult` — `src/retrieval/retriever.py`
- `GenerationResult`, `Citation`, `TokenUsage` — `src/generation/generator.py`
- `ConversationTurn` — `src/memory/conversation.py`
- `DomainConfig` — `src/domains/manager.py`
- `AuditEntry` — `src/export/audit.py`
- `GoldQA`, `EvalResult` — `eval/dataset.py`, `eval/metrics.py`
