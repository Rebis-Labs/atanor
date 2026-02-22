# ⚗️ ATANOR — Industry Knowledge Chatbot

> **Production-grade RAG chatbot for Italian labor law (CCNL)**
> Rebis Labs · Product #1 · v2.0

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-green.svg)](https://langchain-ai.github.io/langgraph/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-orange.svg)](https://www.trychroma.com/)

---

## What makes ATANOR different

| Feature | What it means |
|---------|---------------|
| **Hybrid retrieval (dense + BM25 + RRF)** | Catches both semantic matches ("ferie") and keyword matches ("art. 18") |
| **Corrective RAG (CRAG)** | Self-grades retrieval quality; rewrites query and retries if results are poor |
| **Local embeddings (BAAI/bge-m3)** | Client documents **never leave the server** during embedding |
| **Refusal policy** | Explicitly refuses to answer when the KB doesn't have the information |
| **Multi-turn memory** | Resolves follow-up references like "e per i part-time?" |
| **Client document upload** | Each client's CCNL contracts ingested into isolated ChromaDB collection |
| **Audit trail + PDF export** | Every Q&A logged; exportable as professional PDF for legal files |
| **METIS evaluation harness** | Full metric suite: Faithfulness, Refusal Accuracy, Citation Accuracy |

---

## Architecture

```
User question
    │
    ▼
[Guardrails] → block injection / PII warn / length check
    │
    ▼
[CRAG Graph (LangGraph)]
    ├─ RETRIEVE       → HybridRetriever (dense + BM25 + RRF)
    ├─ GRADE_DOCS     → LLM grades each doc for relevance
    ├─ DECIDE         → all relevant → GENERATE
    │                   some relevant → filter → GENERATE
    │                   none relevant → REWRITE → RETRIEVE (max 2x)
    │                   stuck → REFUSE
    ├─ GENERATE       → ChatOpenAI (gpt-4o-mini via OpenRouter) + citations
    ├─ CHECK_HALLUCINATION → re-generate if answer not grounded (max 1x)
    └─ CHECK_ANSWER   → rewrite if answer misses the point
    │
    ▼
[Conversation Buffer] → append turn, maintain 5-turn window
    │
    ▼
[Audit Log] → append JSONL → optional PDF export
```

**Retrieval detail:**
```
Dense (ChromaDB cosine) + Sparse (BM25)
          ↓             ↓
    Reciprocal Rank Fusion (k=60)
          ↓
    Top-5 documents
          ↓
    (Optional) Cross-encoder reranker
```

---

## Quick Start

```bash
# 1. Create and activate venv (requires Python 3.12 — torch has no py3.13 wheels yet)
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Add your OPENROUTER_API_KEY to .env

# 4. Place PDF documents in data/raw/
#    (e.g. your CCNL contract, D.Lgs. 66/2003, etc.)

# 5. Ingest documents
python -c "
from src.ingestion.embedder import ingest_directory
summary = ingest_directory('data/raw', domain_id='labor_law', tenant_id='default')
print(summary)
"

# 6. Launch the UI
streamlit run app.py
```

---

## Project Structure

```
├── app.py                    # Streamlit UI
├── config.py                 # All configuration (no hardcoded values)
├── domain_config.yaml        # Domain definitions (add new domains here)
├── requirements.txt
├── src/
│   ├── ingestion/            # PDF load → chunk → embed
│   ├── retrieval/            # Hybrid BM25 + dense + RRF
│   ├── generation/           # Prompts, LLM generation, guardrails
│   ├── crag/                 # LangGraph CRAG state machine
│   ├── memory/               # In-memory conversation buffer
│   ├── domains/              # Domain config loader + file uploader
│   ├── export/               # Audit JSONL + PDF export
│   └── utils/                # Logger, tracing
├── eval/
│   ├── metis.py              # Evaluation orchestrator
│   ├── metrics.py            # Context relevancy, faithfulness, etc.
│   ├── run_eval.py           # CLI: python -m eval.run_eval --dataset ...
│   └── data/gold_dataset.jsonl
└── tests/                    # pytest test suite
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Evaluation (METIS)

```bash
# Run full eval suite against the gold dataset
python -m eval.run_eval --dataset eval/data/gold_dataset.jsonl

# Quick smoke test (first 3 questions only)
python -m eval.run_eval --dataset eval/data/gold_dataset.jsonl --max 3
```

### Target thresholds

| Metric | Target |
|--------|--------|
| Faithfulness | > 90% |
| Answer Relevancy | > 85% |
| Context Relevancy | > 80% |
| Citation Accuracy | > 90% |
| Refusal Accuracy | > 90% (F1) |
| p50 Latency | < 3s |

---

## Adding a New Domain

Edit `domain_config.yaml` — no code changes required:

```yaml
domains:
  my_new_domain:
    domain_id: my_new_domain
    display_name: "My Domain"
    collection_prefix: "atanor_my_domain"
    system_prompt_override: "You specialize in..."
    chunking_params:
      chunk_size: 800
      chunk_overlap: 200
    eval_dataset: "eval/data/gold_my_domain.jsonl"
```

Then upload PDFs via the Streamlit sidebar or CLI ingestion.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph 0.2 |
| Vector store | ChromaDB (persistent, local) |
| Embeddings | BAAI/bge-m3 (sentence-transformers, local) |
| LLM | gpt-4o-mini via OpenRouter |
| UI | Streamlit |
| Evaluation | DeepEval + custom METIS metrics |
| PDF export | ReportLab |

---

*Built by Alessandro Esposito Brescia — Rebis Labs*
