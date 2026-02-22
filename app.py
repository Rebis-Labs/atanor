"""ATANOR — Streamlit UI entry point."""

import time
import uuid
from pathlib import Path
from typing import Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ATANOR — Knowledge Assistant",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Primary color: #2E75B6 */
    :root { --primary: #2E75B6; }

    .stApp { background-color: #FFFFFF; font-family: 'Segoe UI', sans-serif; }

    .chat-message-user {
        background: #f0f4f8;
        border-left: 4px solid #2E75B6;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    .chat-message-assistant {
        background: #ffffff;
        border-left: 4px solid #E8F0FB;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .metric-badge {
        display: inline-block;
        background: #f0f4f8;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.75rem;
        color: #555;
        margin-right: 6px;
    }
    .refused-answer {
        color: #AA0000;
        font-style: italic;
    }

    /* Hide native Streamlit sidebar chevron — we use our own toggle */
    [data-testid="collapsedControl"] { display: none !important; }

    /* Sidebar toggle button */
    button[data-testid="baseButton-secondary"][kind="secondary"].sidebar-toggle,
    div[data-testid="stButton"] > button.sidebar-toggle {
        background: transparent;
        border: 1px solid #2E75B6;
        border-radius: 6px;
        color: #2E75B6;
        font-size: 1.1rem;
        padding: 2px 10px;
        line-height: 1.4;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Imports (after Streamlit init)
# ---------------------------------------------------------------------------
from src.crag.graph import run_crag
from src.domains.manager import get_domain_manager
from src.domains.uploader import render_upload_ui
from src.export.audit import export_session_pdf, load_audit_log, log_interaction
from src.generation.guardrails import validate_input
from src.memory.conversation import get_or_create_session
from src.utils.tracing import configure_tracing

configure_tracing()


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------


def _init_session() -> None:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state["messages"] = []  # list of display dicts
    if "domain_manager" not in st.session_state:
        st.session_state["domain_manager"] = get_domain_manager()
    if "conversation" not in st.session_state:
        st.session_state["conversation"] = get_or_create_session(
            st.session_state["session_id"]
        )
    if "total_queries" not in st.session_state:
        st.session_state["total_queries"] = 0
    if "total_latency_ms" not in st.session_state:
        st.session_state["total_latency_ms"] = 0.0


_init_session()

dm = st.session_state["domain_manager"]
conversation = st.session_state["conversation"]
session_id = st.session_state["session_id"]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚗️ ATANOR")
    st.markdown("*Knowledge Assistant — Rebis Labs*")
    st.divider()

    # Domain selector
    domains = dm.list_domains()
    domain_options = {d.display_name: d.domain_id for d in domains}
    selected_display = st.selectbox(
        "Dominio",
        options=list(domain_options.keys()),
        key="domain_select",
    )
    selected_domain_id = domain_options[selected_display]
    active_domain = dm.set_active_domain(selected_domain_id)

    st.divider()

    # Document upload
    render_upload_ui(
        domain_id=active_domain.domain_id,
        tenant_id="default",
        uploaded_by=session_id[:8],
    )

    st.divider()

    # System status
    st.markdown("### System Status")
    try:
        import chromadb
        from chromadb.config import Settings
        import config as cfg

        client = chromadb.PersistentClient(
            path=cfg.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        collection_name = f"atanor_{active_domain.domain_id}_default"
        try:
            col = client.get_collection(collection_name)
            n_docs = col.count()
        except Exception:
            n_docs = 0

        st.metric("Chunks nel DB", n_docs)
    except Exception:
        st.caption("DB non disponibile")

    avg_latency = (
        st.session_state["total_latency_ms"] / st.session_state["total_queries"]
        if st.session_state["total_queries"] > 0
        else 0
    )
    st.metric("Query nella sessione", st.session_state["total_queries"])
    st.metric("Latenza media", f"{avg_latency:.0f} ms")
    st.caption(f"Modello: `gpt-4o-mini` via OpenRouter")
    st.caption(f"Embedding: `BAAI/bge-m3` (locale)")

    st.divider()

    # Actions
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Nuova chat"):
            st.session_state["messages"] = []
            conversation.clear()
            st.session_state["total_queries"] = 0
            st.session_state["total_latency_ms"] = 0.0
            st.rerun()

    with col2:
        if st.button("📄 Esporta PDF"):
            audit_entries = load_audit_log(tenant_id="default")
            session_entries = [e for e in audit_entries if e.session_id == session_id]
            if session_entries:
                pdf_path = export_session_pdf(audit_entries, session_id)
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "⬇️ Scarica PDF",
                        data=f,
                        file_name=f"atanor_session_{session_id[:8]}.pdf",
                        mime="application/pdf",
                    )
            else:
                st.info("Nessuna interazione da esportare.")


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
import streamlit.components.v1 as _components

_toggle_col, _title_col = st.columns([1, 18])
with _toggle_col:
    _components.html(
        """
        <button onclick="(function(){
            var s = window.parent.document.querySelector('section[data-testid=\\'stSidebar\\']');
            if(s) s.style.display = (s.style.display === 'none') ? 'flex' : 'none';
        })()" title="Apri/chiudi pannello" style="
            background:transparent; border:1px solid #2E75B6; border-radius:6px;
            color:#2E75B6; font-size:1.1rem; padding:4px 12px; cursor:pointer;
            font-family:'Segoe UI',sans-serif; line-height:1.6;
        ">☰</button>
        """,
        height=42,
    )
with _title_col:
    st.markdown(f"## ⚗️ ATANOR &nbsp;·&nbsp; {active_domain.display_name}")
st.caption(
    "Fai domande sui documenti caricati. Le risposte sono sempre citate con le fonti."
)

# Render existing messages
for msg in st.session_state["messages"]:
    role = msg["role"]
    if role == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            css_class = "refused-answer" if msg.get("refused") else ""
            st.markdown(
                f'<div class="{css_class}">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
            # Sources expander
            if msg.get("citations"):
                with st.expander("📚 Fonti", expanded=False):
                    for cit in msg["citations"]:
                        st.markdown(
                            f"- **{cit['source_file']}** — p. {cit['page_number']}"
                        )

            # Metrics badge
            badges = ""
            if msg.get("latency_ms"):
                badges += f'<span class="metric-badge">⏱ {msg["latency_ms"]:.0f} ms</span>'
            if msg.get("tokens_total"):
                badges += f'<span class="metric-badge">🔤 {msg["tokens_total"]} token</span>'
            if msg.get("refused"):
                badges += '<span class="metric-badge" style="color:#AA0000">⛔ Rifiutata</span>'
            if badges:
                st.markdown(badges, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
user_input = st.chat_input("Fai una domanda…")

if user_input:
    # --- Guardrails ---
    guard = validate_input(user_input)
    if not guard.allowed:
        with st.chat_message("assistant"):
            st.warning(guard.refusal_message)
        st.stop()

    if guard.pii_warning:
        st.warning(guard.pii_warning)

    # --- Display user message ---
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # --- Update conversation buffer ---
    conversation.add_user_turn(user_input)

    # --- Stream response ---
    with st.chat_message("assistant"):
        t0 = time.time()
        full_answer = ""

        # Use streaming for the display; run full CRAG in background for metadata
        placeholder = st.empty()
        try:
            from src.generation.generator import stream_generate
            from src.retrieval.retriever import HybridRetriever
            from src.retrieval.reranker import rerank

            retriever = HybridRetriever(
                domain_id=active_domain.domain_id, tenant_id="default"
            )
            docs = retriever.retrieve(user_input)
            docs = rerank(user_input, docs)

            stream_text = ""
            for chunk in stream_generate(
                question=user_input,
                documents=docs,
                domain_display_name=active_domain.display_name,
                chat_history=conversation.to_dict_list()[:-1],  # exclude current user turn
                domain_system_prompt=active_domain.system_prompt_override,
            ):
                stream_text += chunk
                placeholder.markdown(stream_text + "▌")
            placeholder.markdown(stream_text)
            full_answer = stream_text

        except Exception as exc:
            # Fallback: use full CRAG pipeline (non-streaming)
            from src.crag.graph import run_crag as _run_crag

            result = _run_crag(
                question=user_input,
                domain_id=active_domain.domain_id,
                tenant_id="default",
                domain_display_name=active_domain.display_name,
                domain_system_prompt=active_domain.system_prompt_override,
                conversation_history=conversation.to_dict_list()[:-1],
            )
            placeholder.markdown(result.answer)
            full_answer = result.answer
            docs = []

        latency_ms = (time.time() - t0) * 1000

        # --- Run CRAG for full metadata (grading, citations, etc.) ---
        from src.crag.graph import run_crag

        result = run_crag(
            question=user_input,
            domain_id=active_domain.domain_id,
            tenant_id="default",
            domain_display_name=active_domain.display_name,
            domain_system_prompt=active_domain.system_prompt_override,
            conversation_history=conversation.to_dict_list()[:-1],
        )

        # Use the streamed text as the answer (more up-to-date) but keep result metadata
        result.answer = full_answer if full_answer else result.answer
        result.latency_ms = latency_ms

        # Citations
        if result.citations:
            with st.expander("📚 Fonti", expanded=False):
                for cit in result.citations:
                    st.markdown(f"- **{cit.source_file}** — p. {cit.page_number}")

        # Metrics
        badges = f'<span class="metric-badge">⏱ {latency_ms:.0f} ms</span>'
        badges += f'<span class="metric-badge">🔤 {result.tokens_used.total_tokens} token</span>'
        if result.refused:
            badges += '<span class="metric-badge" style="color:#AA0000">⛔ Rifiutata</span>'
        st.markdown(badges, unsafe_allow_html=True)

    # --- Update conversation buffer (assistant turn) ---
    conversation.add_assistant_turn(
        content=result.answer,
        citations=result.citations,
        refused=result.refused,
    )

    # --- Audit log ---
    log_interaction(
        session_id=session_id,
        question=user_input,
        result=result,
        domain=active_domain.domain_id,
        user_id="anonymous",
        tenant_id="default",
    )

    # --- Update session stats ---
    st.session_state["total_queries"] += 1
    st.session_state["total_latency_ms"] += latency_ms

    # --- Persist message for re-render ---
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": result.answer,
            "citations": [{"source_file": c.source_file, "page_number": c.page_number} for c in result.citations],
            "refused": result.refused,
            "latency_ms": latency_ms,
            "tokens_total": result.tokens_used.total_tokens,
        }
    )

    st.rerun()
