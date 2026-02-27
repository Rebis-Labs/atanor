"""
CRAG state machine implemented with LangGraph.

Flow:
  RETRIEVE → GRADE_DOCUMENTS → DECIDE → (GENERATE | REWRITE | REFUSE)
  GENERATE → CHECK_HALLUCINATION → (CHECK_ANSWER | re-GENERATE)
  CHECK_ANSWER → (END | REWRITE | REFUSE)
"""

from typing import Annotated, Any, Optional

from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph

import config
from src.crag.grader import check_answer_quality, check_hallucination, grade_documents
from src.crag.rewriter import rewrite_query
from src.generation.generator import GenerationResult, generate
from src.retrieval.retriever import HybridRetriever, RetrievalResult
from src.utils.logger import get_logger

# Use DualCollectionRetriever when acquisition module is available;
# falls back to HybridRetriever (no jurisprudence) if not installed.
try:
    from acquisition.indexer.dual_retriever import DualCollectionRetriever as _Retriever
except ImportError:
    _Retriever = HybridRetriever  # type: ignore[misc,assignment]

logger = get_logger(__name__)

_REFUSAL_ANSWER = (
    "Non ho trovato informazioni sufficienti nella documentazione disponibile "
    "per rispondere a questa domanda."
)

# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------


class CRAGState(dict):
    """
    Typed LangGraph state dict.

    Keys:
        question (str): Current query (may be rewritten).
        original_question (str): The original user question.
        documents (list[RetrievalResult]): Retrieved docs.
        generation (Optional[GenerationResult]): Latest generation result.
        grade (str): 'all_relevant' | 'some_relevant' | 'none_relevant'.
        rewrite_count (int): Number of rewrites performed so far.
        max_rewrites (int): Upper bound on rewrites.
        conversation_history (list[dict]): Last N turns.
        domain_id (str): Active domain.
        tenant_id (str): Active tenant.
        domain_display_name (str): Human-readable domain label.
        domain_system_prompt (str): Optional prompt override.
        hallucination_retry (int): Number of hallucination retries used.
    """


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


def node_retrieve(state: CRAGState) -> CRAGState:
    """Retrieve documents for the current question, with optional reranking.

    Uses DualCollectionRetriever (legislation + jurisprudence) when the
    acquisition module is available, otherwise falls back to HybridRetriever.
    """
    retriever = _Retriever(
        domain_id=state.get("domain_id", "labor_law"),
        tenant_id=state.get("tenant_id", "default"),
    )

    # Pass sources parameter if DualCollectionRetriever is available
    retrieve_kwargs: dict = {}
    if _Retriever is not HybridRetriever:
        retrieve_kwargs["sources"] = state.get("sources", "both")

    if config.ENABLE_RERANKER:
        docs = retriever.retrieve(state["question"], top_n=config.TOP_K_RETRIEVAL, **retrieve_kwargs)
        from src.retrieval.reranker import rerank
        docs = rerank(state["question"], docs)
    else:
        docs = retriever.retrieve(state["question"], **retrieve_kwargs)

    logger.info("node_retrieve", n_docs=len(docs), question=state["question"][:60])
    return {**state, "documents": docs}


def node_grade_documents(state: CRAGState) -> CRAGState:
    """Grade each retrieved document for relevance."""
    docs: list[RetrievalResult] = state.get("documents", [])
    if not docs:
        return {**state, "grade": "none_relevant"}

    grades = grade_documents(state["question"], docs)

    relevant_ids = {g.chunk_id for g in grades if g.relevant}
    relevant_docs = [d for d in docs if d.chunk_id in relevant_ids]

    if len(relevant_docs) == len(docs):
        grade = "all_relevant"
    elif relevant_docs:
        grade = "some_relevant"
    else:
        grade = "none_relevant"

    logger.info(
        "node_grade_documents",
        grade=grade,
        total=len(docs),
        relevant=len(relevant_docs),
    )
    return {**state, "documents": relevant_docs, "grade": grade}


def node_decide(state: CRAGState) -> str:
    """
    Conditional edge: decide the next node based on grade and rewrite count.

    Returns a string node name for LangGraph routing.
    """
    grade = state.get("grade", "none_relevant")
    rewrite_count = state.get("rewrite_count", 0)
    max_rewrites = state.get("max_rewrites", 2)

    if grade in ("all_relevant", "some_relevant"):
        return "generate"
    elif rewrite_count < max_rewrites:
        return "rewrite"
    else:
        return "refuse"


def node_rewrite(state: CRAGState) -> CRAGState:
    """Rewrite the query and increment the rewrite counter."""
    rewritten = rewrite_query(state["question"])
    new_count = state.get("rewrite_count", 0) + 1
    logger.info("node_rewrite", attempt=new_count)
    return {**state, "question": rewritten, "rewrite_count": new_count}


def node_generate(state: CRAGState) -> CRAGState:
    """Generate an answer from the relevant documents."""
    result = generate(
        question=state.get("original_question", state["question"]),
        documents=state.get("documents", []),
        domain_display_name=state.get("domain_display_name", "knowledge base"),
        chat_history=state.get("conversation_history", []),
        conversation_turn=len(state.get("conversation_history", [])) // 2,
        domain_system_prompt=state.get("domain_system_prompt", ""),
    )
    logger.info("node_generate", refused=result.refused, latency_ms=result.latency_ms)
    return {**state, "generation": result}


def node_check_hallucination(state: CRAGState) -> str:
    """
    Conditional edge: check if the answer is grounded.
    Returns 'check_answer' if grounded, 'regenerate' if not (max 1 retry).
    """
    generation: Optional[GenerationResult] = state.get("generation")
    if generation is None or generation.refused:
        return "check_answer"

    docs: list[RetrievalResult] = state.get("documents", [])
    context = "\n\n".join(d.text for d in docs)

    grounded = check_hallucination(context, generation.answer)
    retry_count = state.get("hallucination_retry", 0)

    if grounded or retry_count >= 1:
        return "check_answer"
    else:
        logger.warning("hallucination_detected", retry=retry_count + 1)
        return "regenerate"


def node_regenerate(state: CRAGState) -> CRAGState:
    """Re-generate with hallucination_retry incremented."""
    updated = {**state, "hallucination_retry": state.get("hallucination_retry", 0) + 1}
    return node_generate(updated)


def node_check_answer(state: CRAGState) -> str:
    """
    Conditional edge: check if the answer addresses the question.
    Returns 'end' | 'rewrite' | 'refuse'.
    """
    generation: Optional[GenerationResult] = state.get("generation")
    if generation is None or generation.refused:
        return "end"

    adequate = check_answer_quality(
        state.get("original_question", state["question"]),
        generation.answer,
    )

    if adequate:
        return "end"

    rewrite_count = state.get("rewrite_count", 0)
    max_rewrites = state.get("max_rewrites", 2)
    if rewrite_count < max_rewrites:
        return "rewrite"
    return "refuse"


def node_refuse(state: CRAGState) -> CRAGState:
    """Return the standard refusal response."""
    from src.generation.generator import GenerationResult, TokenUsage

    refusal = GenerationResult(
        answer=_REFUSAL_ANSWER,
        citations=[],
        confidence=0.0,
        refused=True,
        tokens_used=TokenUsage(),
        latency_ms=0.0,
    )
    logger.info("node_refuse", question=state["question"][:60])
    return {**state, "generation": refusal}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_crag_graph() -> Any:
    """Build and compile the CRAG LangGraph state machine."""
    graph = StateGraph(dict)

    # Nodes
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("grade_documents", node_grade_documents)
    graph.add_node("rewrite", node_rewrite)
    graph.add_node("generate", node_generate)
    graph.add_node("regenerate", node_regenerate)
    graph.add_node("refuse", node_refuse)

    # Entry
    graph.set_entry_point("retrieve")

    # Fixed edges
    graph.add_edge("retrieve", "grade_documents")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("regenerate", "generate")  # loop back through generate
    graph.add_edge("refuse", END)

    # Conditional: after grading → decide routing
    graph.add_conditional_edges(
        "grade_documents",
        node_decide,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "refuse": "refuse",
        },
    )

    # Conditional: after generation → hallucination check
    graph.add_conditional_edges(
        "generate",
        node_check_hallucination,
        {
            "check_answer": "check_answer_node",
            "regenerate": "regenerate",
        },
    )

    # We need a passthrough node for check_answer since it's a conditional edge source
    def _passthrough(state: CRAGState) -> CRAGState:
        return state

    graph.add_node("check_answer_node", _passthrough)

    graph.add_conditional_edges(
        "check_answer_node",
        node_check_answer,
        {
            "end": END,
            "rewrite": "rewrite",
            "refuse": "refuse",
        },
    )

    return graph.compile()


# Singleton compiled graph
_compiled_graph: Any = None


def get_crag_graph() -> Any:
    """Return the singleton compiled CRAG graph."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_crag_graph()
    return _compiled_graph


def run_crag(
    question: str,
    domain_id: str = "labor_law",
    tenant_id: str = "default",
    domain_display_name: str = "knowledge base",
    domain_system_prompt: str = "",
    conversation_history: Optional[list[dict]] = None,
) -> GenerationResult:
    """
    Run the full CRAG pipeline for a user question.

    Args:
        question: The user's raw input.
        domain_id: Domain to search.
        tenant_id: Tenant's ChromaDB collection.
        domain_display_name: For the system prompt.
        domain_system_prompt: Optional domain-specific instructions.
        conversation_history: Previous turns for context-aware follow-ups.

    Returns:
        GenerationResult with the final answer (or refusal).
    """
    graph = get_crag_graph()
    initial_state: CRAGState = {
        "question": question,
        "original_question": question,
        "documents": [],
        "generation": None,
        "grade": "",
        "rewrite_count": 0,
        "max_rewrites": 2,
        "conversation_history": conversation_history or [],
        "domain_id": domain_id,
        "tenant_id": tenant_id,
        "domain_display_name": domain_display_name,
        "domain_system_prompt": domain_system_prompt,
        "hallucination_retry": 0,
    }

    final_state = graph.invoke(initial_state)
    result: Optional[GenerationResult] = final_state.get("generation")

    if result is None:
        from src.generation.generator import GenerationResult, TokenUsage

        result = GenerationResult(
            answer=_REFUSAL_ANSWER,
            refused=True,
            tokens_used=TokenUsage(),
        )

    return result
