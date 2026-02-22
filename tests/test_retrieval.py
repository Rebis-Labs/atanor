"""Tests for the retrieval pipeline."""

import pytest


def test_rrf_merges_results():
    """RRF should return at most top_n results from merged dense+sparse."""
    from src.retrieval.retriever import RetrievalResult, _reciprocal_rank_fusion

    def _make_result(text: str, chunk_id: str, score: float) -> tuple:
        return (text, {"chunk_id": chunk_id, "source_file": "f.pdf", "page_number": 1}, score)

    dense = [_make_result(f"dense doc {i}", f"d{i}", 0.9 - i * 0.1) for i in range(5)]
    sparse = [_make_result(f"sparse doc {i}", f"s{i}", 10 - i) for i in range(5)]

    fused = _reciprocal_rank_fusion(dense, sparse, k=60, top_n=5)
    assert len(fused) <= 5
    assert all(isinstance(r, RetrievalResult) for r in fused)


def test_rrf_higher_ranked_doc_gets_higher_score():
    """A document ranked #1 in both retrievers should have the highest RRF score."""
    from src.retrieval.retriever import _reciprocal_rank_fusion

    shared_text = "shared top doc"
    shared_meta = {"chunk_id": "shared", "source_file": "test.pdf", "page_number": 1}

    dense = [(shared_text, shared_meta, 0.99)] + [
        (f"dense {i}", {"chunk_id": f"d{i}", "source_file": "f.pdf", "page_number": i}, 0.5)
        for i in range(1, 5)
    ]
    sparse = [(shared_text, shared_meta, 9.9)] + [
        (f"sparse {i}", {"chunk_id": f"s{i}", "source_file": "f.pdf", "page_number": i}, 5.0)
        for i in range(1, 5)
    ]

    fused = _reciprocal_rank_fusion(dense, sparse, k=60, top_n=5)
    # The shared document should be ranked first
    assert fused[0].chunk_id == "shared"


def test_rrf_empty_inputs():
    """RRF with empty inputs should return empty list."""
    from src.retrieval.retriever import _reciprocal_rank_fusion

    assert _reciprocal_rank_fusion([], [], k=60, top_n=5) == []


def test_retrieval_result_properties():
    """RetrievalResult should expose source_file and page_number via properties."""
    from src.retrieval.retriever import RetrievalResult

    r = RetrievalResult(
        text="Test",
        metadata={"source_file": "test.pdf", "page_number": 3, "chunk_id": "abc"},
        retrieval_score=0.75,
        retrieval_method="both",
    )
    assert r.source_file == "test.pdf"
    assert r.page_number == 3
    assert r.chunk_id == "abc"
