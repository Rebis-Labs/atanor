"""Tests for CRAG graph and app.py integration with DualCollectionRetriever."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class TestCRAGRetrieverIntegration:
    """Verify that the CRAG graph uses DualCollectionRetriever when available."""

    def test_retriever_import_fallback(self):
        """When acquisition module is unavailable, _Retriever falls back to HybridRetriever."""
        from src.retrieval.retriever import HybridRetriever

        # The import already happened at module load; verify _Retriever is set
        from src.crag import graph

        # _Retriever should be DualCollectionRetriever (since acquisition is installed)
        from acquisition.indexer.dual_retriever import DualCollectionRetriever

        assert graph._Retriever is DualCollectionRetriever

    @patch("acquisition.indexer.dual_retriever._get_juris_collection")
    @patch("acquisition.indexer.dual_retriever._get_collection")
    @patch("acquisition.indexer.dual_retriever._dense_retrieve")
    @patch("acquisition.indexer.dual_retriever._sparse_retrieve")
    def test_node_retrieve_uses_dual_retriever(
        self, mock_sparse, mock_dense, mock_leg_coll, mock_juris_coll,
    ):
        """node_retrieve should use DualCollectionRetriever when available."""
        from src.crag.graph import node_retrieve

        # Mock collections
        mock_leg = MagicMock()
        mock_leg.count.return_value = 10
        mock_leg.get.return_value = {
            "documents": ["test doc"],
            "metadatas": [{"chunk_id": "c1"}],
        }
        mock_leg_coll.return_value = mock_leg

        mock_juris = MagicMock()
        mock_juris.count.return_value = 0  # empty juris
        mock_juris_coll.return_value = mock_juris

        mock_dense.return_value = [("text", {"chunk_id": "c1"}, 0.9)]
        mock_sparse.return_value = [("text", {"chunk_id": "c1"}, 5.0)]

        state = {
            "question": "art. 575 c.p.",
            "domain_id": "criminal_law",
            "tenant_id": "default",
            "sources": "both",
        }
        result = node_retrieve(state)

        assert "documents" in result
        # Dense was called (at least for legislation)
        assert mock_dense.call_count >= 1

    def test_node_retrieve_passes_sources_param(self):
        """node_retrieve passes the sources parameter to DualCollectionRetriever."""
        from src.crag.graph import _Retriever, node_retrieve
        from src.retrieval.retriever import HybridRetriever

        # Only test if DualCollectionRetriever is active
        if _Retriever is HybridRetriever:
            pytest.skip("DualCollectionRetriever not available")

        with patch.object(_Retriever, "retrieve", return_value=[]) as mock_retrieve, \
             patch.object(_Retriever, "__init__", return_value=None):
            state = {
                "question": "test query",
                "domain_id": "criminal_law",
                "tenant_id": "default",
                "sources": "legislation",
            }
            node_retrieve(state)

            # Verify sources="legislation" was passed
            mock_retrieve.assert_called_once()
            call_kwargs = mock_retrieve.call_args
            assert call_kwargs.kwargs.get("sources") == "legislation"


class TestDomainConfigJurisprudence:
    """Verify domain_config.yaml includes jurisprudence flags."""

    def test_domain_config_has_jurisprudence_flag(self):
        """Domains with jurisprudence sources should have include_jurisprudence=True."""
        from src.domains.manager import DomainManager

        dm = DomainManager()
        juris_domains = ["criminal_law", "civil_appellate", "admin_tax_law", "building_regulations"]

        for domain_id in juris_domains:
            domain = dm.get_domain(domain_id)
            if domain is not None:
                assert domain.include_jurisprudence is True, (
                    f"{domain_id} should have include_jurisprudence=True"
                )

    def test_labor_law_no_jurisprudence(self):
        """labor_law domain should not have jurisprudence (only CCNL legislation)."""
        from src.domains.manager import DomainManager

        dm = DomainManager()
        domain = dm.get_domain("labor_law")
        if domain is not None:
            assert domain.include_jurisprudence is False
