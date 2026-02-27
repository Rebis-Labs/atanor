"""Tests for the DualCollectionRetriever.

Uses mocked ChromaDB collections to verify multi-collection query logic
without requiring actual embeddings or a running vector store.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.retriever import RetrievalResult


class TestDualCollectionRetriever:
    """Test the dual-collection retriever logic."""

    @patch("acquisition.indexer.dual_retriever._get_juris_collection")
    @patch("acquisition.indexer.dual_retriever._get_collection")
    @patch("acquisition.indexer.dual_retriever._dense_retrieve")
    @patch("acquisition.indexer.dual_retriever._sparse_retrieve")
    def test_both_collections_queried(
        self, mock_sparse, mock_dense, mock_leg_coll, mock_juris_coll,
    ):
        """When sources='both', both collections are queried."""
        from acquisition.indexer.dual_retriever import DualCollectionRetriever

        # Set up mock collections
        mock_leg = MagicMock()
        mock_leg.count.return_value = 10
        mock_leg.get.return_value = {"documents": ["leg doc"], "metadatas": [{"chunk_id": "leg1"}]}
        mock_leg_coll.return_value = mock_leg

        mock_juris = MagicMock()
        mock_juris.count.return_value = 5
        mock_juris.get.return_value = {"documents": ["juris doc"], "metadatas": [{"chunk_id": "juris1"}]}
        mock_juris_coll.return_value = mock_juris

        # Dense returns results from each collection
        mock_dense.side_effect = [
            [("leg text", {"chunk_id": "leg1", "source_type": "legislation"}, 0.9)],
            [("juris text", {"chunk_id": "juris1", "source_type": "jurisprudence"}, 0.85)],
        ]
        mock_sparse.side_effect = [
            [("leg text", {"chunk_id": "leg1", "source_type": "legislation"}, 5.0)],
            [("juris text", {"chunk_id": "juris1", "source_type": "jurisprudence"}, 4.0)],
        ]

        retriever = DualCollectionRetriever("admin_tax_law", include_jurisprudence=True)
        results = retriever.retrieve("art. 10 TU Edilizia", sources="both")

        assert len(results) >= 1
        # Both collections were queried (dense called twice)
        assert mock_dense.call_count == 2

    @patch("acquisition.indexer.dual_retriever._get_juris_collection")
    @patch("acquisition.indexer.dual_retriever._get_collection")
    @patch("acquisition.indexer.dual_retriever._dense_retrieve")
    @patch("acquisition.indexer.dual_retriever._sparse_retrieve")
    def test_legislation_only(
        self, mock_sparse, mock_dense, mock_leg_coll, mock_juris_coll,
    ):
        """When sources='legislation', only the legislation collection is queried."""
        from acquisition.indexer.dual_retriever import DualCollectionRetriever

        mock_leg = MagicMock()
        mock_leg.count.return_value = 10
        mock_leg.get.return_value = {"documents": ["doc"], "metadatas": [{"chunk_id": "c1"}]}
        mock_leg_coll.return_value = mock_leg

        mock_dense.return_value = [("text", {"chunk_id": "c1"}, 0.9)]
        mock_sparse.return_value = [("text", {"chunk_id": "c1"}, 5.0)]

        retriever = DualCollectionRetriever("criminal_law", include_jurisprudence=True)
        results = retriever.retrieve("art. 575 c.p.", sources="legislation")

        # Only one call to dense (legislation only)
        assert mock_dense.call_count == 1

    @patch("acquisition.indexer.dual_retriever._get_juris_collection")
    @patch("acquisition.indexer.dual_retriever._get_collection")
    def test_judgment_id_lookup(self, mock_leg_coll, mock_juris_coll):
        """Test direct judgment_id lookup for deep-reading follow-up."""
        from acquisition.indexer.dual_retriever import DualCollectionRetriever

        mock_juris = MagicMock()
        mock_juris.count.return_value = 5
        mock_juris.get.return_value = {
            "documents": [
                "Motivi della decisione: il principio...",
                "P.Q.M. La Corte accoglie...",
            ],
            "metadatas": [
                {
                    "chunk_type": "section",
                    "section_name": "motivi",
                    "judgment_id": "uuid-123",
                },
                {
                    "chunk_type": "section",
                    "section_name": "dispositivo",
                    "judgment_id": "uuid-123",
                },
            ],
        }
        mock_juris_coll.return_value = mock_juris
        mock_leg_coll.return_value = MagicMock()

        retriever = DualCollectionRetriever("admin_tax_law")
        results = retriever.retrieve_by_judgment_id("uuid-123")

        assert len(results) == 2
        assert results[0].metadata["section_name"] == "motivi"
        assert results[1].metadata["section_name"] == "dispositivo"
        assert results[0].retrieval_method == "judgment_id_lookup"

    @patch("acquisition.indexer.dual_retriever._get_juris_collection")
    @patch("acquisition.indexer.dual_retriever._get_collection")
    def test_empty_juris_collection_graceful(self, mock_leg_coll, mock_juris_coll):
        """If juris collection is empty, only legislation results are returned."""
        from acquisition.indexer.dual_retriever import DualCollectionRetriever

        mock_leg = MagicMock()
        mock_leg.count.return_value = 10
        mock_leg.get.return_value = {"documents": ["doc"], "metadatas": [{"chunk_id": "c1"}]}
        mock_leg_coll.return_value = mock_leg

        mock_juris = MagicMock()
        mock_juris.count.return_value = 0  # empty
        mock_juris_coll.return_value = mock_juris

        retriever = DualCollectionRetriever("criminal_law", include_jurisprudence=True)

        with patch("acquisition.indexer.dual_retriever._dense_retrieve") as mock_dense, \
             patch("acquisition.indexer.dual_retriever._sparse_retrieve") as mock_sparse:
            mock_dense.return_value = [("text", {"chunk_id": "c1"}, 0.9)]
            mock_sparse.return_value = [("text", {"chunk_id": "c1"}, 5.0)]

            results = retriever.retrieve("test query", sources="both")

            # Dense called only once (legislation only, juris skipped)
            assert mock_dense.call_count == 1

    def test_switch_domain_clears_juris(self):
        """Switching domain clears both collection caches."""
        from acquisition.indexer.dual_retriever import DualCollectionRetriever

        retriever = DualCollectionRetriever("criminal_law")
        retriever._collection = MagicMock()
        retriever._juris_collection = MagicMock()

        retriever.switch_domain("civil_appellate")

        assert retriever.domain_id == "civil_appellate"
        assert retriever._collection is None
        assert retriever._juris_collection is None
