"""Integration tests: end-to-end pipeline with mocked crawlers.

Tests the full flow: crawl → clean → split → detect changes → chunk → index,
using mock HTTP responses so no real network calls are made.
"""

from __future__ import annotations

import asyncio
import json
import textwrap
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from acquisition.models.database import (
    Base,
    CrawlLog,
    DocumentRegistry,
    SourceHealth,
    get_engine,
    init_db,
)
from acquisition.models.schemas import (
    CrawlResult,
    CrawlStatus,
    CrawlerParams,
    JudgmentRaw,
    SourceConfig,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_db(tmp_path):
    """Create a temporary SQLite database and patch get_session / get_engine."""
    db_path = tmp_path / "test_integration.db"
    init_db(db_path)

    import acquisition.models.database as db_mod

    original_get_engine = db_mod.get_engine
    original_get_session = db_mod.get_session

    db_mod.get_engine = lambda p=None: original_get_engine(db_path)
    db_mod.get_session = lambda p=None: original_get_session(db_path)

    # Also patch in modules that import get_session directly
    import acquisition.indexer.change_detector as cd_mod
    import acquisition.indexer.index_updater as iu_mod
    import acquisition.pipeline as pipe_mod

    cd_mod.get_session = db_mod.get_session
    iu_mod.get_session = db_mod.get_session
    pipe_mod.get_session = db_mod.get_session

    yield db_path

    # Restore
    db_mod.get_engine = original_get_engine
    db_mod.get_session = original_get_session
    cd_mod.get_session = original_get_session
    iu_mod.get_session = original_get_session
    pipe_mod.get_session = original_get_session


@pytest.fixture()
def sample_legislation_text():
    """Sample Italian legislation text with 3 articles."""
    return textwrap.dedent("""\
        REGIO DECRETO 19 ottobre 1930, n. 1398
        Approvazione del testo definitivo del Codice Penale.

        Art. 1
        Reati e pene: disposizione espressa di legge
        Nessuno puo' essere punito per un fatto che non sia espressamente
        preveduto come reato dalla legge, ne' con pene che non siano da
        essa stabilite.

        Art. 2
        Successione di leggi penali
        1. Nessuno puo' essere punito per un fatto che, secondo la legge
        del tempo in cui fu commesso, non costituiva reato.
        2. Nessuno puo' essere punito per un fatto che, secondo una legge
        posteriore, non costituisce reato; e, se vi e' stata condanna,
        ne cessano l'esecuzione e gli effetti penali.

        Art. 3
        Obbligatorieta' della legge penale
        La legge penale italiana obbliga tutti coloro che, cittadini o
        stranieri, si trovano nel territorio dello Stato, salve le
        eccezioni stabilite dal diritto pubblico interno o dal diritto
        internazionale.
    """)


@pytest.fixture()
def legislation_source():
    """A mock legislation SourceConfig."""
    return SourceConfig(
        source_id="test_normattiva_cp",
        domain="criminal_law",
        display_name="Codice Penale (test)",
        crawler="normattiva",
        crawler_params=CrawlerParams(
            tipo_atto="REGIO DECRETO",
            numero=1398,
            anno=1930,
        ),
        expected_articles=3,
    )


@pytest.fixture()
def sample_judgment_jsonl(tmp_path):
    """Write a sample JSONL file with 2 JudgmentRaw objects."""
    judgments = [
        JudgmentRaw(
            source="openga",
            source_id="openga_cds_100_2023",
            court="Consiglio di Stato",
            court_section="Sez. IV",
            judgment_type="sentenza",
            number="100",
            year=2023,
            date_published=date(2023, 6, 15),
            materia="appalti",
            esito="accoglie",
            full_text=textwrap.dedent("""\
                REPUBBLICA ITALIANA
                IN NOME DEL POPOLO ITALIANO
                Il Consiglio di Stato in sede giurisdizionale
                Sezione Quarta

                SVOLGIMENTO DEL PROCESSO

                Con ricorso il sig. Bianchi impugnava il provvedimento
                dell'Amministrazione che negava il rilascio del permesso
                di costruire ai sensi dell'art. 10 D.P.R. 380/2001.

                MOTIVI DELLA DECISIONE

                Il ricorso e' fondato. L'art. 10 del D.P.R. 380/2001
                (Testo Unico Edilizia) stabilisce che il permesso di
                costruire e' richiesto per gli interventi di trasformazione
                urbanistica. La giurisprudenza consolidata (cfr. Cons. St.
                n. 5678/2020) ha chiarito che tale norma si applica anche
                ai casi di ristrutturazione edilizia pesante.
                L'Amministrazione ha errato nel ritenere inapplicabile
                l'art. 3, comma 1, lett. d) del medesimo Testo Unico.

                P.Q.M.

                Il Consiglio di Stato accoglie il ricorso e annulla il
                provvedimento impugnato.
            """),
            full_text_source="csv",
        ),
        JudgmentRaw(
            source="openga",
            source_id="openga_cds_200_2023",
            court="Consiglio di Stato",
            court_section="Sez. V",
            judgment_type="sentenza",
            number="200",
            year=2023,
            date_published=date(2023, 9, 20),
            materia="contratti_pubblici",
            esito="rigetta",
            full_text=textwrap.dedent("""\
                REPUBBLICA ITALIANA
                Il Consiglio di Stato Sezione Quinta

                SVOLGIMENTO DEL PROCESSO

                La societa' Alfa impugnava l'aggiudicazione disposta dalla
                stazione appaltante in favore della societa' Beta.

                MOTIVI DELLA DECISIONE

                Il ricorso e' infondato. L'art. 80 del D.Lgs. 50/2016
                (Codice dei contratti pubblici) prevede che le stazioni
                appaltanti escludano un operatore economico dalla
                partecipazione quando sussistono cause di esclusione.

                P.Q.M.

                Il Consiglio di Stato rigetta il ricorso.
            """),
            full_text_source="csv",
        ),
    ]
    path = tmp_path / "test_judgments.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for j in judgments:
            f.write(j.model_dump_json() + "\n")
    return path, judgments


@pytest.fixture()
def jurisprudence_source():
    """A mock jurisprudence SourceConfig."""
    return SourceConfig(
        source_id="test_openga_cds",
        domain="admin_tax_law",
        display_name="CdS Sentenze (test)",
        crawler="openga",
        source_type="jurisprudence",
        domains=["admin_tax_law"],
    )


# ---------------------------------------------------------------------------
# Legislation pipeline integration tests
# ---------------------------------------------------------------------------


class TestLegislationPipeline:
    """End-to-end test for the legislation processing path."""

    def test_clean_split_chunk(self, sample_legislation_text):
        """Test: raw text → clean → split → articles with correct structure."""
        from acquisition.processors.article_splitter import split_by_article
        from acquisition.processors.cleaner import clean_legal_text

        cleaned = clean_legal_text(sample_legislation_text)
        articles = split_by_article(cleaned)

        # Should have preamble + 3 articles
        art_nums = [a.article_number for a in articles]
        assert "1" in art_nums
        assert "2" in art_nums
        assert "3" in art_nums

        # Each article has a content hash
        for art in articles:
            assert art.content_hash
            assert len(art.content_hash) == 64

    def test_change_detection_first_crawl(self, tmp_db, sample_legislation_text):
        """First crawl: all articles should be 'added'."""
        from acquisition.indexer.change_detector import detect_changes
        from acquisition.processors.article_splitter import split_by_article
        from acquisition.processors.cleaner import clean_legal_text

        cleaned = clean_legal_text(sample_legislation_text)
        articles = split_by_article(cleaned)

        delta = detect_changes("test_first_crawl", articles)

        assert len(delta.added_articles) >= 3
        assert len(delta.modified_articles) == 0
        assert len(delta.deleted_articles) == 0
        assert not delta.requires_human_review

    def test_change_detection_no_change(self, tmp_db, sample_legislation_text):
        """Second crawl with same text: all articles should be 'unchanged'."""
        from acquisition.indexer.change_detector import detect_changes, save_article_hashes
        from acquisition.processors.article_splitter import split_by_article
        from acquisition.processors.cleaner import clean_legal_text

        cleaned = clean_legal_text(sample_legislation_text)
        articles = split_by_article(cleaned)

        # First crawl — saves hashes
        delta1 = detect_changes("test_no_change", articles)
        save_article_hashes("test_no_change", articles, "criminal_law")

        # Second crawl — same text
        delta2 = detect_changes("test_no_change", articles)

        assert len(delta2.unchanged_articles) >= 3
        assert len(delta2.added_articles) == 0
        assert len(delta2.modified_articles) == 0

    def test_change_detection_modification(self, tmp_db, sample_legislation_text):
        """Modify one article: should detect as 'modified'."""
        from acquisition.indexer.change_detector import detect_changes, save_article_hashes
        from acquisition.processors.article_splitter import split_by_article
        from acquisition.processors.cleaner import clean_legal_text

        cleaned = clean_legal_text(sample_legislation_text)
        articles = split_by_article(cleaned)

        # First crawl
        detect_changes("test_modify", articles)
        save_article_hashes("test_modify", articles, "criminal_law")

        # Modify article 2
        for art in articles:
            if art.article_number == "2":
                art.text = "Testo completamente modificato dalla riforma 2025."
                import hashlib
                art.content_hash = hashlib.sha256(art.text.encode()).hexdigest()

        # Second crawl
        delta = detect_changes("test_modify", articles)

        assert "2" in delta.modified_articles
        assert len(delta.modified_articles) == 1

    def test_chunker_bridge_produces_chunks(self, sample_legislation_text):
        """Test: articles → ChunkResult objects via the bridge."""
        from acquisition.indexer.chunker_bridge import chunk_articles
        from acquisition.processors.article_splitter import split_by_article
        from acquisition.processors.cleaner import clean_legal_text

        cleaned = clean_legal_text(sample_legislation_text)
        articles = split_by_article(cleaned)

        chunks = chunk_articles(
            articles,
            source_id="test_bridge",
            domain="criminal_law",
        )

        assert len(chunks) >= 3  # at least one chunk per article
        for chunk in chunks:
            assert chunk.text
            assert chunk.chunk_id.startswith("acq_test_bridge_art")
            assert chunk.metadata["source_type"] == "legislation"
            assert chunk.metadata["domain"] == "criminal_law"

    def test_metadata_extraction(self, sample_legislation_text, legislation_source):
        """Test metadata extraction from legislation header."""
        from acquisition.processors.metadata_enricher import extract_metadata

        meta = extract_metadata(sample_legislation_text, legislation_source)

        assert meta["source_id"] == "test_normattiva_cp"
        assert meta["domain"] == "criminal_law"
        assert meta["document_id"]  # generated

    def test_full_pipeline_mocked(self, tmp_db, sample_legislation_text, legislation_source):
        """Full pipeline with a mocked crawler returning sample legislation."""
        from acquisition.pipeline import _process_legislation

        result = CrawlResult(
            source_id=legislation_source.source_id,
            status=CrawlStatus.SUCCESS,
            content_hash="abc123",
            raw_text=sample_legislation_text,
        )

        # _process_legislation mutates result in-place
        _process_legislation(result, legislation_source)

        assert result.articles_found >= 3

    def test_crawl_log_written(self, tmp_db, legislation_source):
        """Verify crawl log entry is written to the database."""
        from acquisition.pipeline import _log_crawl

        result = CrawlResult(
            source_id=legislation_source.source_id,
            status=CrawlStatus.SUCCESS,
            content_hash="test_hash",
            articles_found=5,
            duration_seconds=1.23,
        )
        _log_crawl(result, legislation_source)

        from acquisition.models.database import get_session
        session = get_session()
        logs = session.query(CrawlLog).filter_by(source_id=legislation_source.source_id).all()
        session.close()

        assert len(logs) == 1
        assert logs[0].status == "success"
        assert logs[0].articles_added == 5

    def test_health_tracking(self, tmp_db, legislation_source):
        """Verify source health is updated on success and failure."""
        from acquisition.pipeline import _update_health
        from acquisition.models.database import get_session

        sid = legislation_source.source_id

        _update_health(sid, success=True)
        session = get_session()
        h = session.query(SourceHealth).filter_by(source_id=sid).first()
        assert h.consecutive_failures == 0
        assert h.last_success is not None
        session.close()

        _update_health(sid, success=False)
        session = get_session()
        h = session.query(SourceHealth).filter_by(source_id=sid).first()
        assert h.consecutive_failures == 1
        session.close()

        _update_health(sid, success=False)
        session = get_session()
        h = session.query(SourceHealth).filter_by(source_id=sid).first()
        assert h.consecutive_failures == 2
        session.close()

        _update_health(sid, success=True)
        session = get_session()
        h = session.query(SourceHealth).filter_by(source_id=sid).first()
        assert h.consecutive_failures == 0
        session.close()


# ---------------------------------------------------------------------------
# Jurisprudence pipeline integration tests
# ---------------------------------------------------------------------------


class TestJurisprudencePipeline:
    """End-to-end test for the jurisprudence processing path."""

    def test_judgment_parse_and_chunk(self, sample_judgment_jsonl):
        """Test: raw judgment → parse → chunk produces massima + section chunks."""
        from acquisition.processors.judgment_chunker import chunk_judgment
        from acquisition.processors.judgment_parser import parse_judgment

        _, judgments = sample_judgment_jsonl
        raw = judgments[0]

        parsed = parse_judgment(raw)

        assert parsed.judgment_id
        assert "motivi" in parsed.sections
        assert "dispositivo" in parsed.sections
        assert parsed.section_confidence > 0.5

        # Chunk without LLM massima (will use motivi fallback)
        chunks = chunk_judgment(parsed, massima=None)

        chunk_types = [c.metadata.get("chunk_type") for c in chunks]
        assert "massima" in chunk_types
        assert "section" in chunk_types

        # Verify massima chunk metadata
        massima_chunk = next(c for c in chunks if c.metadata["chunk_type"] == "massima")
        assert massima_chunk.metadata["court"] == "Consiglio di Stato"
        assert massima_chunk.metadata["year"] == 2023
        assert massima_chunk.metadata["source_type"] == "jurisprudence"

    def test_judgment_citations_extracted(self, sample_judgment_jsonl):
        """Test: article and judgment citations are correctly extracted."""
        from acquisition.processors.judgment_parser import parse_judgment

        _, judgments = sample_judgment_jsonl
        parsed = parse_judgment(judgments[0])

        # Should find art. 10 D.P.R. 380/2001 and art. 3
        art_nums = [c.articolo for c in parsed.articoli_citati]
        assert "10" in art_nums

        # Should find Cons. St. n. 5678/2020
        cited = parsed.sentenze_citate
        assert any(c.number == "5678" and c.year == 2020 for c in cited)

    def test_jurisprudence_jsonl_load(self, sample_judgment_jsonl):
        """Test: JSONL file loads correctly into JudgmentRaw objects."""
        path, expected = sample_judgment_jsonl

        from acquisition.models.schemas import JudgmentRaw

        loaded: list[JudgmentRaw] = []
        with open(path, "r") as f:
            for line in f:
                if line.strip():
                    loaded.append(JudgmentRaw.model_validate_json(line))

        assert len(loaded) == 2
        assert loaded[0].number == "100"
        assert loaded[1].number == "200"

    def test_dual_chunking_both_strategies(self, sample_judgment_jsonl):
        """Verify both Strategy A (massima) and Strategy B (sections) produce chunks."""
        from acquisition.processors.judgment_chunker import chunk_judgment
        from acquisition.processors.judgment_parser import parse_judgment

        _, judgments = sample_judgment_jsonl
        parsed = parse_judgment(judgments[0])
        chunks = chunk_judgment(parsed)

        massima_chunks = [c for c in chunks if c.metadata["chunk_type"] == "massima"]
        section_chunks = [c for c in chunks if c.metadata["chunk_type"] == "section"]

        assert len(massima_chunks) == 1  # exactly one massima per judgment
        assert len(section_chunks) >= 2  # at least motivi + dispositivo

        # Section chunks should have section_name metadata
        section_names = {c.metadata["section_name"] for c in section_chunks}
        assert "motivi" in section_names or "dispositivo" in section_names


# ---------------------------------------------------------------------------
# Registry integration tests
# ---------------------------------------------------------------------------


class TestRegistryIntegration:
    """Test the source registry YAML loads and queries correctly."""

    def test_load_registry(self):
        from acquisition.registry import load_registry

        # Clear cache to force reload
        import acquisition.registry as reg_mod
        reg_mod._registry_cache = None

        registry = load_registry()
        assert len(registry["legislation"]) >= 20
        assert len(registry["jurisprudence"]) >= 4

    def test_get_sources_by_domain(self):
        from acquisition.registry import get_sources_by_domain

        import acquisition.registry as reg_mod
        reg_mod._registry_cache = None

        sources = get_sources_by_domain("criminal_law")
        assert len(sources) >= 2  # at least CP + CPP

        # Verify they're all for criminal_law (or multi-domain including it)
        for src in sources:
            domains = [src.domain] + (src.domains or [])
            assert "criminal_law" in domains

    def test_get_source_by_id(self):
        from acquisition.registry import get_source_by_id

        import acquisition.registry as reg_mod
        reg_mod._registry_cache = None

        src = get_source_by_id("normattiva_codice_penale")
        assert src is not None
        assert src.domain == "criminal_law"
        assert src.crawler == "normattiva"

        # Non-existent source
        assert get_source_by_id("nonexistent") is None

    def test_crawler_mapping_complete(self):
        """Every crawler type referenced in the registry has an implementation."""
        from acquisition.pipeline import _CRAWLERS
        from acquisition.registry import load_registry

        import acquisition.registry as reg_mod
        reg_mod._registry_cache = None

        registry = load_registry()
        for group in registry.values():
            for src in group:
                assert src.crawler in _CRAWLERS, (
                    f"Source {src.source_id} uses crawler '{src.crawler}' "
                    f"which is not in _CRAWLERS registry"
                )
