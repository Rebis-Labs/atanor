"""Tests for acquisition Pydantic schemas."""

from datetime import UTC, date, datetime

import pytest

from acquisition.models.schemas import (
    AcquiredDocument,
    ArticleCitedRef,
    ArticleUnit,
    ChangeDelta,
    CrawlResult,
    CrawlStatus,
    CrawlerParams,
    JudgmentCitedRef,
    JudgmentParsed,
    JudgmentRaw,
    MassimaResult,
    SourceConfig,
)


class TestSourceConfig:
    def test_minimal(self):
        cfg = SourceConfig(
            source_id="test_src",
            domain="criminal_law",
            display_name="Test Source",
            crawler="normattiva",
        )
        assert cfg.source_id == "test_src"
        assert cfg.schedule.value == "weekly"
        assert cfg.source_type == "legislation"

    def test_with_crawler_params(self):
        cfg = SourceConfig(
            source_id="normattiva_cp",
            domain="criminal_law",
            display_name="Codice Penale",
            crawler="normattiva",
            crawler_params=CrawlerParams(
                tipo_atto="REGIO DECRETO",
                numero=1398,
                anno=1930,
            ),
        )
        assert cfg.crawler_params.tipo_atto == "REGIO DECRETO"
        assert cfg.crawler_params.numero == 1398

    def test_jurisprudence_source(self):
        cfg = SourceConfig(
            source_id="openga_cds",
            domain="admin_tax_law",
            display_name="CdS Sentenze",
            crawler="openga",
            source_type="jurisprudence",
            domains=["admin_tax_law", "building_regulations"],
        )
        assert cfg.source_type == "jurisprudence"
        assert len(cfg.domains) == 2


class TestCrawlResult:
    def test_success(self):
        r = CrawlResult(
            source_id="test",
            status=CrawlStatus.SUCCESS,
            content_hash="abc123",
            articles_found=10,
        )
        assert r.status == CrawlStatus.SUCCESS
        assert r.articles_found == 10

    def test_failure(self):
        r = CrawlResult(
            source_id="test",
            status=CrawlStatus.FAILED,
            error_message="Connection timeout",
        )
        assert r.status == CrawlStatus.FAILED
        assert "timeout" in r.error_message.lower()


class TestArticleUnit:
    def test_basic(self):
        art = ArticleUnit(
            article_number="575",
            title="Omicidio",
            text="Chiunque cagiona la morte di un uomo...",
            content_hash="sha256hex",
        )
        assert art.article_number == "575"
        assert art.commi == []

    def test_with_commi(self):
        art = ArticleUnit(
            article_number="2",
            text="Il lavoratore ha diritto...",
            commi=["1. Prima disposizione.", "2. Seconda disposizione."],
            content_hash="sha256hex",
        )
        assert len(art.commi) == 2


class TestChangeDelta:
    def test_no_changes(self):
        delta = ChangeDelta(
            source_id="test",
            unchanged_articles=["1", "2", "3"],
        )
        assert not delta.requires_human_review
        assert len(delta.added_articles) == 0

    def test_review_flagged(self):
        delta = ChangeDelta(
            source_id="test",
            modified_articles=["1", "2", "3", "4", "5"],
            unchanged_articles=["6", "7"],
            requires_human_review=True,
            review_reason="5/7 articles changed (71%)",
        )
        assert delta.requires_human_review


class TestJudgmentRaw:
    def test_openga_judgment(self):
        j = JudgmentRaw(
            source="openga",
            source_id="openga_cds_123_2023",
            court="Consiglio di Stato",
            court_section="Sez. IV",
            judgment_type="sentenza",
            number="123",
            year=2023,
            date_published=date(2023, 6, 15),
            full_text="Il Consiglio di Stato in sede giurisdizionale...",
            full_text_source="csv",
        )
        assert j.source == "openga"
        assert j.year == 2023

    def test_with_official_massima(self):
        j = JudgmentRaw(
            source="corte_cost",
            source_id="corte_cost_1_2024",
            court="Corte Costituzionale",
            judgment_type="sentenza",
            number="1",
            year=2024,
            full_text="...",
            has_official_massima=True,
            official_massima="Il principio di...",
        )
        assert j.has_official_massima


class TestJudgmentParsed:
    def test_basic(self):
        raw = JudgmentRaw(
            source="openga",
            source_id="test_1_2023",
            court="TAR Lazio",
            number="1",
            year=2023,
            full_text="test text",
        )
        parsed = JudgmentParsed(
            judgment_id="uuid-test",
            raw=raw,
            sections={"motivi": "reasoning here"},
            section_confidence=0.67,
            articoli_citati=[
                ArticleCitedRef(atto="Codice Civile", articolo="2043"),
            ],
        )
        assert parsed.section_confidence == 0.67
        assert len(parsed.articoli_citati) == 1


class TestMassimaResult:
    def test_official(self):
        m = MassimaResult(
            judgment_id="test-id",
            text="Il principio generale...",
            is_official=True,
            is_generated=False,
            confidence=1.0,
        )
        assert m.is_official
        assert not m.is_generated

    def test_generated(self):
        m = MassimaResult(
            judgment_id="test-id",
            text="La Corte ha stabilito...",
            is_official=False,
            is_generated=True,
            generation_model="openai/gpt-4o-mini",
            confidence=0.85,
            generated_at=datetime.now(UTC),
        )
        assert m.is_generated
        assert m.generation_model == "openai/gpt-4o-mini"
