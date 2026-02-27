"""Tests for text processing pipeline (cleaner, article_splitter, judgment_parser)."""

import pytest

from acquisition.processors.article_splitter import split_by_article, split_ccnl_sections
from acquisition.processors.cleaner import clean_judgment_text, clean_legal_text
from acquisition.processors.judgment_parser import (
    _extract_article_citations,
    _extract_sentenza_citations,
    _split_sections,
    parse_judgment,
)
from acquisition.models.schemas import JudgmentRaw


class TestCleaner:
    def test_remove_page_numbers(self):
        text = "Some legal text.\n - 12 - \nMore text."
        result = clean_legal_text(text)
        assert " - 12 - " not in result
        assert "Some legal text." in result

    def test_remove_gazzetta_header(self):
        text = "Gazzetta Ufficiale Serie Generale n. 123\nArt. 1\nTesto."
        result = clean_legal_text(text)
        assert "Gazzetta Ufficiale" not in result
        assert "Art. 1" in result

    def test_remove_editorial_annotations(self):
        text = "Art. 1 ((nota editoriale)) Il testo dell'articolo."
        result = clean_legal_text(text)
        assert "((nota editoriale))" not in result
        assert "Il testo dell'articolo." in result

    def test_fix_ocr_apostrophes(self):
        text = "l 'articolo dell 'impresa nell 'ambito"
        result = clean_legal_text(text, fix_ocr=True)
        assert "l'" in result
        assert "dell'" in result
        assert "nell'" in result

    def test_normalize_whitespace(self):
        text = "Too   many   spaces.\n\n\n\nToo many blank lines."
        result = clean_legal_text(text)
        assert "  " not in result
        assert "\n\n\n" not in result

    def test_preserve_structure_for_judgments(self):
        text = "MOTIVI DELLA DECISIONE\n\nIl primo motivo.\n\nIl secondo motivo."
        result = clean_judgment_text(text)
        assert "MOTIVI DELLA DECISIONE" in result
        assert "\n\n" in result  # paragraph breaks preserved


class TestArticleSplitter:
    _SAMPLE_TEXT = """
Preambolo del codice penale.

Art. 1
Reati e pene: disposizione espressa di legge
Nessuno può essere punito per un fatto che non sia espressamente preveduto
come reato dalla legge, né con pene che non siano da essa stabilite.

Art. 2
Successione di leggi penali
1. Nessuno può essere punito per un fatto che, secondo la legge del tempo
in cui fu commesso, non costituiva reato.
2. Nessuno può essere punito per un fatto che, secondo una legge posteriore,
non costituisce reato.

Art. 2-bis
Confisca allargata
Il giudice può disporre la confisca dei beni.
"""

    def test_split_basic(self):
        articles = split_by_article(self._SAMPLE_TEXT)
        # Should have: preamble + art. 1 + art. 2 + art. 2-bis
        assert len(articles) >= 3
        art_nums = [a.article_number for a in articles]
        assert "1" in art_nums
        assert "2" in art_nums
        assert "2-bis" in art_nums

    def test_article_has_content_hash(self):
        articles = split_by_article(self._SAMPLE_TEXT)
        for art in articles:
            assert art.content_hash != ""
            assert len(art.content_hash) == 64  # SHA-256 hex

    def test_commi_split(self):
        articles = split_by_article(self._SAMPLE_TEXT)
        art2 = next(a for a in articles if a.article_number == "2")
        assert len(art2.commi) >= 2

    def test_empty_text(self):
        articles = split_by_article("")
        assert len(articles) == 1  # single unit
        assert articles[0].article_number == "0"

    def test_no_articles(self):
        text = "Just some plain text without article markers."
        articles = split_by_article(text)
        assert len(articles) == 1
        assert articles[0].article_number == "0"


class TestCCNLSplitter:
    _CCNL_TEXT = """
TITOLO I DISPOSIZIONI GENERALI

Art. 1
Ambito di applicazione
Il presente contratto si applica...

Art. 2
Decorrenza e durata
Il contratto decorre dal...

TITOLO II RAPPORTO DI LAVORO

Art. 3
Assunzione
L'assunzione del lavoratore...
"""

    def test_ccnl_split(self):
        articles = split_ccnl_sections(self._CCNL_TEXT)
        assert len(articles) >= 3
        # Check section metadata
        sections = {a.metadata.get("ccnl_section") for a in articles if a.metadata.get("ccnl_section")}
        assert len(sections) >= 1


class TestJudgmentParser:
    _JUDGMENT_TEXT = """
REPUBBLICA ITALIANA
IN NOME DEL POPOLO ITALIANO
LA CORTE SUPREMA DI CASSAZIONE
SEZIONE TERZA CIVILE
Composta dai magistrati:
Dott. Rossi - Presidente
Dott. Bianchi - Relatore

SVOLGIMENTO DEL PROCESSO

Con ricorso depositato il 15 marzo 2023, il sig. Verdi impugnava
la sentenza della Corte d'Appello di Roma n. 456/2022.

MOTIVI DELLA DECISIONE

Il primo motivo è fondato. L'art. 2043 c.c. stabilisce che qualunque
fatto doloso o colposo che cagiona ad altri un danno ingiusto obbliga
colui che ha commesso il fatto a risarcire il danno.
Come già affermato da Cass. n. 12345/2020, il principio generale di
responsabilità si estende anche ai casi di art. 1218 c.c.

P.Q.M.

La Corte accoglie il ricorso. Cassa la sentenza impugnata e rinvia.
"""

    def test_section_splitting(self):
        sections, confidence = _split_sections(self._JUDGMENT_TEXT)
        assert "intestazione" in sections or "svolgimento" in sections
        assert "motivi" in sections
        assert "dispositivo" in sections
        assert confidence > 0.5

    def test_article_citations(self):
        citations = _extract_article_citations(self._JUDGMENT_TEXT)
        art_nums = [c.articolo for c in citations]
        assert "2043" in art_nums
        assert "1218" in art_nums

    def test_sentenza_citations(self):
        citations = _extract_sentenza_citations(self._JUDGMENT_TEXT)
        assert len(citations) >= 1
        assert any(c.number == "12345" and c.year == 2020 for c in citations)

    def test_full_parse(self):
        raw = JudgmentRaw(
            source="sentenzeweb",
            source_id="test_cass_100_2023",
            court="Cassazione",
            court_section="Sez. III",
            number="100",
            year=2023,
            full_text=self._JUDGMENT_TEXT,
            full_text_source="html_parsed",
        )
        parsed = parse_judgment(raw)
        assert parsed.judgment_id  # UUID generated
        assert parsed.section_confidence > 0.5
        assert len(parsed.articoli_citati) >= 2
        assert len(parsed.sentenze_citate) >= 1


class TestChangeDetection:
    def test_detect_changes_import(self, tmp_path):
        """Smoke test: verify change_detector works with a fresh DB."""
        from acquisition.indexer.change_detector import detect_changes
        from acquisition.models.database import init_db
        from acquisition.models.schemas import ArticleUnit

        # Use a temp database so tests don't pollute production
        db_path = tmp_path / "test.db"
        init_db(db_path)

        # Patch get_session to use the temp DB
        import acquisition.indexer.change_detector as cd_module
        import acquisition.models.database as db_module

        original_get_session = db_module.get_session
        db_module.get_session = lambda db_path=db_path: original_get_session(db_path)
        cd_module.get_session = db_module.get_session

        try:
            articles = [
                ArticleUnit(article_number="1", text="test", content_hash="aaa"),
                ArticleUnit(article_number="2", text="test2", content_hash="bbb"),
            ]
            # With no stored hashes, all articles should be 'added'
            delta = detect_changes("nonexistent_source", articles)
            assert "1" in delta.added_articles
            assert "2" in delta.added_articles
        finally:
            db_module.get_session = original_get_session
