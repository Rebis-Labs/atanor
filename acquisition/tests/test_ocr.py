"""Tests for the OCR pipeline.

Tests the detection logic and post-processing without requiring Tesseract
to be installed (OCR engine calls are tested with mocks).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from acquisition.processors.ocr_pipeline import (
    _is_sufficient_text,
    _postprocess_ocr,
    extract_text_with_ocr_fallback,
)


class TestDetection:
    def test_sufficient_digital_text(self):
        # 200 chars per "page" — clearly digital
        text = "A" * 200 + "\n\n" + "B" * 200
        assert _is_sufficient_text(text) is True

    def test_insufficient_text_triggers_ocr(self):
        # 10 chars per "page" — likely scanned
        text = "AB" + "\n\n" + "CD"
        assert _is_sufficient_text(text) is False

    def test_empty_text(self):
        assert _is_sufficient_text("") is False
        assert _is_sufficient_text("   ") is False


class TestPostprocessing:
    def test_apostrophe_fixes(self):
        text = "l ' articolo dell ' impresa nell ' ambito"
        result = _postprocess_ocr(text)
        assert "l'articolo" in result
        assert "dell'impresa" in result
        assert "nell'ambito" in result

    def test_legal_abbreviation_fixes(self):
        text = "ai sensi dell Art . 10 del D . Lgs . 50/2016"
        result = _postprocess_ocr(text)
        assert "Art." in result
        assert "D.Lgs." in result

    def test_code_abbreviation_fixes(self):
        text = "l art . 2043 c . c . e l art . 185 c . p ."
        result = _postprocess_ocr(text)
        assert "c.c." in result
        assert "c.p." in result

    def test_capital_i_for_lowercase_l(self):
        text = "articoIo deIla responsabiIità"
        result = _postprocess_ocr(text)
        assert "articolo" in result
        assert "della" in result

    def test_whitespace_normalization(self):
        text = "troppi   spazi   qui\n\n\n\ntroppe righe vuote"
        result = _postprocess_ocr(text)
        assert "  " not in result
        assert "\n\n\n" not in result

    def test_empty_input(self):
        assert _postprocess_ocr("") == ""
        assert _postprocess_ocr(None) is None


class TestFullPipeline:
    def test_digital_pdf_skips_ocr(self):
        """If digital extraction yields sufficient text, OCR is never called."""
        long_text = "Articolo 1.\n" * 50  # plenty of text

        with patch("acquisition.processors.ocr_pipeline._extract_digital") as mock_digital:
            mock_digital.return_value = long_text
            with patch("acquisition.processors.ocr_pipeline._extract_ocr") as mock_ocr:
                text, source, confidence = extract_text_with_ocr_fallback(b"fake_pdf")

                assert source == "digital"
                assert confidence is None
                mock_ocr.assert_not_called()

    def test_scanned_pdf_triggers_ocr(self):
        """If digital extraction yields sparse text, OCR is called."""
        sparse_text = "AB"  # too little text

        with patch("acquisition.processors.ocr_pipeline._extract_digital") as mock_digital:
            mock_digital.return_value = sparse_text
            with patch("acquisition.processors.ocr_pipeline._extract_ocr") as mock_ocr:
                mock_ocr.return_value = ("OCR extracted text here " * 10, 0.85)

                text, source, confidence = extract_text_with_ocr_fallback(b"fake_pdf")

                assert source == "ocr"
                assert confidence == 0.85
                mock_ocr.assert_called_once()
                assert "OCR extracted text" in text

    def test_low_confidence_still_returns_text(self):
        """Low OCR confidence is logged but text is still returned."""
        with patch("acquisition.processors.ocr_pipeline._extract_digital") as mock_digital:
            mock_digital.return_value = ""
            with patch("acquisition.processors.ocr_pipeline._extract_ocr") as mock_ocr:
                mock_ocr.return_value = ("Low quality text", 0.45)

                text, source, confidence = extract_text_with_ocr_fallback(b"fake_pdf")

                assert source == "ocr"
                assert confidence == 0.45
                assert text == "Low quality text"
