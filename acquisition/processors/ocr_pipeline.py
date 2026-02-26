"""OCR pipeline for pre-2016 scanned legal PDFs.

Detection: tries PyMuPDF text extraction first; if result is too sparse
(< 100 chars per page on average), classifies as scanned and routes to OCR.

Supports two OCR engines (configurable via OCR_ENGINE):
- tesseract (default): fast, good for clean scans, requires system package
- easyocr: better on degraded scans, slower, pure Python

Post-processing fixes common OCR errors specific to Italian legal text.
"""

from __future__ import annotations

import statistics
from pathlib import Path

from acquisition.acq_config import OCR_ENGINE, OCR_MIN_CONFIDENCE
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Minimum average chars per page to consider the PDF as digital text
_DIGITAL_TEXT_THRESHOLD = 100


def extract_text_with_ocr_fallback(
    pdf_path: str | Path | bytes,
) -> tuple[str, str, float | None]:
    """Extract text from a PDF, falling back to OCR if needed.

    Args:
        pdf_path: Path to the PDF file, or raw PDF bytes.

    Returns:
        Tuple of (extracted_text, source_type, ocr_confidence).
        source_type is 'digital' or 'ocr'.
        ocr_confidence is None for digital text, 0-1 for OCR.
    """
    # Step 1: try digital extraction
    digital_text = _extract_digital(pdf_path)

    if _is_sufficient_text(digital_text):
        return digital_text, "digital", None

    logger.info("pdf_classified_as_scanned", threshold=_DIGITAL_TEXT_THRESHOLD)

    # Step 2: OCR extraction
    ocr_text, confidence = _extract_ocr(pdf_path)

    if confidence is not None and confidence < OCR_MIN_CONFIDENCE:
        logger.warning(
            "low_ocr_quality",
            confidence=round(confidence, 2),
            threshold=OCR_MIN_CONFIDENCE,
        )

    # Step 3: post-process OCR text
    ocr_text = _postprocess_ocr(ocr_text)

    return ocr_text, "ocr", confidence


# ---------------------------------------------------------------------------
# Digital extraction (PyMuPDF)
# ---------------------------------------------------------------------------


def _extract_digital(pdf_input: str | Path | bytes) -> str:
    """Extract text using PyMuPDF (digital text layer)."""
    import fitz

    if isinstance(pdf_input, bytes):
        doc = fitz.open(stream=pdf_input, filetype="pdf")
    else:
        doc = fitz.open(str(pdf_input))

    pages = []
    for page in doc:
        text = page.get_text("text")
        pages.append(text)
    doc.close()
    return "\n".join(pages)


def _is_sufficient_text(text: str) -> bool:
    """Check if extracted text has enough content to be considered digital."""
    if not text.strip():
        return False
    pages = text.split("\n\n")
    if not pages:
        return False
    avg_chars = statistics.mean(len(p.strip()) for p in pages if p.strip()) if any(p.strip() for p in pages) else 0
    return avg_chars >= _DIGITAL_TEXT_THRESHOLD


# ---------------------------------------------------------------------------
# OCR extraction
# ---------------------------------------------------------------------------


def _extract_ocr(pdf_input: str | Path | bytes) -> tuple[str, float | None]:
    """Run OCR on a PDF, returning (text, average_confidence)."""
    if OCR_ENGINE == "easyocr":
        return _ocr_easyocr(pdf_input)
    return _ocr_tesseract(pdf_input)


def _ocr_tesseract(pdf_input: str | Path | bytes) -> tuple[str, float | None]:
    """OCR using Tesseract via pytesseract + pdf2image."""
    try:
        from pdf2image import convert_from_bytes, convert_from_path
        import pytesseract
    except ImportError:
        logger.error(
            "ocr_deps_missing",
            message="Install: pip install pytesseract pdf2image. "
            "Also install Tesseract system package.",
        )
        return "", None

    # Convert PDF pages to images
    if isinstance(pdf_input, bytes):
        images = convert_from_bytes(pdf_input, dpi=300)
    else:
        images = convert_from_path(str(pdf_input), dpi=300)

    all_text: list[str] = []
    confidences: list[float] = []

    for i, image in enumerate(images):
        # Preprocessing: convert to grayscale for better OCR
        gray = image.convert("L")

        # Run Tesseract with Italian language and LSTM engine
        data = pytesseract.image_to_data(
            gray, lang="ita", output_type=pytesseract.Output.DICT,
            config="--oem 1 --psm 6",
        )

        page_text_parts: list[str] = []
        page_confidences: list[float] = []

        for j, text in enumerate(data["text"]):
            conf = int(data["conf"][j])
            if conf > 0 and text.strip():
                page_text_parts.append(text)
                page_confidences.append(conf / 100.0)

        page_text = " ".join(page_text_parts)
        all_text.append(page_text)

        if page_confidences:
            confidences.extend(page_confidences)

    full_text = "\n\n".join(all_text)
    avg_confidence = statistics.mean(confidences) if confidences else None

    logger.info(
        "tesseract_ocr_complete",
        pages=len(images),
        avg_confidence=round(avg_confidence, 2) if avg_confidence else None,
    )

    return full_text, avg_confidence


def _ocr_easyocr(pdf_input: str | Path | bytes) -> tuple[str, float | None]:
    """OCR using EasyOCR (better on degraded scans, slower)."""
    try:
        import easyocr
        from pdf2image import convert_from_bytes, convert_from_path
        import numpy as np
    except ImportError:
        logger.error(
            "ocr_deps_missing",
            message="Install: pip install easyocr pdf2image numpy",
        )
        return "", None

    if isinstance(pdf_input, bytes):
        images = convert_from_bytes(pdf_input, dpi=300)
    else:
        images = convert_from_path(str(pdf_input), dpi=300)

    reader = easyocr.Reader(["it"], gpu=False)
    all_text: list[str] = []
    confidences: list[float] = []

    for image in images:
        img_array = np.array(image)
        results = reader.readtext(img_array)

        page_parts: list[str] = []
        for _bbox, text, conf in results:
            page_parts.append(text)
            confidences.append(conf)

        all_text.append(" ".join(page_parts))

    full_text = "\n\n".join(all_text)
    avg_confidence = statistics.mean(confidences) if confidences else None

    logger.info(
        "easyocr_complete",
        pages=len(images),
        avg_confidence=round(avg_confidence, 2) if avg_confidence else None,
    )

    return full_text, avg_confidence


# ---------------------------------------------------------------------------
# Post-processing for Italian legal OCR
# ---------------------------------------------------------------------------

_OCR_FIXES: list[tuple[str, str]] = [
    # Apostrophe variants
    ("l ' ", "l'"),
    ("d ' ", "d'"),
    ("l' ", "l'"),
    ("d' ", "d'"),
    ("dell ' ", "dell'"),
    ("nell ' ", "nell'"),
    ("sull ' ", "sull'"),
    ("all ' ", "all'"),
    ("un ' ", "un'"),
    # Common OCR misreads in legal text
    ("Il ", "Il "),  # lowercase L misread as uppercase I
    ("articoIo", "articolo"),
    ("deIla", "della"),
    ("aIla", "alla"),
    ("neIla", "nella"),
    ("suIla", "sulla"),
    # Article number formatting
    ("Art .", "Art."),
    ("art .", "art."),
    ("D . Lgs .", "D.Lgs."),
    ("D . P . R .", "D.P.R."),
    ("c . c .", "c.c."),
    ("c . p .", "c.p."),
    ("c . p . c .", "c.p.c."),
    ("c . p . p .", "c.p.p."),
]


def _postprocess_ocr(text: str) -> str:
    """Fix common OCR errors specific to Italian legal text."""
    if not text:
        return text

    for old, new in _OCR_FIXES:
        text = text.replace(old, new)

    # Collapse multiple spaces
    import re
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
