"""PDF loading and text extraction using PyMuPDF."""

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

from src.utils.logger import get_logger

logger = get_logger(__name__)


class PageDocument:
    """Represents a single extracted page with metadata."""

    def __init__(
        self,
        text: str,
        source_file: str,
        page_number: int,
        total_pages: int,
        extraction_date: str,
        file_hash: str,
        uploaded_by: str = "system",
        domain: str = "labor_law",
    ) -> None:
        self.text = text
        self.metadata = {
            "source_file": source_file,
            "page_number": page_number,
            "total_pages": total_pages,
            "extraction_date": extraction_date,
            "file_hash": file_hash,
            "uploaded_by": uploaded_by,
            "domain": domain,
        }

    def __repr__(self) -> str:
        return (
            f"<PageDocument source={self.metadata['source_file']!r} "
            f"page={self.metadata['page_number']}/{self.metadata['total_pages']}>"
        )


def _compute_file_hash(file_path: str) -> str:
    """Compute SHA-256 hash of a file for idempotency checks."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_page_text(page: fitz.Page) -> str:
    """
    Extract text from a page, handling multi-column layouts by sorting
    text blocks by their vertical position.
    """
    blocks = page.get_text("blocks")  # list of (x0, y0, x1, y1, text, block_no, block_type)

    # Filter out image blocks (block_type == 1)
    text_blocks = [b for b in blocks if b[6] == 0]

    # Sort top-to-bottom, then left-to-right within the same horizontal band
    text_blocks.sort(key=lambda b: (round(b[1] / 20) * 20, b[0]))

    lines = [b[4].strip() for b in text_blocks if b[4].strip()]
    return "\n".join(lines)


def load_pdf(
    file_path: str,
    uploaded_by: str = "system",
    domain: str = "labor_law",
    original_filename: Optional[str] = None,
) -> list[PageDocument]:
    """
    Load a PDF file and extract text page-by-page.

    Args:
        file_path: Absolute or relative path to the PDF.
        uploaded_by: Identifier of who uploaded the file.
        domain: Domain this document belongs to.
        original_filename: Original filename (used when file_path is a temp file).

    Returns:
        List of PageDocument objects, one per non-empty page.
    """
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    file_hash = _compute_file_hash(str(path))
    extraction_date = datetime.utcnow().isoformat()
    source_file = original_filename or path.name

    logger.info("loading_pdf", path=str(path), hash=file_hash[:8])

    documents: list[PageDocument] = []
    try:
        doc = fitz.open(str(path))
        total_pages = len(doc)
        for page_num in range(total_pages):
            try:
                page = doc[page_num]
                text = _extract_page_text(page)
                if not text.strip():
                    logger.debug("skipping_empty_page", page=page_num + 1)
                    continue
                documents.append(
                    PageDocument(
                        text=text,
                        source_file=source_file,
                        page_number=page_num + 1,
                        total_pages=total_pages,
                        extraction_date=extraction_date,
                        file_hash=file_hash,
                        uploaded_by=uploaded_by,
                        domain=domain,
                    )
                )
            except Exception as exc:
                logger.warning("corrupt_page_skipped", page=page_num + 1, error=str(exc))
        doc.close()
    except Exception as exc:
        logger.error("pdf_load_failed", path=str(path), error=str(exc))
        raise

    logger.info(
        "pdf_loaded",
        source=source_file,
        pages_extracted=len(documents),
        total_pages=total_pages,
    )
    return documents


def load_directory(
    directory: str,
    uploaded_by: str = "system",
    domain: str = "labor_law",
) -> list[PageDocument]:
    """
    Load all PDFs from a directory.

    Returns:
        Flat list of PageDocuments from all PDFs found.
    """
    dir_path = Path(directory)
    pdf_files = sorted(dir_path.glob("**/*.pdf"))

    if not pdf_files:
        logger.warning("no_pdfs_found", directory=directory)
        return []

    all_docs: list[PageDocument] = []
    for pdf_path in pdf_files:
        try:
            docs = load_pdf(str(pdf_path), uploaded_by=uploaded_by, domain=domain)
            all_docs.extend(docs)
        except Exception as exc:
            logger.error("file_skipped", path=str(pdf_path), error=str(exc))

    logger.info("directory_loaded", directory=directory, total_pages=len(all_docs))
    return all_docs
