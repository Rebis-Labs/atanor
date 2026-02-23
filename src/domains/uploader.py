"""Client document upload and on-demand ingestion (Streamlit integration)."""

import io
import tempfile
from pathlib import Path
from typing import Optional

import config
from src.ingestion.embedder import ingest_file
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MB = 1024 * 1024


class UploadError(Exception):
    """Raised when an uploaded file fails validation."""


def _check_file_size(data: bytes, filename: str) -> None:
    """Raise UploadError if the file exceeds MAX_UPLOAD_SIZE_MB."""
    size_mb = len(data) / _MB
    if size_mb > config.MAX_UPLOAD_SIZE_MB:
        raise UploadError(
            f"File '{filename}' is {size_mb:.1f} MB, which exceeds the "
            f"{config.MAX_UPLOAD_SIZE_MB} MB per-file limit."
        )


def _validate_extension(filename: str) -> str:
    """Return the lowercase extension or raise UploadError if unsupported."""
    ext = Path(filename).suffix.lower()
    if ext not in (".pdf", ".docx"):
        raise UploadError(
            f"Unsupported file type '{ext}'. Only PDF and DOCX are accepted."
        )
    return ext


def process_upload(
    file_bytes: bytes,
    filename: str,
    domain_id: str,
    tenant_id: str = "default",
    uploaded_by: str = "user",
) -> dict:
    """
    Validate and ingest an uploaded document.

    Accepts PDF and DOCX files. DOCX files are converted to plain text
    before chunking and embedding.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename: Original filename (used for extension detection and metadata).
        domain_id: Target domain collection.
        tenant_id: Tenant identifier for collection isolation.
        uploaded_by: User identifier for audit metadata.

    Returns:
        Summary dict: {pages_extracted, chunks_created, chunks_stored, chunks_skipped}.

    Raises:
        UploadError: On validation failure.
    """
    _check_file_size(file_bytes, filename)
    ext = _validate_extension(filename)

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        if ext == ".docx":
            tmp_path = _convert_docx_to_pdf_text(file_bytes, tmp_path)

        summary = ingest_file(
            file_path=tmp_path,
            domain_id=domain_id,
            tenant_id=tenant_id,
            uploaded_by=uploaded_by,
            original_filename=filename,
        )
        summary["filename"] = filename
        logger.info("upload_processed", **summary)
        return summary

    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _convert_docx_to_pdf_text(file_bytes: bytes, tmp_path: str) -> str:
    """
    Convert a DOCX to a plain-text temp file for the ingestion pipeline.

    Since loader.py uses PyMuPDF (PDF-only), we extract DOCX text via
    python-docx and write it to a temporary .txt file that is then
    wrapped as a single-page PageDocument by ingest_file.
    """
    from docx import Document as DocxDocument

    docx = DocxDocument(io.BytesIO(file_bytes))
    full_text = "\n\n".join(para.text for para in docx.paragraphs if para.text.strip())

    txt_path = tmp_path.replace(".docx", ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    # Replace the temp file reference; old .docx tmp is cleaned by caller
    return txt_path


def render_upload_ui(
    domain_id: str,
    tenant_id: str = "default",
    uploaded_by: str = "user",
) -> Optional[dict]:
    """
    Render the Streamlit file uploader widget and trigger ingestion on upload.

    Must be called inside a Streamlit app context.

    Returns:
        Ingestion summary dict if a file was processed, else None.
    """
    import streamlit as st

    st.markdown("### 📄 Carica Documenti")
    from src.domains.manager import get_domain_manager
    _dm = get_domain_manager()
    _active = _dm.get_domain(domain_id)
    _domain_label = _active.display_name if _active else domain_id
    st.info(f"Dominio attivo: **{_domain_label}**")
    uploaded_file = st.file_uploader(
        "Trascina o seleziona un file (PDF / DOCX)",
        type=["pdf", "docx"],
        key=f"uploader_{domain_id}_{tenant_id}",
    )

    if uploaded_file is None:
        return None

    file_bytes = uploaded_file.read()
    size_mb = len(file_bytes) / _MB

    st.caption(f"File: **{uploaded_file.name}** — {size_mb:.2f} MB")

    if st.button("Avvia Ingestion", key=f"btn_ingest_{uploaded_file.name}"):
        with st.spinner("Elaborazione in corso…"):
            try:
                summary = process_upload(
                    file_bytes=file_bytes,
                    filename=uploaded_file.name,
                    domain_id=domain_id,
                    tenant_id=tenant_id,
                    uploaded_by=uploaded_by,
                )
                st.success(
                    f"✅ **{summary['filename']}** elaborato: "
                    f"{summary.get('pages_extracted', 0)} pagine, "
                    f"{summary.get('chunks_stored', 0)} chunk salvati, "
                    f"{summary.get('chunks_skipped', 0)} saltati (duplicati)."
                )
                return summary
            except UploadError as e:
                st.error(f"❌ {e}")
            except Exception as e:
                st.error(f"❌ Errore imprevisto: {e}")
                logger.error("upload_ui_error", error=str(e))

    return None
