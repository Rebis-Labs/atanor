"""Audit trail (JSONL) and PDF export for Q&A sessions."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

import config
from src.generation.generator import Citation, GenerationResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class AuditEntry(BaseModel):
    """A single logged Q&A interaction."""

    session_id: str
    timestamp: str
    question: str
    answer: str
    citations: list[Citation]
    refused: bool
    latency_ms: float
    domain: str
    user_id: str
    tokens_total: int = 0


# ---------------------------------------------------------------------------
# JSONL logging
# ---------------------------------------------------------------------------


def _audit_log_path(tenant_id: str) -> Path:
    """Return the JSONL audit log path for a tenant."""
    log_dir = Path(config.AUDIT_LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"audit_{tenant_id}.jsonl"


def log_interaction(
    session_id: str,
    question: str,
    result: GenerationResult,
    domain: str = "labor_law",
    user_id: str = "anonymous",
    tenant_id: str = "default",
) -> AuditEntry:
    """
    Append a Q&A interaction to the tenant's audit JSONL log.

    Args:
        session_id: Unique session identifier.
        question: The user's question.
        result: The GenerationResult from the CRAG pipeline.
        domain: Active domain ID.
        user_id: User identifier.
        tenant_id: Tenant for log file routing.

    Returns:
        The AuditEntry that was written.
    """
    entry = AuditEntry(
        session_id=session_id,
        timestamp=datetime.utcnow().isoformat(),
        question=question,
        answer=result.answer,
        citations=result.citations,
        refused=result.refused,
        latency_ms=result.latency_ms,
        domain=domain,
        user_id=user_id,
        tokens_total=result.tokens_used.total_tokens,
    )

    log_path = _audit_log_path(tenant_id)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")

    logger.info(
        "interaction_logged",
        session_id=session_id[:8],
        refused=entry.refused,
        tokens=entry.tokens_total,
    )
    return entry


def load_audit_log(tenant_id: str = "default") -> list[AuditEntry]:
    """Load all audit entries for a tenant from JSONL."""
    log_path = _audit_log_path(tenant_id)
    if not log_path.exists():
        return []

    entries = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(AuditEntry(**json.loads(line)))
                except Exception as exc:
                    logger.warning("audit_parse_error", error=str(exc))
    return entries


# ---------------------------------------------------------------------------
# PDF export
# ---------------------------------------------------------------------------


def export_session_pdf(
    entries: list[AuditEntry],
    session_id: str,
    output_path: Optional[str] = None,
) -> str:
    """
    Generate a professional PDF report of a Q&A session.

    Includes: session metadata, each Q&A pair with citations, timestamp,
    and a professional disclaimer footer.

    Args:
        entries: Audit entries for the session (from load_audit_log filtered by session_id).
        session_id: Session identifier for the report title.
        output_path: Optional output file path. Defaults to data/audit/export_{session_id}.pdf.

    Returns:
        Absolute path to the generated PDF file.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    if output_path is None:
        export_dir = Path(config.AUDIT_LOG_DIR)
        export_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(export_dir / f"export_{session_id[:8]}.pdf")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    PRIMARY_COLOR = colors.HexColor("#2E75B6")

    title_style = ParagraphStyle(
        "Title",
        parent=styles["Heading1"],
        textColor=PRIMARY_COLOR,
        fontSize=18,
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.grey,
        spaceAfter=12,
    )
    question_style = ParagraphStyle(
        "Question",
        parent=styles["Normal"],
        fontSize=11,
        textColor=PRIMARY_COLOR,
        fontName="Helvetica-Bold",
        spaceBefore=12,
        spaceAfter=4,
    )
    answer_style = ParagraphStyle(
        "Answer",
        parent=styles["Normal"],
        fontSize=10,
        spaceAfter=6,
        leading=14,
    )
    citation_style = ParagraphStyle(
        "Citation",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#555555"),
        leftIndent=12,
    )
    footer_style = ParagraphStyle(
        "Footer",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.grey,
        alignment=1,  # center
    )

    story = []

    # --- Header ---
    story.append(Paragraph("ATANOR — Resoconto Sessione", title_style))
    story.append(
        Paragraph(
            f"Session ID: {session_id} &nbsp;|&nbsp; "
            f"Generato: {datetime.utcnow().strftime('%d/%m/%Y %H:%M')} UTC",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", color=PRIMARY_COLOR, thickness=1))
    story.append(Spacer(1, 0.4 * cm))

    # --- Q&A pairs ---
    session_entries = [e for e in entries if e.session_id == session_id]

    if not session_entries:
        story.append(Paragraph("Nessuna interazione trovata per questa sessione.", answer_style))
    else:
        for i, entry in enumerate(session_entries, start=1):
            story.append(
                Paragraph(f"Domanda {i}: {_escape(entry.question)}", question_style)
            )

            answer_text = _escape(entry.answer)
            if entry.refused:
                answer_text = f'<i><font color="#AA0000">{answer_text}</font></i>'
            story.append(Paragraph(answer_text, answer_style))

            if entry.citations:
                story.append(Paragraph("<b>Fonti citate:</b>", citation_style))
                for cit in entry.citations:
                    story.append(
                        Paragraph(
                            f"• {_escape(cit.source_file)}, p. {cit.page_number}",
                            citation_style,
                        )
                    )

            # Metadata row
            meta = (
                f"<font color='grey' size='8'>Latenza: {entry.latency_ms:.0f} ms &nbsp;|&nbsp; "
                f"Token: {entry.tokens_total} &nbsp;|&nbsp; "
                f"Dominio: {entry.domain} &nbsp;|&nbsp; "
                f"{entry.timestamp[:19].replace('T', ' ')} UTC</font>"
            )
            story.append(Paragraph(meta, answer_style))
            story.append(HRFlowable(width="100%", color=colors.lightgrey, thickness=0.5))

    # --- Footer ---
    story.append(Spacer(1, 0.5 * cm))
    story.append(
        Paragraph(
            "Generato da ATANOR (Rebis Labs). "
            "Verificare sempre le informazioni con le fonti originali. "
            "Questo documento non costituisce consulenza legale.",
            footer_style,
        )
    )

    doc.build(story)
    logger.info("pdf_exported", path=output_path, entries=len(session_entries))
    return output_path


def _escape(text: str) -> str:
    """Escape XML special characters for ReportLab Paragraph."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
