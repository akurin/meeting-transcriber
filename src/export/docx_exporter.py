"""Professionally formatted DOCX export with per-speaker visual styles."""

from __future__ import annotations

import io
import logging
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from src.errors import ExportError
from src.export.common import (
    atomic_write_bytes,
    format_duration,
    format_timestamp,
    speaker_display,
)
from src.models import TranscriptDocument

logger = logging.getLogger(__name__)

# Dark text colour and light background colour per speaker.
SPEAKER_COLORS = [
    ("1F4E79", "DEEAF6"),  # blue
    ("7B2D26", "FBE5E3"),  # red
    ("375623", "E2EFDA"),  # green
    ("7030A0", "EADCF4"),  # purple
    ("7F6000", "FFF2CC"),  # gold
    ("0E6B6B", "D9F2F2"),  # teal
]


def _speaker_palette(speaker_id: str) -> tuple[str, str]:
    try:
        index = int(speaker_id.rsplit("_", 1)[-1]) - 1
    except (ValueError, IndexError):
        index = 0
    return SPEAKER_COLORS[index % len(SPEAKER_COLORS)]


def _shade_paragraph(paragraph, fill: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def _left_border(paragraph, color: str, size: int = 18) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), str(size))
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), color)
    borders.append(left)
    p_pr.append(borders)


def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def _add_page_number_footer(section) -> None:
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Generated locally by Meeting Transcriber  ·  page ")
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr)
    run._r.append(fld_char2)


def _set_page_size(section, page_size: str) -> None:
    if (page_size or "A4").upper() == "LETTER":
        section.page_width = Cm(21.59)
        section.page_height = Cm(27.94)
    else:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)


def render_docx(
    document: TranscriptDocument,
    speaker_names: dict[str, str] | None = None,
    page_size: str = "A4",
    include_words_appendix: bool = False,
) -> bytes:
    doc = Document()
    _set_page_size(doc.sections[0], page_size)
    _add_page_number_footer(doc.sections[0])

    core = doc.core_properties
    core.title = document.metadata.title or "Meeting transcript"
    core.subject = "Local multilingual meeting transcript (Russian/Polish)"
    core.author = "Meeting Transcriber"

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(4)
    # Ensure Cyrillic renders consistently in Word/LibreOffice.
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), "Calibri")
    rfonts.set(qn("w:cs"), "Calibri")

    title = doc.add_paragraph()
    title.paragraph_format.space_after = Pt(2)
    run = title.add_run(document.metadata.title or "Meeting transcript")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(12)
    sub = subtitle.add_run("Russian–Polish meeting · original languages preserved")
    sub.italic = True
    sub.font.size = Pt(10)
    sub.font.color.rgb = RGBColor(0x60, 0x60, 0x60)

    meta = document.metadata
    table = doc.add_table(rows=0, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.style = "Table Grid"
    rows = [
        ("Recording", meta.recording_filename or "—"),
        ("Duration", format_duration(meta.recording_duration) if meta.recording_duration else "—"),
        ("Created", meta.created_at),
        ("Transcription model", meta.transcriber_model or "—"),
        ("Diarization engine", meta.diarization_engine or "—"),
        ("Language strategy", meta.language_mode),
    ]
    if meta.source_track is not None:
        rows.append(("Audio track", str(meta.source_track)))
    for label, value in rows:
        cells = table.add_row().cells
        cells[0].width = Cm(4.0)
        cells[1].width = Cm(12.0)
        p0 = cells[0].paragraphs[0]
        r0 = p0.add_run(label)
        r0.bold = True
        r0.font.size = Pt(9)
        p0.paragraph_format.space_after = Pt(2)
        p1 = cells[1].paragraphs[0]
        r1 = p1.add_run(str(value))
        r1.font.size = Pt(9)
        p1.paragraph_format.space_after = Pt(2)
    doc.add_paragraph()

    doc.add_heading("Participants", level=1)
    speaker_ids = document.speakers()
    if not speaker_ids:
        doc.add_paragraph("No speaker-labelled segments.")
    for speaker in speaker_ids:
        color, _ = _speaker_palette(speaker)
        paragraph = doc.add_paragraph(style="List Bullet")
        run = paragraph.add_run(speaker_display(speaker, speaker_names))
        run.bold = True
        run.font.color.rgb = RGBColor.from_string(color)
        if speaker_names and speaker_names.get(speaker):
            note = paragraph.add_run("  — name supplied/confirmed by the user")
            note.italic = True
            note.font.size = Pt(8.5)
            note.font.color.rgb = RGBColor(0x70, 0x70, 0x70)
        else:
            note = paragraph.add_run("  — voice cluster (name not identified)")
            note.italic = True
            note.font.size = Pt(8.5)
            note.font.color.rgb = RGBColor(0x70, 0x70, 0x70)
    if meta.participants:
        p = doc.add_paragraph()
        p.add_run("Meeting participants: ").bold = True
        p.add_run(", ".join(meta.participants))

    if meta.warnings:
        doc.add_heading("Processing notes", level=2)
        for warning in meta.warnings:
            p = doc.add_paragraph(style="List Bullet")
            r = p.add_run(warning)
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0x7B, 0x2D, 0x26)

    if meta.summary and meta.summary.strip():
        doc.add_page_break()
        doc.add_heading("Meeting summary", level=1)
        p = doc.add_paragraph()
        r = p.add_run(meta.summary.strip())
        r.font.size = Pt(10.5)

    doc.add_page_break()
    doc.add_heading("Transcript", level=1)
    note = doc.add_paragraph()
    note_run = note.add_run(
        "Timestamps refer to the original recording. Speaker IDs identify distinct "
        "voices, not necessarily real-world identities. Text is not translated."
    )
    note_run.italic = True
    note_run.font.size = Pt(8.5)
    note_run.font.color.rgb = RGBColor(0x70, 0x70, 0x70)
    note.paragraph_format.space_after = Pt(10)

    for segment in document.segments:
        color, fill = _speaker_palette(segment.speaker_id)
        header = doc.add_paragraph()
        header.paragraph_format.space_before = Pt(10)
        header.paragraph_format.space_after = Pt(2)
        header.paragraph_format.keep_with_next = True
        _shade_paragraph(header, fill)
        _left_border(header, color)
        stamp = header.add_run(
            f"[{format_timestamp(segment.start)} - {format_timestamp(segment.end)}]  "
        )
        stamp.font.size = Pt(8.5)
        stamp.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
        speaker_run = header.add_run(speaker_display(segment.speaker_id, speaker_names))
        speaker_run.bold = True
        speaker_run.font.size = Pt(10)
        speaker_run.font.color.rgb = RGBColor.from_string(color)
        if segment.overlap:
            flag = header.add_run("   ⚠ possible overlap")
            flag.font.size = Pt(8)
            flag.font.color.rgb = RGBColor(0x9C, 0x5A, 0x00)
        if segment.language and segment.language not in {"ru"}:
            lang = header.add_run(f"   [{segment.language}]")
            lang.font.size = Pt(8)
            lang.font.color.rgb = RGBColor(0x80, 0x80, 0x80)

        body = doc.add_paragraph()
        body.paragraph_format.left_indent = Cm(0.25)
        body.paragraph_format.space_after = Pt(6)
        body_run = body.add_run(segment.text)
        body_run.font.size = Pt(10.5)

    if include_words_appendix and any(segment.words for segment in document.segments):
        doc.add_page_break()
        doc.add_heading("Appendix: word timestamps", level=1)
        for segment in document.segments:
            if not segment.words:
                continue
            p = doc.add_paragraph()
            p.add_run(f"[{format_timestamp(segment.start)}] {segment.speaker_id}: ").bold = True
            p.add_run(
                "  ".join(f"{w.word.strip()} ({w.start:.2f}–{w.end:.2f})" for w in segment.words)
            )
            for run in p.runs:
                run.font.size = Pt(8)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def export_docx(
    document: TranscriptDocument,
    path: str | Path,
    speaker_names: dict[str, str] | None = None,
    page_size: str = "A4",
    include_words_appendix: bool = False,
) -> Path:
    try:
        data = render_docx(
            document,
            speaker_names=speaker_names,
            page_size=page_size,
            include_words_appendix=include_words_appendix,
        )
        atomic_write_bytes(path, data)
    except Exception as exc:
        raise ExportError(f"Could not write DOCX transcript: {exc}") from exc
    return Path(path)
