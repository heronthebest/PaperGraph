"""UTF-8 study-sheet PDF exporter with page numbers using ReportLab."""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Register Unicode TTF fonts once per process (Windows + Linux/macOS fallbacks)
_FONT_REGULAR = "Helvetica"
_FONT_BOLD = "Helvetica-Bold"
_FONT_ITALIC = "Helvetica-Oblique"
_FONT_MONO = "Courier"
_FONTS_INITIALIZED = False


def _register_unicode_fonts() -> tuple[str, str, str, str]:
    global _FONT_REGULAR, _FONT_BOLD, _FONT_ITALIC, _FONT_MONO, _FONTS_INITIALIZED
    if _FONTS_INITIALIZED:
        return _FONT_REGULAR, _FONT_BOLD, _FONT_ITALIC, _FONT_MONO

    candidates = [
        # Windows Segoe UI (clean sans + good UTF-8 coverage)
        (
            "PG-Sans",
            Path(r"C:\Windows\Fonts\segoeui.ttf"),
            Path(r"C:\Windows\Fonts\segoeuib.ttf"),
            Path(r"C:\Windows\Fonts\segoeuii.ttf"),
        ),
        # Windows Arial fallback
        (
            "PG-Sans",
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
            Path(r"C:\Windows\Fonts\ariali.ttf"),
        ),
        # Linux DejaVu Sans
        (
            "PG-Sans",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
        ),
    ]

    for family, reg_p, bold_p, ital_p in candidates:
        if reg_p.exists():
            try:
                pdfmetrics.registerFont(TTFont(family, str(reg_p)))
                _FONT_REGULAR = family
                if bold_p.exists():
                    pdfmetrics.registerFont(TTFont(f"{family}-Bold", str(bold_p)))
                    _FONT_BOLD = f"{family}-Bold"
                else:
                    _FONT_BOLD = family
                if ital_p.exists():
                    pdfmetrics.registerFont(TTFont(f"{family}-Italic", str(ital_p)))
                    _FONT_ITALIC = f"{family}-Italic"
                else:
                    _FONT_ITALIC = family
                break
            except Exception:
                continue

    mono_candidates = [
        ("PG-Mono", Path(r"C:\Windows\Fonts\consola.ttf")),
        ("PG-Mono", Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")),
    ]
    for mname, mp in mono_candidates:
        if mp.exists():
            try:
                pdfmetrics.registerFont(TTFont(mname, str(mp)))
                _FONT_MONO = mname
                break
            except Exception:
                continue

    _FONTS_INITIALIZED = True
    return _FONT_REGULAR, _FONT_BOLD, _FONT_ITALIC, _FONT_MONO


# Convert common LaTeX macros into readable UTF-8 math for PDF rendering
_LATEX_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\\iint", "∬"),
    (r"\\iiint", "∭"),
    (r"\\int", "∫"),
    (r"\\sum", "∑"),
    (r"\\prod", "∏"),
    (r"\\infty", "∞"),
    (r"\\partial", "∂"),
    (r"\\nabla", "∇"),
    (r"\\Delta", "Δ"),
    (r"\\delta", "δ"),
    (r"\\epsilon", "ε"),
    (r"\\theta", "θ"),
    (r"\\lambda", "λ"),
    (r"\\mu", "μ"),
    (r"\\pi", "π"),
    (r"\\sigma", "σ"),
    (r"\\alpha", "α"),
    (r"\\beta", "β"),
    (r"\\gamma", "γ"),
    (r"\\implies", "⇒"),
    (r"\\Rightarrow", "⇒"),
    (r"\\rightarrow", "→"),
    (r"\\to\b", "→"),
    (r"\\le\b", "≤"),
    (r"\\leq\b", "≤"),
    (r"\\ge\b", "≥"),
    (r"\\geq\b", "≥"),
    (r"\\ne\b", "≠"),
    (r"\\neq\b", "≠"),
    (r"\\approx", "≈"),
    (r"\\times", "×"),
    (r"\\cdot", "·"),
    (r"\\pm", "±"),
    (r"\\in\b", "∈"),
    (r"\\subset", "⊂"),
    (r"\\forall", "∀"),
    (r"\\exists", "∃"),
    (r"\\left", ""),
    (r"\\right", ""),
    (r"\\,", " "),
    (r"\\;", " "),
    (r"\\quad", "  "),
    (r"\\qquad", "    "),
]


def _humanize_math(text: str) -> str:
    s = text.replace("$$", "")
    # Turn \frac{a}{b} into (a)/(b)
    for _ in range(3):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    # Turn \text{...} into plain text
    s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
    # Turn \sqrt{...} into sqrt(...)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
    for pattern, repl in _LATEX_REPLACEMENTS:
        s = re.sub(pattern, repl, s)
    # Strip remaining inline $ delimiters carefully (only math markers)
    s = s.replace("$", "")
    return s


def _inline_markup(raw: str, font_mono: str, font_bold: str, font_italic: str) -> str:
    s = html.escape(_humanize_math(raw))
    # Backtick code spans
    s = re.sub(
        r"`([^`]+)`",
        lambda m: f'<font name="{font_mono}" size="8.2" color="#0f172a">{m.group(1)}</font>',
        s,
    )
    # Highlight [chunk_id | p.X] citations
    s = re.sub(
        r"\[([^\[\]]+\|\s*p\.[^\[\]]+)\]",
        lambda m: f'<font name="{font_mono}" size="7.8" color="#0369a1">[{m.group(1)}]</font>',
        s,
    )
    # Bold **text**
    s = re.sub(r"\*\*([^*]+)\*\*", lambda m: f'<font name="{font_bold}">{m.group(1)}</font>', s)
    # Italic *text*
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", lambda m: f'<font name="{font_italic}">{m.group(1)}</font>', s)
    return s


class _NumberedCanvas(canvas.Canvas):
    """Two-pass canvas adding running header and 'Page X of Y' footer."""

    def __init__(self, *args: Any, subject_code: str = "", font_name: str = "Helvetica", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._subject_code = subject_code
        self._font_name = font_name

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int) -> None:
        width, height = A4
        self.saveState()
        self.setFont(self._font_name, 8)
        self.setFillColor(colors.HexColor("#64748b"))

        # Subtle header on pages 2+
        if self._pageNumber > 1:
            self.drawString(1.8 * cm, height - 1.1 * cm, f"PaperGraph Study Sheet — {self._subject_code}")
            self.setStrokeColor(colors.HexColor("#e2e8f0"))
            self.setLineWidth(0.5)
            self.line(1.8 * cm, height - 1.25 * cm, width - 1.8 * cm, height - 1.25 * cm)

        # Footer with page numbers on every page
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.5)
        self.line(1.8 * cm, 1.35 * cm, width - 1.8 * cm, 1.35 * cm)
        self.drawString(1.8 * cm, 0.9 * cm, f"{self._subject_code} · Generated by PaperGraph")
        self.drawRightString(width - 1.8 * cm, 0.9 * cm, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def _markdown_to_flowables(
    text: str,
    styles: dict[str, ParagraphStyle],
    font_mono: str,
    font_bold: str,
    font_italic: str,
) -> list[Any]:
    flowables: list[Any] = []
    lines = (text or "").replace("\r\n", "\n").split("\n")

    for raw in lines:
        line = raw.strip()
        if not line:
            flowables.append(Spacer(1, 3))
            continue
        if line in ("---", "***"):
            flowables.append(Spacer(1, 3))
            flowables.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#e2e8f0")))
            flowables.append(Spacer(1, 3))
            continue
        if line.startswith("### "):
            flowables.append(Paragraph(_inline_markup(line[4:], font_mono, font_bold, font_italic), styles["h3"]))
        elif line.startswith("#### "):
            flowables.append(Paragraph(_inline_markup(line[5:], font_mono, font_bold, font_italic), styles["h4"]))
        elif line.startswith("## "):
            flowables.append(Paragraph(_inline_markup(line[3:], font_mono, font_bold, font_italic), styles["h3"]))
        elif re.match(r"^[-*]\s+", line):
            bullet_text = re.sub(r"^[-*]\s+", "", line)
            flowables.append(
                Paragraph(
                    f"•  {_inline_markup(bullet_text, font_mono, font_bold, font_italic)}",
                    styles["bullet"],
                )
            )
        elif re.match(r"^\d+\.\s+", line):
            flowables.append(Paragraph(_inline_markup(line, font_mono, font_bold, font_italic), styles["bullet"]))
        elif line.startswith("|") and line.endswith("|"):
            # Render Markdown table rows cleanly as monospace lines
            flowables.append(
                Paragraph(
                    f'<font name="{font_mono}" size="8">{html.escape(_humanize_math(line))}</font>',
                    styles["mono_line"],
                )
            )
        else:
            flowables.append(Paragraph(_inline_markup(line, font_mono, font_bold, font_italic), styles["body"]))

    return flowables


def export_study_sheet_pdf(
    output_path: Path | str,
    subject_code: str,
    default_provider: str,
    results: list[dict[str, Any]],
) -> Path:
    """Render a clean UTF-8 PDF study sheet with page numbers and citations."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    font_reg, font_bold, font_ital, font_mono = _register_unicode_fonts()
    base = getSampleStyleSheet()

    styles = {
        "title": ParagraphStyle(
            "PGTitle",
            parent=base["Title"],
            fontName=font_bold,
            fontSize=19,
            leading=24,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=4,
            alignment=0,
        ),
        "meta": ParagraphStyle(
            "PGMeta",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#475569"),
        ),
        "q_header": ParagraphStyle(
            "PGQHeader",
            parent=base["Heading2"],
            fontName=font_bold,
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=12,
            spaceAfter=3,
        ),
        "q_prompt": ParagraphStyle(
            "PGQPrompt",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=9.8,
            leading=14,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=4,
        ),
        "q_meta": ParagraphStyle(
            "PGQMeta",
            parent=base["Normal"],
            fontName=font_ital,
            fontSize=8.3,
            leading=11,
            textColor=colors.HexColor("#64748b"),
            spaceAfter=6,
        ),
        "h3": ParagraphStyle(
            "PGH3",
            parent=base["Heading3"],
            fontName=font_bold,
            fontSize=10,
            leading=13.5,
            textColor=colors.HexColor("#0369a1"),
            spaceBefore=6,
            spaceAfter=2,
        ),
        "h4": ParagraphStyle(
            "PGH4",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=9.3,
            leading=13,
            textColor=colors.HexColor("#1e3a8a"),
            spaceBefore=4,
            spaceAfter=2,
        ),
        "body": ParagraphStyle(
            "PGBody",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=9.3,
            leading=13.5,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=3,
        ),
        "bullet": ParagraphStyle(
            "PGBullet",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=9.2,
            leading=13.2,
            leftIndent=12,
            firstLineIndent=-8,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=2,
        ),
        "mono_line": ParagraphStyle(
            "PGMonoLine",
            parent=base["Normal"],
            fontName=font_mono,
            fontSize=8,
            leading=11,
            leftIndent=6,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=1,
        ),
        "simple_title": ParagraphStyle(
            "PGSimpleTitle",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=9.2,
            leading=12.5,
            textColor=colors.HexColor("#047857"),
            spaceAfter=2,
        ),
        "simple_body": ParagraphStyle(
            "PGSimpleBody",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=8.9,
            leading=12.8,
            textColor=colors.HexColor("#064e3b"),
            spaceAfter=2,
        ),
        "cite_heading": ParagraphStyle(
            "PGCiteHeading",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#334155"),
            spaceBefore=6,
            spaceAfter=2,
        ),
        "cite": ParagraphStyle(
            "PGCite",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=7.8,
            leading=10.8,
            leftIndent=10,
            textColor=colors.HexColor("#475569"),
            spaceAfter=2,
        ),
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total_marks = sum(int(item.get("marks", 0)) for item in results)
    providers_used = sorted({item.get("provider_used", "") for item in results if item.get("provider_used")})

    story: list[Any] = [
        Paragraph(f"{html.escape(subject_code)} — PaperGraph Study Sheet", styles["title"]),
        Paragraph(
            f"Generated: {timestamp}  |  Questions: {len(results)}  |  Total Marks: {total_marks}  |  "
            f"Default Provider: {html.escape(default_provider)}  |  "
            f"Providers Used: {html.escape(', '.join(providers_used) or 'none')}",
            styles["meta"],
        ),
        Spacer(1, 6),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0ea5e9")),
        Spacer(1, 8),
    ]

    for idx, item in enumerate(results):
        qid = item.get("id", f"Q{idx + 1}")
        marks = item.get("marks", "")
        unit = item.get("unit")
        unit_badge = f"  ·  {html.escape(str(unit))}" if unit else ""
        header_text = f"{html.escape(str(qid))}  ({marks} Marks){unit_badge}"

        provider_str = str(item.get("provider_used") or "none")
        model_str = f" ({item['model_used']})" if item.get("model_used") else ""
        fb_str = f" — fallback after {item['fallback_reason']}" if item.get("fallback_reason") else ""

        # Keep question heading + prompt together at page breaks
        story.append(
            KeepTogether(
                [
                    Paragraph(header_text, styles["q_header"]),
                    Paragraph(f"Question: {_inline_markup(item.get('question', ''), font_mono, font_bold, font_ital)}", styles["q_prompt"]),
                    Paragraph(f"Provider: {html.escape(provider_str + model_str + fb_str)}", styles["q_meta"]),
                ]
            )
        )

        # Main exam-ready answer
        answer_text = item.get("exam_answer") or item.get("answer") or ""
        story.extend(_markdown_to_flowables(answer_text, styles, font_mono, font_bold, font_ital))

        # Separate Simple Explanation callout box when requested
        simple_text = (item.get("simple_explanation") or "").strip()
        if simple_text:
            story.append(Spacer(1, 5))
            callout_rows = [
                [Paragraph("Simple Explanation (Concept Intuition)", styles["simple_title"])],
                [Paragraph(_inline_markup(simple_text.replace("\n", " "), font_mono, font_bold, font_ital), styles["simple_body"])],
            ]
            callout = Table(callout_rows, colWidths=[17.4 * cm])
            callout.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
                        ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor("#10b981")),
                        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#a7f3d0")),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 9),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                    ]
                )
            )
            story.append(callout)

        # Citations
        citations = item.get("citations") or []
        story.append(Paragraph(f"Citations ({len(citations)})", styles["cite_heading"]))
        if citations:
            for c in citations:
                page_str = f"p.{c['page']}" if c.get("page") is not None else "p.?"
                score_str = f"{c['score']}" if c.get("score") is not None else "n/a"
                snippet = _humanize_math(str(c.get("snippet") or ""))
                story.append(
                    Paragraph(
                        f'<font name="{font_mono}" size="7.3" color="#0369a1">'
                        f'[{html.escape(str(c.get("chunk_id", "")))} | {page_str}]</font> '
                        f'(score {html.escape(score_str)}): {html.escape(snippet)}',
                        styles["cite"],
                    )
                )
        else:
            story.append(Paragraph("No matching syllabus/note citations.", styles["cite"]))

        if idx < len(results) - 1:
            story.append(Spacer(1, 8))
            story.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor("#cbd5e1")))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"{subject_code} — PaperGraph Study Sheet",
        author="PaperGraph",
    )

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedCanvas(
            *args, subject_code=subject_code, font_name=font_reg, **kwargs
        ),
    )
    return out_path
