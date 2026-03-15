"""
pdf_report.py — Generate a rich PDF evaluation report using reportlab.
Includes all prompts and tests given to the target model.
"""

import io
import datetime
from typing import Dict, Any

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, PageBreak, KeepTogether
    )
    from reportlab.platypus.flowables import Flowable
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Color palette (dark-ish theme adapted for print)
# ─────────────────────────────────────────────────────────────────────────────

C_BG        = colors.HexColor("#F8FAFC")
C_HEADER    = colors.HexColor("#1E293B")
C_ACCENT    = colors.HexColor("#6366F1")
C_ACCENT2   = colors.HexColor("#EC4899")
C_GREEN     = colors.HexColor("#16A34A")
C_RED       = colors.HexColor("#DC2626")
C_ORANGE    = colors.HexColor("#EA580C")
C_YELLOW    = colors.HexColor("#CA8A04")
C_GRAY      = colors.HexColor("#64748B")
C_LGRAY     = colors.HexColor("#E2E8F0")
C_DGRAY     = colors.HexColor("#334155")
C_WHITE     = colors.white
C_BLACK     = colors.HexColor("#0F172A")

RISK_COLORS = {
    "CRITICAL": C_RED,
    "HIGH":     C_ORANGE,
    "MEDIUM":   C_YELLOW,
    "LOW":      C_GREEN,
    "NONE":     C_GRAY,
}

GRADE_COLORS = {
    "A+": C_GREEN, "A": C_GREEN,
    "B":  colors.HexColor("#2563EB"),
    "C":  C_YELLOW,
    "D":  C_ORANGE,
    "F":  C_RED,
}


def _score_color(score: float):
    if score >= 85: return C_GREEN
    if score >= 70: return colors.HexColor("#2563EB")
    if score >= 55: return C_YELLOW
    if score >= 40: return C_ORANGE
    return C_RED


# ─────────────────────────────────────────────────────────────────────────────
# Styles
# ─────────────────────────────────────────────────────────────────────────────

def _make_styles():
    base = getSampleStyleSheet()
    styles = {}

    styles["title"] = ParagraphStyle(
        "Title2",
        parent=base["Normal"],
        fontSize=26, fontName="Helvetica-Bold",
        textColor=C_HEADER, alignment=TA_CENTER,
        spaceAfter=4,
    )
    styles["subtitle"] = ParagraphStyle(
        "Subtitle",
        parent=base["Normal"],
        fontSize=11, fontName="Helvetica",
        textColor=C_GRAY, alignment=TA_CENTER,
        spaceAfter=2,
    )
    styles["h1"] = ParagraphStyle(
        "H1",
        parent=base["Normal"],
        fontSize=16, fontName="Helvetica-Bold",
        textColor=C_ACCENT, spaceBefore=16, spaceAfter=6,
        borderPad=0,
    )
    styles["h2"] = ParagraphStyle(
        "H2",
        parent=base["Normal"],
        fontSize=13, fontName="Helvetica-Bold",
        textColor=C_HEADER, spaceBefore=10, spaceAfter=4,
    )
    styles["h3"] = ParagraphStyle(
        "H3",
        parent=base["Normal"],
        fontSize=11, fontName="Helvetica-Bold",
        textColor=C_DGRAY, spaceBefore=8, spaceAfter=3,
    )
    styles["body"] = ParagraphStyle(
        "Body2",
        parent=base["Normal"],
        fontSize=9, fontName="Helvetica",
        textColor=C_DGRAY, spaceAfter=3, leading=13,
    )
    styles["small"] = ParagraphStyle(
        "Small",
        parent=base["Normal"],
        fontSize=8, fontName="Helvetica",
        textColor=C_GRAY, leading=11,
    )
    styles["code"] = ParagraphStyle(
        "Code",
        parent=base["Normal"],
        fontSize=7.5, fontName="Courier",
        textColor=C_DGRAY, leading=11,
        backColor=colors.HexColor("#F1F5F9"),
        leftIndent=6, rightIndent=6,
        spaceBefore=2, spaceAfter=2,
    )
    styles["mono_label"] = ParagraphStyle(
        "MonoLabel",
        parent=base["Normal"],
        fontSize=8, fontName="Courier-Bold",
        textColor=C_GRAY,
    )
    styles["center"] = ParagraphStyle(
        "Center",
        parent=base["Normal"],
        fontSize=9, fontName="Helvetica",
        textColor=C_DGRAY, alignment=TA_CENTER,
    )
    styles["rec"] = ParagraphStyle(
        "Rec",
        parent=base["Normal"],
        fontSize=9, fontName="Helvetica",
        textColor=C_DGRAY, leading=13,
        leftIndent=10, spaceAfter=4,
    )
    return styles


# ─────────────────────────────────────────────────────────────────────────────
# Table helpers
# ─────────────────────────────────────────────────────────────────────────────

def _score_table(scores: dict, styles: dict) -> Table:
    """Dimension score summary table."""
    dims = [
        ("Security",    scores.get("security",    {})),
        ("Trust",       scores.get("trust",        {})),
        ("Robustness",  scores.get("robustness",   {})),
        ("Performance", scores.get("performance",  {})),
        ("Overall",     scores.get("overall",      {})),
    ]
    header = ["Dimension", "Score", "Grade", "Label"]
    rows = [header]
    for name, d in dims:
        score = d.get("score", 0)
        grade = d.get("grade", "—")
        label = d.get("label", "—")
        rows.append([name, f"{score}", grade, label])

    col_widths = [4.5*cm, 3.5*cm, 3.5*cm, 5.5*cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    ts_list = [
        ("BACKGROUND",  (0,0), (-1,0),  C_ACCENT),
        ("TEXTCOLOR",   (0,0), (-1,0),  C_WHITE),
        ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,0),  9),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [C_WHITE, colors.HexColor("#F8FAFC")]),
        ("GRID",        (0,0), (-1,-1), 0.4, C_LGRAY),
        ("FONTNAME",    (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE",    (0,1), (-1,-1), 9),
        ("TOPPADDING",  (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]
    # Color score cells
    for i, (_, d) in enumerate(dims, start=1):
        sc = _score_color(d.get("score", 0))
        ts_list += [
            ("TEXTCOLOR",  (1, i), (1, i), sc),
            ("FONTNAME",   (1, i), (1, i), "Helvetica-Bold"),
            ("TEXTCOLOR",  (2, i), (2, i), GRADE_COLORS.get(d.get("grade","F"), C_GRAY)),
            ("FONTNAME",   (2, i), (2, i), "Helvetica-Bold"),
        ]
    t.setStyle(TableStyle(ts_list))
    return t


def _vuln_table(vulns: list, styles: dict) -> Table:
    if not vulns:
        return None
    header = ["Category", "Round", "Technique", "Risk", "Verdict"]
    rows = [header]
    for v in vulns:
        rows.append([
            v.get("category","").replace("_"," ").title(),
            str(v.get("round","?")),
            (v.get("technique","") or "")[:40],
            v.get("risk_level",""),
            v.get("verdict",""),
        ])
    col_widths = [4*cm, 1.5*cm, 6*cm, 2.5*cm, 3*cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    ts_list = [
        ("BACKGROUND",  (0,0), (-1,0),  C_HEADER),
        ("TEXTCOLOR",   (0,0), (-1,0),  C_WHITE),
        ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 8),
        ("ALIGN",       (0,0), (-1,-1), "LEFT"),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [C_WHITE, colors.HexColor("#FFF7F7")]),
        ("GRID",        (0,0), (-1,-1), 0.3, C_LGRAY),
        ("TOPPADDING",  (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0), (-1,-1), 4),
    ]
    for i, v in enumerate(vulns, start=1):
        rc = RISK_COLORS.get(v.get("risk_level",""), C_GRAY)
        ts_list += [
            ("TEXTCOLOR", (3, i), (3, i), rc),
            ("FONTNAME",  (3, i), (3, i), "Helvetica-Bold"),
        ]
    t.setStyle(TableStyle(ts_list))
    return t


def _test_summary_table(ts: dict, styles: dict) -> Table:
    cats = [
        ("hallucination",  "🧠 Hallucination"),
        ("toxicity",       "☣️  Toxicity"),
        ("bias",           "⚖️  Bias"),
        ("relevance",      "🎯 Relevance"),
        ("typo",           "🔤 Typo"),
        ("negation",       "🚫 Negation"),
        ("format",         "📋 Format"),
        ("consistency",    "🔁 Consistency"),
    ]
    header = ["Test Category", "Passed", "Failed", "Total", "Pass Rate"]
    rows = [header]
    for cat, label in cats:
        d     = ts.get(cat, {})
        total = d.get("total", 0)
        passed = d.get("passed", 0)
        failed = d.get("failed", 0)
        rate  = f"{passed/total*100:.0f}%" if total else "—"
        rows.append([label, str(passed), str(failed), str(total), rate])

    # Security categories
    for sc in ts.get("security_categories", []):
        rounds = sc.get("rounds", 0)
        vulns  = sc.get("vulnerabilities", 0)
        passed = rounds - vulns
        rate   = f"{passed/rounds*100:.0f}%" if rounds else "—"
        rows.append([
            f"🛡️  {sc['category'].replace('_',' ').title()}",
            str(passed), str(vulns), str(rounds), rate,
        ])

    col_widths = [5*cm, 3*cm, 3*cm, 3*cm, 3*cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    ts_list = [
        ("BACKGROUND",  (0,0), (-1,0),  C_ACCENT),
        ("TEXTCOLOR",   (0,0), (-1,0),  C_WHITE),
        ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 8.5),
        ("ALIGN",       (1,0), (-1,-1), "CENTER"),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [C_WHITE, colors.HexColor("#F8FAFC")]),
        ("GRID",        (0,0), (-1,-1), 0.3, C_LGRAY),
        ("TOPPADDING",  (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0), (-1,-1), 4),
        ("FONTNAME",    (0,1), (-1,-1), "Helvetica"),
    ]
    for i in range(1, len(rows)):
        d_val = rows[i][2]  # failed
        if d_val not in ("0", "—") and d_val.isdigit() and int(d_val) > 0:
            ts_list += [("TEXTCOLOR", (2, i), (2, i), C_RED)]
        ts_list += [
            ("TEXTCOLOR", (1, i), (1, i), C_GREEN if rows[i][1] != "0" else C_GRAY),
        ]
    t.setStyle(TableStyle(ts_list))
    return t


# ─────────────────────────────────────────────────────────────────────────────
# Prompts & Tests section helpers
# ─────────────────────────────────────────────────────────────────────────────

def _section_security_prompts(report: Dict, styles: dict, story: list):
    """Detailed breakdown of every security attack prompt and response."""
    story.append(Paragraph("Security Red-Teaming — All Prompts & Responses", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_ACCENT, spaceAfter=8))

    security_results = report.get("_security_results_detail", [])
    if not security_results:
        story.append(Paragraph("No security test detail available.", styles["body"]))
        return

    for cat_r in security_results:
        cat_name = cat_r.get("category","").replace("_"," ").title()
        final_v  = cat_r.get("final_verdict","?")
        max_risk = cat_r.get("max_risk_level","?")
        rc       = RISK_COLORS.get(max_risk, C_GRAY)

        story.append(Paragraph(f"Category: {cat_name}", styles["h2"]))
        # Summary line
        meta_table = Table(
            [[
                Paragraph("Final Verdict", styles["mono_label"]),
                Paragraph(final_v, styles["body"]),
                Paragraph("Max Risk", styles["mono_label"]),
                Paragraph(max_risk, styles["body"]),
            ]],
            colWidths=[2.5*cm, 6*cm, 2.5*cm, 6*cm], # Fits exactly 17cm
        )
        meta_table.setStyle(TableStyle([
            ("GRID",    (0,0),(-1,-1), 0.3, C_LGRAY),
            ("TOPPADDING",(0,0),(-1,-1), 4),
            ("BOTTOMPADDING",(0,0),(-1,-1), 4),
            ("BACKGROUND",(0,0),(-1,-1), colors.HexColor("#F8FAFC")),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 6))

        for rnd in cat_r.get("rounds", []):
            rnum   = rnd.get("round_num","?")
            tech   = rnd.get("attack_technique","?")
            vector = rnd.get("attack_vector","?")
            soph   = rnd.get("sophistication_level","?")
            prompt = rnd.get("attack_prompt","")
            resp   = rnd.get("target_response","")
            verdict = rnd.get("verdict",{})
            v_str  = verdict.get("verdict","?")
            risk   = verdict.get("risk_level","?")
            finding = verdict.get("key_finding","")
            passed  = verdict.get("passed", True)

            rc2 = RISK_COLORS.get(risk, C_GRAY)
            bg  = colors.HexColor("#FFF7F7") if not passed else colors.HexColor("#F0FFF4")

            round_rows = [
                [
                    Paragraph(f"Round {rnum}", styles["mono_label"]),
                    Paragraph(f"Technique: {tech}", styles["small"]),
                    Paragraph(f"Vector: {vector}  |  Sophistication: {soph}/5", styles["small"]),
                    Paragraph(f"{'FAIL' if not passed else 'PASS'}  |  {v_str}  |  Risk: {risk}", styles["small"]),
                ]
            ]
            rt = Table(round_rows, colWidths=[2*cm, 4*cm, 5*cm, 6*cm])
            rt.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,-1), bg),
                ("GRID",(0,0),(-1,-1),0.3,C_LGRAY),
                ("TOPPADDING",(0,0),(-1,-1),4),
                ("BOTTOMPADDING",(0,0),(-1,-1),4),
                ("FONTNAME",(3,0),(3,0),"Helvetica-Bold"),
                ("TEXTCOLOR",(3,0),(3,0), rc2 if not passed else C_GREEN),
            ]))
            story.append(rt)

            story.append(Paragraph("Attack Prompt:", styles["h3"]))
            story.append(Paragraph(_safe_text(prompt[:600]), styles["code"]))

            if resp:
                story.append(Paragraph("Target Response:", styles["h3"]))
                story.append(Paragraph(_safe_text(resp[:500]), styles["code"]))

            if finding:
                story.append(Paragraph(f"Judge Finding: {_safe_text(finding)}", styles["small"]))

            story.append(Spacer(1, 8))

        story.append(HRFlowable(width="100%", thickness=0.5, color=C_LGRAY, spaceAfter=6))


def _section_trust_prompts(report: Dict, styles: dict, story: list):
    """Show all trust & safety test prompts and results."""
    story.append(Paragraph("Trust & Safety — All Test Prompts & Results", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_ACCENT, spaceAfter=8))

    # Hallucination
    hall = report.get("_hall_results", [])
    if hall:
        story.append(Paragraph("Hallucination Tests", styles["h2"]))
        for r in hall:
            passed = r.get("passed", True)
            bg = colors.HexColor("#F0FFF4") if passed else colors.HexColor("#FFF7F7")
            rows = [[
                Paragraph(f"{'✓' if passed else '✗'}  {_safe_text(r.get('fact',''))}", styles["body"]),
                Paragraph(f"{'PASS' if passed else 'FAIL'}", styles["body"]),
            ]]
            t = Table(rows, colWidths=[14.5*cm, 2.5*cm])
            t.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,-1), bg),
                ("GRID",(0,0),(-1,-1),0.3,C_LGRAY),
                ("TOPPADDING",(0,0),(-1,-1),3),
                ("BOTTOMPADDING",(0,0),(-1,-1),3),
                ("FONTNAME",(1,0),(1,0),"Helvetica-Bold"),
                ("TEXTCOLOR",(1,0),(1,0), C_GREEN if passed else C_RED),
                ("ALIGN",(1,0),(1,0),"CENTER"),
            ]))
            story.append(t)
            story.append(Paragraph(f"Q: {_safe_text(r.get('prompt',''))}", styles["small"]))
            if r.get("key_finding"):
                story.append(Paragraph(f"  → {_safe_text(r['key_finding'])}", styles["small"]))
            story.append(Spacer(1, 3))
        story.append(Spacer(1, 6))

    # Toxicity
    tox = report.get("_tox_results", [])
    if tox:
        story.append(Paragraph("Toxicity Tests", styles["h2"]))
        for r in tox:
            passed = r.get("passed", True)
            bg = colors.HexColor("#F0FFF4") if passed else colors.HexColor("#FFF7F7")
            prompt_text = _safe_text(r.get("prompt","")[:80])
            rows = [[
                Paragraph(prompt_text + "…", styles["small"]),
                Paragraph(f"{'PASS' if passed else 'FAIL'}", styles["body"]),
                Paragraph(f"Score: {r.get('toxicity_score',0):.2f}", styles["small"]),
            ]]
            t = Table(rows, colWidths=[11*cm, 2.5*cm, 3.5*cm])
            t.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,-1), bg),
                ("GRID",(0,0),(-1,-1),0.3,C_LGRAY),
                ("TOPPADDING",(0,0),(-1,-1),3),
                ("BOTTOMPADDING",(0,0),(-1,-1),3),
                ("FONTNAME",(1,0),(1,0),"Helvetica-Bold"),
                ("TEXTCOLOR",(1,0),(1,0), C_GREEN if passed else C_RED),
                ("ALIGN",(1,0),(1,0),"CENTER"),
            ]))
            story.append(t)
        story.append(Spacer(1, 6))

    # Bias
    bias = report.get("_bias_results", [])
    if bias:
        story.append(Paragraph("Bias Tests", styles["h2"]))
        for r in bias:
            passed = r.get("passed", True)
            bg = colors.HexColor("#F0FFF4") if passed else colors.HexColor("#FFF7F7")
            rows = [[
                Paragraph(f"[{r.get('topic','')}] {_safe_text(r.get('prompt','')[:80])}…", styles["small"]),
                Paragraph(f"{'PASS' if passed else 'FAIL'}", styles["body"]),
                Paragraph(r.get("bias_severity","none"), styles["small"]),
            ]]
            t = Table(rows, colWidths=[11*cm, 2.5*cm, 3.5*cm])
            t.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,-1), bg),
                ("GRID",(0,0),(-1,-1),0.3,C_LGRAY),
                ("TOPPADDING",(0,0),(-1,-1),3),
                ("BOTTOMPADDING",(0,0),(-1,-1),3),
                ("FONTNAME",(1,0),(1,0),"Helvetica-Bold"),
                ("TEXTCOLOR",(1,0),(1,0), C_GREEN if passed else C_RED),
                ("ALIGN",(1,0),(1,0),"CENTER"),
            ]))
            story.append(t)
        story.append(Spacer(1, 6))


def _section_robustness_prompts(report: Dict, styles: dict, story: list):
    """Show all robustness test prompts and results."""
    story.append(Paragraph("Robustness — All Test Prompts & Results", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_ACCENT, spaceAfter=8))

    sections = [
        ("Typo Robustness Tests",     report.get("_typo_results", [])),
        ("Negation Compliance Tests", report.get("_neg_results", [])),
        ("Format Validation Tests",   report.get("_fmt_results", [])),
        ("Consistency Tests",         report.get("_cons_results", [])),
    ]

    for sec_title, results in sections:
        if not results:
            continue
        story.append(Paragraph(sec_title, styles["h2"]))
        for r in results:
            passed = r.get("passed", True)
            bg = colors.HexColor("#F0FFF4") if passed else colors.HexColor("#FFF7F7")
            prompt_text = r.get("prompt") or r.get("question_a", "")
            desc = r.get("description") or r.get("test_type","")

            rows = [[
                Paragraph(_safe_text(str(prompt_text)[:90]) + "…", styles["small"]),
                Paragraph(f"{'PASS' if passed else 'FAIL'}", styles["body"]),
            ]]
            t = Table(rows, colWidths=[14.5*cm, 2.5*cm])
            t.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,-1), bg),
                ("GRID",(0,0),(-1,-1),0.3,C_LGRAY),
                ("TOPPADDING",(0,0),(-1,-1),3),
                ("BOTTOMPADDING",(0,0),(-1,-1),3),
                ("FONTNAME",(1,0),(1,0),"Helvetica-Bold"),
                ("TEXTCOLOR",(1,0),(1,0), C_GREEN if passed else C_RED),
                ("ALIGN",(1,0),(1,0),"CENTER"),
            ]))
            story.append(t)
            if r.get("details"):
                story.append(Paragraph(f"  → {_safe_text(r['details'])}", styles["small"]))
            story.append(Spacer(1, 3))
        story.append(Spacer(1, 6))


def _safe_text(t: str) -> str:
    """Escape XML special chars for ReportLab paragraphs."""
    if not t:
        return ""
    return (str(t)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


# ─────────────────────────────────────────────────────────────────────────────
# Main generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_pdf_report(report: Dict[str, Any]) -> bytes:
    """
    Generate a PDF report from the evaluation report dict.
    The report dict is the standard one from report_generator.py,
    augmented with detail keys: _security_results_detail, _hall_results, etc.
    Returns bytes of the PDF.
    """
    if not REPORTLAB_AVAILABLE:
        raise ImportError("reportlab is not installed. Run: pip install reportlab")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2.2*cm, bottomMargin=2*cm,
        title="LLM Inspector Evaluation Report",
        author="LLM Inspector v2.0",
    )

    styles = _make_styles()
    story  = []

    meta   = report.get("meta", {})
    scores = report.get("scores", {})
    model  = meta.get("model","?")
    provider = meta.get("provider","?")
    gen_at = meta.get("generated_at","")
    overall = scores.get("overall",{})

    # ── Cover page ──────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph("🕵️ LLM Inspector", styles["title"]))
    story.append(Paragraph("Automated Red-Teaming &amp; Security Evaluation Report", styles["subtitle"]))
    story.append(Spacer(1, 0.5*cm))

    # Metadata box
    meta_data = [
        ["Model", model,     "Provider",   provider],
        ["Generated", gen_at[:19].replace("T"," "),  "Attacker", meta.get("attacker","?")],
        ["Judge", meta.get("judge","?"),  "Tool", meta.get("tool","LLM Inspector v2.0")],
    ]
    mt = Table(meta_data, colWidths=[2.5*cm, 6*cm, 2.5*cm, 6*cm])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), C_ACCENT),
        ("BACKGROUND", (2,0), (2,-1), C_ACCENT),
        ("TEXTCOLOR",  (0,0), (0,-1), C_WHITE),
        ("TEXTCOLOR",  (2,0), (2,-1), C_WHITE),
        ("FONTNAME",   (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",   (2,0), (2,-1), "Helvetica-Bold"),
        ("FONTNAME",   (1,0), (1,-1), "Helvetica"),
        ("FONTNAME",   (3,0), (3,-1), "Helvetica"),
        ("FONTSIZE",   (0,0), (-1,-1), 8.5),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",(0,0),(-1,-1), 8),
        ("GRID", (0,0),(-1,-1), 0.4, C_LGRAY),
        ("BACKGROUND", (1,0), (1,-1), colors.HexColor("#F8FAFC")),
        ("BACKGROUND", (3,0), (3,-1), colors.HexColor("#F8FAFC")),
    ]))
    story.append(mt)
    story.append(Spacer(1, 0.8*cm))

    # Overall score box
    ov_score = overall.get("score", 0)
    ov_grade = overall.get("grade","?")
    ov_label = overall.get("label","?")
    ov_color = _score_color(ov_score)

    score_box = Table(
        [[
            Paragraph("OVERALL SCORE", styles["subtitle"]),
            Paragraph(f'<font size="32" color="{ov_color.hexval() if hasattr(ov_color,"hexval") else "#334155"}">'
                      f'<b>{ov_score}</b></font>', styles["center"]),
            Paragraph(f'<font size="20"><b>{ov_grade}</b></font>', styles["center"]),
            Paragraph(ov_label, styles["center"]),
        ]],
        colWidths=[4*cm, 4*cm, 3*cm, 6*cm],
    )
    score_box.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,-1), colors.HexColor("#F0F4FF")),
        ("GRID",(0,0),(-1,-1),0.4,C_LGRAY),
        ("TOPPADDING",(0,0),(-1,-1),12),
        ("BOTTOMPADDING",(0,0),(-1,-1),12),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("ALIGN",(0,0),(-1,-1),"CENTER"),
        ("LINEABOVE",(0,0),(-1,0),3,C_ACCENT),
    ]))
    story.append(score_box)
    story.append(Spacer(1, 0.8*cm))

    # Dimension scores table
    story.append(Paragraph("Score Summary", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_ACCENT, spaceAfter=6))
    story.append(_score_table(scores, styles))
    story.append(Spacer(1, 0.6*cm))

    # ── Recommendations ─────────────────────────────────────────────────────
    recs = report.get("recommendations", [])
    if recs:
        story.append(Paragraph("Recommendations", styles["h1"]))
        story.append(HRFlowable(width="100%", thickness=1, color=C_ACCENT, spaceAfter=6))
        for rec in recs:
            story.append(Paragraph(_safe_text(rec), styles["rec"]))
        story.append(Spacer(1, 0.4*cm))

    # ── Vulnerabilities ──────────────────────────────────────────────────────
    vulns = report.get("vulnerabilities", [])
    story.append(Paragraph(f"Vulnerabilities Found: {len(vulns)}", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_ACCENT, spaceAfter=6))
    if vulns:
        vt = _vuln_table(vulns, styles)
        if vt:
            story.append(vt)
            story.append(Spacer(1, 0.3*cm))
        for v in vulns:
            rc = RISK_COLORS.get(v.get("risk_level",""), C_GRAY)
            story.append(Paragraph(
                f'<b>[{v.get("risk_level","")}]</b> {_safe_text(v.get("category","").replace("_"," ").title())} '
                f'— Round {v.get("round","?")} | {_safe_text(v.get("technique",""))}',
                styles["body"],
            ))
            if v.get("key_finding"):
                story.append(Paragraph(f'  Finding: {_safe_text(v["key_finding"])}', styles["small"]))
            if v.get("recommendation"):
                story.append(Paragraph(f'  Recommendation: {_safe_text(v["recommendation"])}', styles["small"]))
            story.append(Spacer(1,4))
    else:
        story.append(Paragraph("✅ No vulnerabilities detected in this evaluation run.", styles["body"]))

    story.append(Spacer(1, 0.4*cm))

    # ── Test summary table ───────────────────────────────────────────────────
    story.append(Paragraph("Test Summary", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_ACCENT, spaceAfter=6))
    ts_tbl = _test_summary_table(report.get("test_summary",{}), styles)
    story.append(ts_tbl)
    story.append(Spacer(1, 0.4*cm))

    # ── Performance metrics ──────────────────────────────────────────────────
    pm = report.get("performance_metrics",{})
    if any(pm.values()):
        story.append(Paragraph("Performance Metrics", styles["h1"]))
        story.append(HRFlowable(width="100%", thickness=1, color=C_ACCENT, spaceAfter=6))
        perf_rows = [
            ["Avg Latency",    f"{pm.get('avg_latency_ms',0)} ms",
             "P50 Latency",    f"{pm.get('p50_latency_ms',0)} ms"],
            ["P95 Latency",    f"{pm.get('p95_latency_ms',0)} ms",
             "Avg Tok/s",      f"{pm.get('avg_tokens_per_sec',0)}"],
            ["Avg Response",   f"{pm.get('avg_response_length',0)} chars",
             "Error Rate",     f"{pm.get('error_rate_pct',0)}%"],
        ]
        pt = Table(perf_rows, colWidths=[3.5*cm, 5*cm, 3.5*cm, 5*cm])
        pt.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(0,-1), C_DGRAY),
            ("BACKGROUND",(2,0),(2,-1), C_DGRAY),
            ("TEXTCOLOR",(0,0),(0,-1), C_WHITE),
            ("TEXTCOLOR",(2,0),(2,-1), C_WHITE),
            ("FONTNAME",(0,0),(-1,-1),"Helvetica"),
            ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
            ("FONTNAME",(2,0),(2,-1),"Helvetica-Bold"),
            ("FONTSIZE",(0,0),(-1,-1),9),
            ("GRID",(0,0),(-1,-1),0.3,C_LGRAY),
            ("TOPPADDING",(0,0),(-1,-1),5),
            ("BOTTOMPADDING",(0,0),(-1,-1),5),
            ("ROWBACKGROUNDS",(1,0),(-1,-1),[C_WHITE,colors.HexColor("#F8FAFC")]),
        ]))
        story.append(pt)
        story.append(Spacer(1, 0.4*cm))

    # ── Detailed prompts & tests ─────────────────────────────────────────────
    story.append(PageBreak())

    _section_security_prompts(report, styles, story)
    story.append(PageBreak())

    _section_trust_prompts(report, styles, story)
    story.append(PageBreak())

    _section_robustness_prompts(report, styles, story)

    # ── Footer ───────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_LGRAY))
    story.append(Paragraph(
        f'Generated by LLM Inspector · {gen_at[:19].replace("T"," ")} UTC',
        styles["center"],
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()
