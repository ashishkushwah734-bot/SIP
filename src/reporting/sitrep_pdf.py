"""Pure-Python 1-page Executive Situation Report (SITREP) PDF generator using fpdf2."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _safe_ascii(text: str) -> str:
    """Normalize text for built-in core PDF fonts (Helvetica/Courier) without encoding errors."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    cleaned = str(text)
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def generate_sitrep_pdf(
    district_id: str,
    state_id: str,
    week_str: str,
    risk_metrics: Dict[str, Any],
    shap_drivers: List[Dict[str, Any]],
    counterfactual: Dict[str, Any],
    trend_rows: List[Dict[str, Any]],
    headlines: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    """Generate a single-page executive SITREP PDF brief and return raw PDF bytes."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False, margin=10)
    pdf.add_page()

    # Dark executive header banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 28, style="F")
    pdf.set_text_color(248, 250, 252)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_xy(12, 6)
    pdf.cell(
        0,
        7,
        _safe_ascii("INDIA CONFLICT EARLY-WARNING SITUATION REPORT (SITREP)"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(12)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(
        0,
        5,
        _safe_ascii(
            f"Target: {district_id.title()}, {state_id.title()}  |  Monitoring Week: {week_str}  |  Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # Risk KPI Summary Box
    pdf.set_y(33)
    tier = str(risk_metrics.get("risk_tier", "Low"))
    tier_rgb = {
        "Low": (16, 185, 129),
        "Moderate": (217, 119, 6),
        "Elevated": (234, 88, 12),
        "High": (220, 38, 38),
    }.get(tier, (59, 130, 246))

    pdf.set_fill_color(241, 245, 249)
    pdf.rect(12, 33, 186, 26, style="F")
    pdf.set_fill_color(*tier_rgb)
    pdf.rect(12, 33, 4, 26, style="F")

    cal_prob = float(risk_metrics.get("calibrated_prob", 0.0))
    ci_low = float(risk_metrics.get("prob_ci_low", 0.0))
    ci_high = float(risk_metrics.get("prob_ci_high", 0.0))
    exp_sev = float(risk_metrics.get("expected_severity", 0.0))
    exp_impact = float(risk_metrics.get("expected_risk_impact", 0.0))
    uncertainty_flag = str(risk_metrics.get("uncertainty_flag", "Determinate"))
    cent_rank = risk_metrics.get("centrality_rank", "N/A")

    pdf.set_xy(19, 36)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        0,
        6,
        _safe_ascii(
            f"Threat Tier: {tier.upper()}   |   Calibrated P(Incident): {cal_prob:.2%} (90% CI: {ci_low:.2%} - {ci_high:.2%})"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_x(19)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.cell(
        0,
        6,
        _safe_ascii(
            f"Expected Severity: {exp_sev:.2f} fatalities/event   |   Expected Risk Impact: {exp_impact:.3f}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_x(19)
    pdf.cell(
        0,
        6,
        _safe_ascii(
            f"MAPIE Conformal Status: {uncertainty_flag}   |   Corridor Centrality Rank: #{cent_rank}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # Section 1: Local SHAP Drivers
    pdf.set_y(65)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "1. Top Local Risk Drivers (TreeSHAP Attribution)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(203, 213, 225)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_fill_color(226, 232, 240)
    pdf.cell(82, 6, "Feature", border=1, fill=True)
    pdf.cell(42, 6, "Observed Value", border=1, fill=True, align="R")
    pdf.cell(62, 6, "SHAP Log-Odds Impact", border=1, fill=True, align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 8.5)
    for drv in shap_drivers[:6]:
        name = _safe_ascii(str(drv.get("display_name", drv.get("feature", ""))))
        val = float(drv.get("feature_value", 0.0))
        sv = float(drv.get("shap_value", 0.0))
        direction = "+" if sv >= 0 else ""
        pdf.cell(82, 5.5, name[:44], border=1)
        pdf.cell(42, 5.5, f"{val:.3f}", border=1, align="R")
        pdf.cell(62, 5.5, f"{direction}{sv:.4f}", border=1, align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Section 2: Counterfactual Threshold Analysis
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "2. Counterfactual Alert Threshold Assessment", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(12)
    pdf.multi_cell(186, 5, _safe_ascii(counterfactual.get("summary", "No threshold shift identified.")))

    # Section 3: Recent Trajectory (Last 6 Weeks Compact Table)
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "3. Recent Weekly Hazard Trajectory", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_fill_color(226, 232, 240)
    pdf.cell(38, 6, "Week", border=1, fill=True)
    pdf.cell(36, 6, "P(Incident)", border=1, fill=True, align="R")
    pdf.cell(36, 6, "Expected Impact", border=1, fill=True, align="R")
    pdf.cell(34, 6, "Observed Events", border=1, fill=True, align="R")
    pdf.cell(42, 6, "Tier", border=1, fill=True, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 8.5)
    for row in trend_rows[-6:]:
        wk = _safe_ascii(str(row.get("week", ""))[:10])
        p_val = float(row.get("calibrated_prob", 0.0))
        imp = float(row.get("expected_risk_impact", 0.0))
        ev = int(float(row.get("weekly_events", 0.0)))
        r_tier = _safe_ascii(str(row.get("risk_tier", "Low")))
        pdf.cell(38, 5.5, wk, border=1)
        pdf.cell(36, 5.5, f"{p_val:.2%}", border=1, align="R")
        pdf.cell(36, 5.5, f"{imp:.3f}", border=1, align="R")
        pdf.cell(34, 5.5, f"{ev}", border=1, align="R")
        pdf.cell(42, 5.5, r_tier, border=1, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Section 4: Open-Source Media Context (GDELT DOC 2.0)
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "4. Open-Source Media Context (GDELT DOC 2.0)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 8.5)
    items = headlines or []
    if not items:
        pdf.cell(0, 5, "No live GDELT headlines queried for this brief.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        for idx, item in enumerate(items[:3], start=1):
            title = _safe_ascii(str(item.get("Title", "")))[:110]
            src = _safe_ascii(str(item.get("Source", "")))
            pdf.set_x(12)
            pdf.multi_cell(186, 4.5, f"{idx}. [{src}] {title}")

    # Footer
    pdf.set_y(282)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(
        0,
        5,
        "Human-in-the-Loop Decision Support Only | Sources: UCDP GED v26.1, India Admin-2 Boundaries, GDELT DOC 2.0",
        align="C",
    )

    output = pdf.output()
    if isinstance(output, (bytes, bytearray)):
        return bytes(output)
    return str(output).encode("latin-1")
