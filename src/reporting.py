from __future__ import annotations

from io import BytesIO
from typing import Iterable

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from .ab_testing import TestResult


def _df_to_table(df: pd.DataFrame) -> Table:
    formatted = df.copy()
    for col in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[col]):
            formatted[col] = formatted[col].map(lambda x: f"{x:.4f}")
    data = [list(formatted.columns)] + formatted.astype(str).values.tolist()
    table = Table(data, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
    ]))
    return table


def build_pdf_report(summary: pd.DataFrame, results: Iterable[TestResult], dataset_name: str = "uploaded_dataset.csv") -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.5 * cm, leftMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("A/B Test Analysis Report", styles["Title"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(f"Dataset: {dataset_name}", styles["Normal"]))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Variant Summary", styles["Heading2"]))
    story.append(_df_to_table(summary))
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Statistical Conclusions", styles["Heading2"]))
    for result in results:
        ci = ""
        if result.ci_low is not None and result.ci_high is not None:
            ci = f"; 95% CI: [{result.ci_low:.4f}, {result.ci_high:.4f}]"
        text = (
            f"<b>{result.test_name}</b>: statistic={result.statistic:.4f}, "
            f"p-value={result.p_value:.6f}, effect size={result.effect_size:.4f}{ci}. "
            f"{result.conclusion}"
        )
        story.append(Paragraph(text, styles["BodyText"]))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Interpretation note: statistical significance does not automatically imply business significance. Validate sample quality, instrumentation, segmentation, and guardrail metrics before rollout.", styles["Italic"]))
    doc.build(story)
    return buffer.getvalue()
