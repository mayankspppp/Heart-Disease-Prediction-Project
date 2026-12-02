"""PDF report generation using ReportLab."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from .config import DISCLAIMER, REPORTS_DIR


def generate_report(values: dict, prediction: dict, assessment_id: str | int | None = None,
                    output_path: str | Path | None = None) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    assessment_id = assessment_id or f"HC-{uuid4().hex[:10].upper()}"
    path = Path(output_path) if output_path else REPORTS_DIR / f"heartcare_{assessment_id}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4,
                            rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("HeartCare AI - Assessment Report", styles["Title"]),
        Spacer(1, 0.2 * inch),
        Paragraph(f"<b>Assessment ID:</b> {assessment_id}", styles["Normal"]),
        Paragraph(f"<b>Assessment date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]),
        Spacer(1, 0.2 * inch),
        Paragraph("Model Result", styles["Heading2"]),
        Table([
            ["Model", f"{prediction['model_name']} {prediction['model_version']}"],
            ["Estimated probability", f"{prediction['probability']:.1%}"],
            ["Model output", "Associated with the dataset's positive class" if prediction["prediction"] else "Not associated with the dataset's positive class"],
        ], colWidths=[150, 330], style=[("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F8FA")),
                                         ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B7CDD5"))]),
        Spacer(1, 0.2 * inch),
        Paragraph("Input Parameters", styles["Heading2"]),
        Table([[key, str(value)] for key, value in values.items()], colWidths=[180, 300],
              style=[("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B7CDD5")),
                     ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F3F8FA")])]),
        Spacer(1, 0.2 * inch),
        Paragraph("Explanation", styles["Heading2"]),
        Paragraph(prediction.get("explanation_summary", "No explanation available."), styles["Normal"]),
        Spacer(1, 0.2 * inch),
        Paragraph("Limitations", styles["Heading2"]),
        Paragraph("Small historical dataset; not externally clinically validated; this report is not a medical certificate or diagnosis.", styles["Normal"]),
        Spacer(1, 0.2 * inch),
        Paragraph("Medical Disclaimer", styles["Heading2"]),
        Paragraph(DISCLAIMER, styles["Normal"]),
    ]
    doc.build(story)
    return path
