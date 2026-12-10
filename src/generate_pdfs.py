"""
generate_pdfs.py — Generate Week 1 PDF deliverables
  1. week1_problem_statement.pdf
  2. data_quality_report.pdf

Run: python src/generate_pdfs.py  (from bfsi-week1 folder)
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, PageBreak
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

REPORTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")

# ── Colour palette ─────────────────────────────────────────────────────────
BLUE      = colors.HexColor("#3b82d4")
DARK      = colors.HexColor("#1f2328")
MUTED     = colors.HexColor("#57606a")
LIGHT     = colors.HexColor("#f7f8fa")
BORDER    = colors.HexColor("#e5e7eb")
RED       = colors.HexColor("#cb2431")
GREEN     = colors.HexColor("#22863a")
YELLOW    = colors.HexColor("#856404")
LIGHT_YEL = colors.HexColor("#fff3cd")

W, H = A4


# ── Shared style helpers ────────────────────────────────────────────────────
def base_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("DocTitle",
        fontName="Helvetica-Bold", fontSize=18, textColor=DARK,
        spaceAfter=4, leading=24))
    styles.add(ParagraphStyle("SectionHead",
        fontName="Helvetica-Bold", fontSize=13, textColor=BLUE,
        spaceBefore=18, spaceAfter=6, leading=18))
    styles.add(ParagraphStyle("SubHead",
        fontName="Helvetica-Bold", fontSize=11, textColor=DARK,
        spaceBefore=10, spaceAfter=4, leading=15))
    styles.add(ParagraphStyle("Body",
        fontName="Helvetica", fontSize=10, textColor=DARK,
        spaceAfter=6, leading=15, alignment=TA_JUSTIFY))
    styles.add(ParagraphStyle("BodyLeft",
        fontName="Helvetica", fontSize=10, textColor=DARK,
        spaceAfter=4, leading=14, alignment=TA_LEFT))
    styles.add(ParagraphStyle("Meta",
        fontName="Helvetica", fontSize=9, textColor=MUTED,
        spaceAfter=10, leading=13))
    styles.add(ParagraphStyle("Note",
        fontName="Helvetica-Oblique", fontSize=9, textColor=MUTED,
        spaceAfter=6, leading=13))
    styles.add(ParagraphStyle("Footer",
        fontName="Helvetica", fontSize=8, textColor=MUTED,
        alignment=TA_CENTER))
    return styles


def hr():
    return HRFlowable(width="100%", thickness=0.5, color=BORDER, spaceAfter=4)


def section_rule():
    return HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=6)


def base_tbl_style():
    return TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), LIGHT),
        ("TEXTCOLOR",     (0, 0), (-1, 0), DARK),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0), 9),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("TOPPADDING",    (0, 0), (-1, 0), 6),
        ("GRID",          (0, 0), (-1, -1), 0.4, BORDER),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 1), (-1, -1), 9),
        ("TOPPADDING",    (0, 1), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, LIGHT]),
    ])


# ═══════════════════════════════════════════════════════════════════════════
# PDF 1 — Week 1 Problem Statement
# ═══════════════════════════════════════════════════════════════════════════
def build_problem_statement():
    out = os.path.join(REPORTS, "week1_problem_statement.pdf")
    doc = SimpleDocTemplate(out, pagesize=A4,
                            leftMargin=2.2*cm, rightMargin=2.2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    s = base_styles()
    story = []

    story.append(Paragraph("Week 1 Problem Statement", s["DocTitle"]))
    story.append(section_rule())
    story.append(Paragraph(
        "Week 1 of 6  |  Problem Framing, Data Audit, SQL &amp; EDA", s["Meta"]))
    story.append(Spacer(1, 6))

    # 1. Business Questions
    story.append(Paragraph("1. The Two Business Questions", s["SectionHead"]))
    story.append(hr())

    story.append(Paragraph("Track 1 — Credit Risk Scoring", s["SubHead"]))
    story.append(Paragraph(
        "Can historical borrower behaviour help estimate whether a person will experience "
        "serious financial delinquency within the next two years?", s["Body"]))
    t = Table([
        ["Attribute",      "Detail"],
        ["Dataset",        "Give Me Some Credit (cs-training.csv) — 150,000 rows, 12 columns"],
        ["Target",         "SeriousDlqin2yrs"],
        ["Positive class", "1 — borrower became seriously delinquent within two years"],
        ["Negative class", "0 — no serious delinquency within two years"],
        ["Use case",       "Flag loan applications likely to default for closer review"],
    ], colWidths=[4.2*cm, 12.5*cm])
    t.setStyle(base_tbl_style())
    story.append(t)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Track 2 — Transaction Fraud Detection", s["SubHead"]))
    story.append(Paragraph(
        "Can transaction-level attributes identify transactions that are fraudulent in a "
        "mobile-money simulation?", s["Body"]))
    t = Table([
        ["Attribute",      "Detail"],
        ["Dataset",        "PaySim mobile-money transactions — 6,362,620 rows, 11 columns"],
        ["Target",         "isFraud"],
        ["Positive class", "1 — transaction is simulated fraud"],
        ["Negative class", "0 — genuine transaction"],
        ["Use case",       "Intercept fraudulent TRANSFER and CASH_OUT transactions in real time"],
    ], colWidths=[4.2*cm, 12.5*cm])
    t.setStyle(base_tbl_style())
    story.append(t)

    # 2. Why These Questions Matter
    story.append(Paragraph("2. Why These Questions Matter", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Aspect",          "Credit Risk",                            "Fraud Detection"],
        ["Event rarity",    "~6.68% positive rate",                   "~0.13% positive rate — far rarer"],
        ["Decision window", "Assessed at loan application time",       "Real-time, per transaction"],
        ["Cost of FN",      "Lending to someone who defaults",         "Fraudulent funds are lost"],
        ["Cost of FP",      "Rejecting a creditworthy applicant",      "Blocking a genuine customer"],
        ["Key challenge",   "Moderate imbalance; temporal labelling",  "Extreme imbalance; speed critical"],
    ], colWidths=[3.8*cm, 7.4*cm, 5.5*cm])
    t.setStyle(base_tbl_style())
    story.append(t)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Accuracy is not used as a primary metric for either track. A model predicting every "
        "borrower as non-delinquent would reach ~93.3% accuracy on the credit data. A model "
        "predicting every transaction as genuine would exceed 99.8% accuracy on the fraud "
        "data. Neither would be useful in practice.", s["Body"]))

    # 3. Metrics Shortlist
    story.append(Paragraph("3. Metrics Shortlist", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Metric",       "Plain-language meaning",                              "Credit",   "Fraud"],
        ["ROC-AUC",      "How well scores rank positives above negatives",       "Yes",      "Yes"],
        ["PR-AUC",       "Area under precision-recall curve",                    "Yes",      "Primary"],
        ["Recall",       "Of all actual positives, how many were found?",        "High wt.", "High wt."],
        ["Precision",    "Of all flagged, how many were truly positive?",        "Watch",    "Watch"],
        ["F1-score",     "Harmonic balance of precision and recall",             "Ref.",     "Ref."],
        ["Specificity",  "Share of negatives correctly left unflagged",          "Yes",      "Yes"],
    ], colWidths=[2.5*cm, 8.0*cm, 2.2*cm, 2.2*cm])
    t.setStyle(base_tbl_style())
    story.append(t)

    # 4. Initial Cost Assumptions
    story.append(Paragraph("4. Initial Cost Assumptions", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Track",           "FN Cost Assumption",                        "FP Cost Assumption"],
        ["Credit Risk",     "Higher — lending to defaulter is costly",   "Lower — missed opportunity but recoverable"],
        ["Fraud Detection", "Higher — funds lost cannot be recovered",   "Lower — customer friction but reversible"],
    ], colWidths=[3*cm, 7.8*cm, 5.9*cm])
    t.setStyle(base_tbl_style())
    story.append(t)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Exact cost ratios and final model thresholds will NOT be decided in Week 1. "
        "They will be refined using business input and validation results in Week 2.", s["Note"]))

    # 5. Target Definitions
    story.append(Paragraph("5. Target Definitions", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Track",           "Target Field",          "Positive Class",                     "Key Caution"],
        ["Credit Risk",     "SeriousDlqin2yrs",      "1 = serious delinquency in 2 yrs",   "Historical label; not a guarantee"],
        ["Fraud Detection", "isFraud",                "1 = simulated fraud",                "Fraud is rare; accuracy misleads"],
    ], colWidths=[3*cm, 4*cm, 5.5*cm, 4.2*cm])
    t.setStyle(base_tbl_style())
    story.append(t)

    # 6. Data Constraint
    story.append(Paragraph("6. Important Data Constraint", s["SectionHead"]))
    story.append(hr())
    story.append(Paragraph(
        "The two datasets do not share a verified customer or account identifier. "
        "They must be analysed independently. No row-level join between credit records "
        "and PaySim transactions will be made at any stage of this project.", s["Body"]))

    story.append(Spacer(1, 20))

    doc.build(story)
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════════════════════
# PDF 2 — Data Quality Report
# ═══════════════════════════════════════════════════════════════════════════
def build_data_quality_report():
    out = os.path.join(REPORTS, "data_quality_report.pdf")
    doc = SimpleDocTemplate(out, pagesize=A4,
                            leftMargin=2.2*cm, rightMargin=2.2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    s = base_styles()
    story = []

    story.append(Paragraph("Data Quality Report — Week 1", s["DocTitle"]))
    story.append(section_rule())
    story.append(Paragraph(
        "Dataset: PaySim Mobile-Money Transactions (Banking &amp; Finance dataset.csv)", s["Meta"]))
    story.append(Spacer(1, 4))

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Property",       "Value"],
        ["File",           "Banking & Finance dataset.csv"],
        ["Rows",           "6,362,620"],
        ["Columns",        "11"],
        ["Target",         "isFraud  (1 = fraud, 0 = genuine)"],
        ["Source",         "PaySim synthetic mobile-money simulation"],
        ["Missing values", "0 across all columns"],
        ["Duplicate rows", "0"],
        ["Fraud rate",     "0.1291%  (8,213 of 6,362,620 transactions)"],
    ], colWidths=[5*cm, 11.7*cm])
    t.setStyle(base_tbl_style())
    story.append(t)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "The PaySim dataset is a synthetic simulation of mobile-money transactions. It is "
        "complete (no missing values), free of duplicate rows, and covers 5 transaction types "
        "over 743 simulation steps. Fraud is rare — only 8,213 transactions (0.129%) are "
        "labelled fraudulent. All fraud is concentrated in TRANSFER and CASH_OUT types. "
        "Key concerns are the extreme class imbalance and the need to exclude isFlaggedFraud "
        "from baseline model features.", s["Body"]))

    # 2. Schema
    story.append(Paragraph("2. Schema — Field Names, Types and Roles", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["#",  "Field",           "Type",    "Role",       "Description / Week 1 Check"],
        ["1",  "step",            "int64",   "Feature",    "Simulation time-index (1-743). Not a real clock hour."],
        ["2",  "type",            "object",  "Feature",    "CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER."],
        ["3",  "amount",          "float64", "Feature",    "Transaction amount. Fraud avg ~8x higher than genuine."],
        ["4",  "nameOrig",        "object",  "Identifier", "Originating account ID. Not a numeric predictor."],
        ["5",  "oldbalanceOrg",   "float64", "Feature",    "Originator balance before transaction."],
        ["6",  "newbalanceOrig",  "float64", "Feature",    "Originator balance after. Zero common in fraud."],
        ["7",  "nameDest",        "object",  "Identifier", "Destination account ID. Not a numeric predictor."],
        ["8",  "oldbalanceDest",  "float64", "Feature",    "Destination balance before. Zero for merchant accounts."],
        ["9",  "newbalanceDest",  "float64", "Feature",    "Destination balance after."],
        ["10", "isFraud",         "int64",   "TARGET",     "1=fraud; 0=genuine. NEVER use as input feature."],
        ["11", "isFlaggedFraud",  "int64",   "Leakage",    "Existing rule flag. Only 16 records. Exclude from baseline."],
    ], colWidths=[0.6*cm, 3.2*cm, 1.8*cm, 2.1*cm, 9*cm])
    ts = base_tbl_style()
    ts.add("TEXTCOLOR", (3, 10), (3, 10), RED)
    ts.add("FONTNAME",  (0, 10), (-1, 10), "Helvetica-Bold")
    ts.add("BACKGROUND",(0, 11), (-1, 11), LIGHT_YEL)
    t.setStyle(ts)
    story.append(t)

    # 3. Completeness
    story.append(Paragraph("3. Completeness — Missing Values", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Column",         "Missing Count", "Missing %", "Status"],
        ["All 11 columns", "0",             "0.00%",     "COMPLETE — no imputation needed"],
    ], colWidths=[5*cm, 3*cm, 3*cm, 5.7*cm])
    ts = base_tbl_style()
    ts.add("TEXTCOLOR", (3, 1), (3, 1), GREEN)
    ts.add("FONTNAME",  (3, 1), (3, 1), "Helvetica-Bold")
    t.setStyle(ts)
    story.append(t)
    story.append(Paragraph(
        "No missing values exist across any column. The dataset is complete by construction "
        "(synthetic simulation). No imputation strategy is required for this dataset.", s["Body"]))

    # 4. Uniqueness
    story.append(Paragraph("4. Uniqueness — Duplicate Rows and Identifiers", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Check",                    "Count / Observation",           "Decision"],
        ["Exact duplicate rows",     "0",                             "PASS — no rows removed"],
        ["nameOrig distinct values", "High cardinality (identifier)", "Do not use as numeric feature"],
        ["nameDest distinct values", "High cardinality (identifier)", "Do not use as numeric feature"],
    ], colWidths=[5.2*cm, 5.5*cm, 5.5*cm])
    t.setStyle(base_tbl_style())
    story.append(t)

    # 5. Validity
    story.append(Paragraph("5. Validity — Ranges, Outliers and Suspicious Values", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Field",          "Min",   "Max",          "Concern",                           "Status"],
        ["step",           "1",     "743",           "Not clock time",                    "OK"],
        ["amount",         "0.01",  "92,445,517",    "Right-skewed; fraud avg 8x higher", "SKEWED"],
        ["oldbalanceOrg",  "0",     "59,585,040",    "Zero valid (new/drained account)",  "NOTE"],
        ["newbalanceOrig", "0",     "49,585,040",    "Zero common in fraud (drain)",      "NOTE"],
        ["oldbalanceDest", "0",     "356,015,889",   "Zero for merchant accounts",        "NOTE"],
        ["newbalanceDest", "0",     "356,179,279",   "Same as above",                     "NOTE"],
        ["isFraud",        "0",     "1",             "Binary; no invalid values",          "OK"],
        ["isFlaggedFraud", "0",     "1",             "Only 16 records flagged",           "EXCLUDE"],
    ], colWidths=[3.5*cm, 1.5*cm, 3.1*cm, 5.2*cm, 2*cm])
    ts = base_tbl_style()
    ts.add("TEXTCOLOR", (4, 9), (4, 9), RED)
    ts.add("FONTNAME",  (4, 9), (4, 9), "Helvetica-Bold")
    t.setStyle(ts)
    story.append(t)

    story.append(PageBreak())

    # 6. Class Balance
    story.append(Paragraph("6. Class Balance — Target Distribution", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["isFraud", "Label",               "Count",     "Percentage"],
        ["0",       "Genuine transaction", "6,354,407", "99.8709%"],
        ["1",       "Fraud transaction",   "8,213",      "0.1291%"],
        ["Total",   "—",                   "6,362,620", "100.00%"],
    ], colWidths=[2.2*cm, 5.5*cm, 4*cm, 5*cm])
    ts = base_tbl_style()
    ts.add("TEXTCOLOR", (3, 2), (3, 2), RED)
    ts.add("FONTNAME",  (3, 2), (3, 2), "Helvetica-Bold")
    ts.add("FONTNAME",  (0, 4), (-1, 4), "Helvetica-Bold")
    t.setStyle(ts)
    story.append(t)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "The dataset is severely imbalanced. A naive classifier predicting all transactions as "
        "genuine would achieve 99.87% accuracy while detecting zero fraud. Accuracy is NOT an "
        "appropriate primary metric. Recommended metrics: PR-AUC, Recall, Precision, F1.", s["Body"]))

    chart_path = os.path.join(REPORTS, "fig_class_balance.png")
    if os.path.exists(chart_path):
        story.append(Image(chart_path, width=10*cm, height=6.5*cm))
        story.append(Paragraph("Figure 1: Target class distribution (isFraud).", s["Note"]))

    story.append(Paragraph("Fraud Rate by Transaction Type", s["SubHead"]))
    t = Table([
        ["Type",     "Total",     "Fraud Count", "Fraud Rate %"],
        ["TRANSFER", "532,909",   "4,097",        "0.7688%"],
        ["CASH_OUT", "2,237,500", "4,116",        "0.1840%"],
        ["CASH_IN",  "1,399,284", "0",            "0.000%"],
        ["DEBIT",    "41,432",    "0",            "0.000%"],
        ["PAYMENT",  "2,151,495", "0",            "0.000%"],
    ], colWidths=[3.5*cm, 4*cm, 4*cm, 5.2*cm])
    ts = base_tbl_style()
    ts.add("TEXTCOLOR", (3, 1), (3, 2), RED)
    ts.add("FONTNAME",  (0, 1), (-1, 2), "Helvetica-Bold")
    t.setStyle(ts)
    story.append(t)

    chart2 = os.path.join(REPORTS, "fig_fraud_rate_by_type.png")
    if os.path.exists(chart2):
        story.append(Image(chart2, width=11*cm, height=6.5*cm))
        story.append(Paragraph("Figure 2: Fraud rate (%) by transaction type.", s["Note"]))

    story.append(Paragraph("Amount by Fraud Label", s["SubHead"]))
    t = Table([
        ["Label",       "Count",     "Mean Amount", "Median Amount", "Max Amount"],
        ["Genuine (0)", "6,354,407", "178,197",     "74,685",        "92,445,517"],
        ["Fraud (1)",   "8,213",      "1,467,967",   "441,423",       "10,000,000"],
    ], colWidths=[3*cm, 3*cm, 3.3*cm, 3.3*cm, 4.1*cm])
    ts = base_tbl_style()
    ts.add("TEXTCOLOR", (2, 2), (4, 2), RED)
    ts.add("FONTNAME",  (0, 2), (-1, 2), "Helvetica-Bold")
    t.setStyle(ts)
    story.append(t)

    chart3 = os.path.join(REPORTS, "fig_amount_boxplot.png")
    if os.path.exists(chart3):
        story.append(Image(chart3, width=10*cm, height=6.5*cm))
        story.append(Paragraph("Figure 3: Amount distribution by fraud label (log scale).", s["Note"]))

    chart4 = os.path.join(REPORTS, "fig_step_analysis.png")
    if os.path.exists(chart4):
        story.append(Image(chart4, width=14*cm, height=8.5*cm))
        story.append(Paragraph("Figure 4: Transaction volume and fraud rate by simulation step bucket.", s["Note"]))

    story.append(PageBreak())

    # 7. Leakage Register
    story.append(Paragraph("7. Leakage Register", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Field",          "Risk",     "Reason",                                    "Action"],
        ["isFraud",        "DEFINITE", "Outcome label — reveals the answer",        "Target only. Never input."],
        ["isFlaggedFraud", "HIGH",     "Encodes existing rule; near-direct signal", "Exclude from baseline."],
        ["nameOrig",       "MEDIUM",   "High-cardinality ID; encourages memorisation","Not a numeric predictor."],
        ["nameDest",       "MEDIUM",   "Same as nameOrig",                          "Not a numeric predictor."],
        ["Balance fields", "MEDIUM",   "May expose simulation drain patterns",       "Compare with/without."],
        ["step",           "LOW",      "Available at transaction time",             "Usable; note sim index."],
        ["type",           "LOW",      "Known at transaction initiation",           "Use; one-hot encode."],
        ["amount",         "LOW",      "Known at transaction initiation",           "Use; log-transform."],
    ], colWidths=[3.2*cm, 2.3*cm, 6.2*cm, 5*cm])
    ts = base_tbl_style()
    ts.add("TEXTCOLOR", (1, 1), (1, 2), RED)
    ts.add("FONTNAME",  (1, 1), (1, 2), "Helvetica-Bold")
    ts.add("TEXTCOLOR", (1, 3), (1, 5), YELLOW)
    ts.add("TEXTCOLOR", (1, 6), (1, 8), GREEN)
    t.setStyle(ts)
    story.append(t)

    # 8. Limitations
    story.append(Paragraph("8. Dataset Limitations", s["SectionHead"]))
    story.append(hr())
    for title, detail in [
        ("Synthetic data",
         "PaySim is a simulation, not a sample of real bank transactions. All findings "
         "describe simulation behaviour. Patterns may not generalise to real-world fraud."),
        ("step is not a timestamp",
         "Cannot calculate time-of-day, day-of-week or seasonal patterns. "
         "Do not describe step as 'hour of day'."),
        ("No geographic data",
         "Cannot analyse fraud by country or region."),
        ("Simulated fraud labels",
         "Labels reflect simulation logic, not verified real fraud investigations."),
        ("Account identifiers",
         "nameOrig and nameDest cannot be used as numeric predictors. Using them as "
         "features would cause the model to memorise account IDs rather than learn patterns."),
        ("No credit fields",
         "This is a transaction dataset only. Fields like loan grade, purpose, term, "
         "or issue year are not present and cannot be analysed from this dataset."),
    ]:
        story.append(Paragraph(f"<b>{title}:</b> {detail}", s["BodyLeft"]))

    # 9. SQL Validation
    story.append(Paragraph("9. SQL Validation Results", s["SectionHead"]))
    story.append(hr())
    t = Table([
        ["Query",                    "Result"],
        ["Total transactions",       "6,362,620"],
        ["Fraud count",              "8,213"],
        ["Overall fraud rate",       "0.1291%"],
        ["Fraud rate — TRANSFER",    "0.769%  (4,097 of 532,909)"],
        ["Fraud rate — CASH_OUT",    "0.184%  (4,116 of 2,237,500)"],
        ["Fraud rate — PAYMENT",     "0.000%  (0 of 2,151,495)"],
        ["Fraud rate — CASH_IN",     "0.000%  (0 of 1,399,284)"],
        ["Fraud rate — DEBIT",       "0.000%  (0 of 41,432)"],
        ["isFlaggedFraud = 1",       "16 records (all are actual fraud)"],
        ["Avg amount — genuine",     "178,197"],
        ["Avg amount — fraud",       "1,467,967  (~8x higher)"],
        ["Step range",               "1 to 743  (743 distinct steps)"],
    ], colWidths=[6*cm, 10.7*cm])
    t.setStyle(base_tbl_style())
    story.append(t)

    # 10. Checklist
    story.append(Paragraph("10. Week 1 Submission Checklist", s["SectionHead"]))
    story.append(hr())
    checks = [
        "Target defined and positive class identified",
        "Missing values counted and percentages reported",
        "Duplicate rows checked",
        "Class balance reported with counts and percentages",
        "Ranges, outliers and suspicious values documented",
        "Leakage register completed",
        "SQL queries written and results recorded",
        "EDA charts created (class balance, type, amount, step)",
        "Dataset limitations stated",
        "isFraud and isFlaggedFraud excluded from model inputs",
    ]
    t = Table(
        [["Checklist Item", "Status"]] + [[c, "DONE"] for c in checks],
        colWidths=[13.5*cm, 3.2*cm])
    ts = base_tbl_style()
    ts.add("TEXTCOLOR", (1, 1), (1, -1), GREEN)
    ts.add("FONTNAME",  (1, 1), (1, -1), "Helvetica-Bold")
    ts.add("ALIGN",     (1, 0), (1, -1), "CENTER")
    t.setStyle(ts)
    story.append(t)

    story.append(Spacer(1, 20))

    doc.build(story)
    print(f"  Saved: {out}")


# ── Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating PDFs ...")
    build_problem_statement()
    build_data_quality_report()
    print("Done.")
