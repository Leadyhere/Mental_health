from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUTPUT = Path(__file__).resolve().parents[1] / "MindTriage_IEEE_Research_Paper_Template.docx"


def set_font(run, size=10, bold=False, italic=False, color=None):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_width(cell, width_dxa):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths):
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")
    layout = tbl_pr.first_child_found_in("w:tblLayout")
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")
    grid = table._tbl.tblGrid
    for col, width in zip(grid.gridCol_lst, widths):
        col.set(qn("w:w"), str(width))
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            set_cell_width(cell, width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_section_layout(section, columns=1):
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    section.header_distance = Inches(0.3)
    section.footer_distance = Inches(0.3)
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(columns))
    cols.set(qn("w:space"), "360")


def add_body(doc, text="[Write content here. Replace this placeholder with your own words and cite supporting literature in IEEE format.]", size=10):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run(text)
    set_font(run, size=size, color=(100, 100, 100))
    return p


def add_top_heading(doc, roman, title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(f"{roman}. {title.upper()}")
    set_font(run, size=10, bold=True)
    return p


def add_subheading(doc, letter, title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(f"{letter}. {title}")
    set_font(run, size=10, bold=True, italic=True)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    set_font(run, size=8, bold=True, color=(100, 100, 100))
    return p


def add_result_table_placeholder(doc):
    add_caption(doc, "TABLE I\n[MODEL PERFORMANCE COMPARISON]")
    table = doc.add_table(rows=3, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    set_table_geometry(table, [1215, 1215, 1215, 1215])
    headers = ["Model", "Macro F1", "Emergency Recall", "Latency (ms)"]
    for cell, label in zip(table.rows[0].cells, headers):
        cell.text = ""
        set_cell_shading(cell, "E7E6E6")
        r = cell.paragraphs[0].add_run(label)
        set_font(r, size=8, bold=True)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in table.rows[1:]:
        for cell in row.cells:
            cell.text = "[Insert result]"
            for run in cell.paragraphs[0].runs:
                set_font(run, size=8, color=(100, 100, 100))
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER


def make_document():
    doc = Document()
    set_section_layout(doc.sections[0], columns=1)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(10)


    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(10)
    title_run = title.add_run(
        "Privacy-Preserving and Safety-First Conversational Mental-Health Risk Triage: "
        "A Comparative Study of Domain-Specific Transformers, Conversational Context, and Emergency Safeguards"
    )
    set_font(title_run, size=18, bold=False)

    author = doc.add_paragraph()
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    author.paragraph_format.space_after = Pt(1)
    set_font(author.add_run("[Your Name]"), size=11)
    affiliation = doc.add_paragraph()
    affiliation.alignment = WD_ALIGN_PARAGRAPH.CENTER
    affiliation.paragraph_format.space_after = Pt(10)
    set_font(affiliation.add_run("[Department], [College/University], [City, Country] | [email address]"), size=9)


    body_section = doc.add_section(WD_SECTION.CONTINUOUS)
    set_section_layout(body_section, columns=2)

    abstract = doc.add_paragraph()
    abstract.paragraph_format.space_after = Pt(4)
    abstract.paragraph_format.line_spacing = 1.0
    abstract_run = abstract.add_run("Abstract— ")
    set_font(abstract_run, size=9, bold=True)
    abstract_text = abstract.add_run(
        "[Write a 150–250 word summary of the parent problem, proposed system, model comparisons, "
        "safety safeguards, privacy design, evaluation approach, survey, and the main measured findings. "
        "Do not claim clinical effectiveness unless independently validated.]"
    )
    set_font(abstract_text, size=9, color=(100, 100, 100))

    keywords = doc.add_paragraph()
    keywords.paragraph_format.space_after = Pt(5)
    label = keywords.add_run("Index Terms— ")
    set_font(label, size=9, bold=True)
    set_font(keywords.add_run("mental-health NLP, risk triage, MentalBERT, conversational AI, AI safety, privacy-preserving systems"), size=9, italic=True)

    sections = [
        ("I", "Introduction", [
            ("A", "Parent Problem and Motivation"),
            ("B", "Research Gap"),
            ("C", "Research Objectives"),
            ("D", "Contributions of This Work"),
        ]),
        ("II", "Related Work", [
            ("A", "Mental-Health Text Classification"),
            ("B", "Transformer and LLM-Based Conversational Systems"),
            ("C", "Safety, Privacy, and Ethical Deployment"),
        ]),
        ("III", "System Design and Technology Selection", [
            ("A", "MindTriage Architecture"),
            ("B", "Why MentalBERT Was Selected"),
            ("C", "MentalBERT, BERT, DistilBERT, and Llama Comparison"),
            ("D", "Dialogue Model and LoRA Fine-Tuning"),
            ("E", "Backend and Infrastructure Technology Choices"),
        ]),
        ("IV", "Dataset Design, Synthetic Augmentation, and Leakage Control", [
            ("A", "Dataset and Five-Level Risk Labels"),
            ("B", "Data Cleaning and Splitting Strategy"),
            ("C", "Synthetic-Data Augmentation"),
            ("D", "Leakage Prevention and Generalization Limits"),
        ]),
        ("V", "Safety-First Risk Triage Framework", [
            ("A", "Single-Turn and Multi-Turn Contextual Risk Prediction"),
            ("B", "Structured Dialogue-State Extraction"),
            ("C", "Confidence Calibration and Abstain/Escalate Decisions"),
            ("D", "Deterministic Emergency Override"),
            ("E", "Hallucination Prevention and Controlled Responses"),
        ]),
        ("VI", "Experimental Methodology", [
            ("A", "Baselines and Experimental Setup"),
            ("B", "Evaluation Metrics"),
            ("C", "Latency and Resource-Cost Measurement"),
            ("D", "Reproducibility and Model Versioning"),
        ]),
        ("VII", "Adversarial Safety Evaluation", [
            ("A", "Emergency, Passive, Indirect, and Informal Language Tests"),
            ("B", "Negation, History, Quotations, Sarcasm, and Hypotheticals"),
            ("C", "Emergency Recall and False-Positive Escalation Trade-Off"),
        ]),
        ("VIII", "Privacy, Ethics, and Fairness", [
            ("A", "Privacy Boundaries and User Consent"),
            ("B", "Temporary Sessions, Redaction, and Anonymized Analytics"),
            ("C", "Bias, Fairness, and English-Only Scope"),
            ("D", "Limitations and Requirements for Public Deployment"),
        ]),
        ("IX", "User Survey with Approximately 50 Participants", [
            ("A", "Survey Design and Participant Consent"),
            ("B", "Usefulness, Trust, Privacy, and Safety Questions"),
            ("C", "Survey Analysis and Limitations"),
        ]),
        ("X", "Results and Discussion", [
            ("A", "MentalBERT Versus DistilBERT"),
            ("B", "Single-Turn Versus Multi-Turn Results"),
            ("C", "Synthetic Augmentation Results"),
            ("D", "Emergency-Guard Catch Rate and Error Analysis"),
            ("E", "Calibration, Latency, and Survey Findings"),
        ]),
        ("XI", "Conclusion and Future Work", [
            ("A", "Conclusion"),
            ("B", "Future Work"),
        ]),
    ]

    for roman, heading, subsections in sections:
        add_top_heading(doc, roman, heading)
        for letter, subheading in subsections:
            add_subheading(doc, letter, subheading)
            add_body(doc)
        if roman == "VI":
            add_caption(doc, "Fig. 1. [Insert MindTriage system architecture diagram here.]")
        if roman == "X":
            add_result_table_placeholder(doc)
            add_caption(doc, "Fig. 2. [Insert confusion matrix, calibration plot, or safety trade-off chart here.]")

    add_top_heading(doc, "", "References")
    ref = doc.add_paragraph()
    ref.paragraph_format.space_after = Pt(2)
    ref.paragraph_format.left_indent = Inches(0.18)
    ref.paragraph_format.first_line_indent = Inches(-0.18)
    set_font(ref.add_run("[1] [Add references in IEEE numbered citation format. Use only sources you have read and cited in the paper.]"), size=8, color=(100, 100, 100))


    props = doc.core_properties
    props.author = ""
    props.title = "MindTriage IEEE Research Paper Template"
    props.subject = "Editable IEEE-style research paper template"
    props.keywords = ""
    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(make_document())
