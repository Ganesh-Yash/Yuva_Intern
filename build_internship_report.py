"""Build the 12-week internship report (Employee_Attrition_Internship) as a .docx.

The document mirrors the structure of the reference PDF report (Amarendrakumar.pdf)
and expands the original 4-week internship plan into 12 weeks (each original week
becomes three weeks).
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).parent
W1 = ROOT / "week1-data-preprocessing" / "outputs"
W2 = ROOT / "week2-supervised-ml-models" / "outputs"
W3 = ROOT / "week3-unsupervised-model-evaluation" / "outputs"
W4 = ROOT / "week4-ai-project-deployment" / "outputs"
ASSETS = ROOT / "report_assets"
OUT_PATH = ROOT / "Employee_Attrition_Internship_12_Week_Report.docx"

# ---------------------------------------------------------------- identity ---
NAME = "Vutukuri Yaswanth Ganesh Kumar"
ROLL = "23BQ1A61E9"
EMAIL = "ganeshvutukuri99@gmail.com"
TITLE = "Employee Attrition Prediction and Risk Analytics System"
PROGRAMME = "Yuva Internship Programme – 2026"
COURSE = "Machine Learning using Python"
START = "01-Aug-2026"
END = "24-Oct-2026"
DURATION = "12 weeks"

NAVY = RGBColor(0x1F, 0x4E, 0x79)
ACCENT = RGBColor(0x2E, 0x75, 0xB6)
DARK = RGBColor(0x2D, 0x2D, 0x2D)
GRAY = RGBColor(0x55, 0x55, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEADER_BG = "1F4E79"
ALT_ROW = "EAF1F8"
CODE_BG = "F4F6F8"


# ---------------------------------------------------------------- helpers ----
def set_run(run, name="Calibri", size=11, bold=False, italic=False, color=DARK):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def shade_cell(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def cell_borders(cell, color="BFBFBF"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tcPr.append(borders)


def bottom_line(paragraph, color="1F4E79", sz="12"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    pBdr.append(bottom)
    pPr.append(pBdr)


def add_page_field(paragraph):
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, " PAGE "), ("separate", None), (None, None)):
        if kind:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), kind)
            run._r.append(fld)
        elif text:
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = text
            run._r.append(instr)
        else:
            pass
    # end char
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "end")
    run._r.append(fld)
    set_run(run, size=10, color=GRAY)


def set_page_numbering(section, fmt=None, start=None):
    sectPr = section._sectPr
    for el in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(el)
    if fmt or start:
        pg = OxmlElement("w:pgNumType")
        if fmt:
            pg.set(qn("w:fmt"), fmt)
        if start:
            pg.set(qn("w:start"), str(start))
        cols = sectPr.find(qn("w:cols"))
        if cols is not None:
            cols.addprevious(pg)
        else:
            sectPr.append(pg)


def enable_update_fields(doc):
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)


def set_col_widths(table, widths_cm):
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for row in table.rows:
        for i, w in enumerate(widths_cm):
            if i < len(row.cells):
                row.cells[i].width = Cm(w)


# ---------------------------------------------------------------- builder ----
class Report:
    def __init__(self):
        self.doc = Document()
        self.toc_entries: list[tuple[int, str]] = []
        sec = self.doc.sections[0]
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.2)
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)

        normal = self.doc.styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(11)
        normal.font.color.rgb = DARK
        normal.paragraph_format.space_after = Pt(8)
        normal.paragraph_format.line_spacing = 1.15

        for lvl, size in ((1, 16), (2, 13), (3, 12)):
            st = self.doc.styles[f"Heading {lvl}"]
            st.font.name = "Calibri"
            st.font.size = Pt(size)
            st.font.bold = True
            st.font.color.rgb = NAVY
            st.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
            st.paragraph_format.space_after = Pt(8)
            st.paragraph_format.keep_with_next = True

    # -- primitives -------------------------------------------------------
    def para(self, text, size=11, bold=False, italic=False, color=DARK,
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=8, before=0, name="Calibri"):
        p = self.doc.add_paragraph()
        p.alignment = align
        r = p.add_run(text)
        set_run(r, name=name, size=size, bold=bold, italic=italic, color=color)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.line_spacing = 1.15
        return p

    def bullet(self, text, size=11):
        p = self.doc.add_paragraph(style="List Bullet")
        p.clear()
        r = p.add_run(text)
        set_run(r, size=size)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        return p

    def h1(self, text, first=False):
        p = self.doc.add_paragraph(style="Heading 1")
        r = p.add_run(text)
        set_run(r, size=16, bold=True, color=NAVY)
        if not first:
            p.paragraph_format.page_break_before = True
        self.toc_entries.append((1, text))
        return p

    def h2(self, text):
        p = self.doc.add_paragraph(style="Heading 2")
        r = p.add_run(text)
        set_run(r, size=13, bold=True, color=NAVY)
        self.toc_entries.append((2, text))
        return p

    def h3(self, text):
        p = self.doc.add_paragraph(style="Heading 3")
        r = p.add_run(text)
        set_run(r, size=12, bold=True, color=ACCENT)
        self.toc_entries.append((3, text))
        return p

    def front_title(self, text, page_break=True):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if page_break:
            p.paragraph_format.page_break_before = True
        r = p.add_run(text)
        set_run(r, size=16, bold=True, color=NAVY)
        p.paragraph_format.space_after = Pt(18)
        bottom_line(p)
        return p

    def table(self, label, caption, headers, rows, widths=None, font=10):
        cap = self.doc.add_paragraph()
        r = cap.add_run(f"{label}: {caption}" if label else caption)
        set_run(r, size=10, italic=True, color=GRAY)
        cap.paragraph_format.space_before = Pt(8)
        cap.paragraph_format.space_after = Pt(4)

        t = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(headers):
            cell = t.rows[0].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rr = p.add_run(str(h))
            set_run(rr, size=font, bold=True, color=WHITE)
            shade_cell(cell, HEADER_BG)
            cell_borders(cell, "1F4E79")
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.rows[i + 1].cells[j]
                cell.text = ""
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j else WD_ALIGN_PARAGRAPH.LEFT
                rr = p.add_run(str(val))
                set_run(rr, size=font, color=DARK)
                if i % 2 == 1:
                    shade_cell(cell, ALT_ROW)
                cell_borders(cell, "D0D7DE")
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.space_before = Pt(2)
        if widths:
            set_col_widths(t, widths)
        self.doc.add_paragraph()
        return t

    def image(self, path, label, caption, width=6.2):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(f"{label}: {caption}")
        set_run(r, size=10, italic=True, color=GRAY)
        cap.paragraph_format.space_after = Pt(10)

    def page_break(self):
        self.doc.add_page_break()

    # -- sections / footers ----------------------------------------------
    def new_section(self, fmt=None, start=None):
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.2)
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.footer.is_linked_to_previous = False
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in list(fp.runs):
            r._r.getparent().remove(r._r)
        add_page_field(fp)
        set_page_numbering(sec, fmt=fmt, start=start)
        return sec

    # -- TOC --------------------------------------------------------------
    def toc_field(self, fallback_entries):
        p0 = self.doc.add_paragraph()
        r0 = p0.add_run()
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        begin.set(qn("w:dirty"), "true")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = ' TOC \\o "1-3" \\h \\z \\u '
        separate = OxmlElement("w:fldChar")
        separate.set(qn("w:fldCharType"), "separate")
        r0._r.append(begin)
        r0._r.append(instr)
        r0._r.append(separate)

        for lvl, text in fallback_entries:
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.1
            if lvl == 2:
                p.paragraph_format.left_indent = Cm(0.6)
            r = p.add_run(text)
            set_run(r, size=11 if lvl == 1 else 10.5,
                    bold=(lvl == 1), color=NAVY if lvl == 1 else DARK)

        p_end = self.doc.add_paragraph()
        r_end = p_end.add_run()
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        r_end._r.append(end)

    def save(self, path=OUT_PATH):
        enable_update_fields(self.doc)
        self.doc.save(str(path))
        return path


# ================================================================= content ===
def build():
    R = Report()
    doc = R.doc

    # ------------------------------------------------------------ COVER ----
    R.para(TITLE, size=26, bold=True, color=NAVY, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    p = R.para(
        "A Detailed Internship Report submitted in partial fulfillment of the academic "
        "requirements for the subject\nINDUSTRY INTERNSHIP\nas part of the\nBachelor of "
        "Technology\nin\nDEPARTMENT OF ARTIFICIAL INTELLIGENCE & MACHINE LEARNING (AIML)",
        size=13, italic=True, color=ACCENT, align=WD_ALIGN_PARAGRAPH.LEFT, after=14,
    )
    bottom_line(p)
    R.para("By", size=12, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=4)
    R.para("Team Members:", size=12, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=6)

    t = doc.add_table(rows=2, cols=4)
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    for j, h in enumerate(["S. No.", "Roll Number", "Team Member Name", "Gender"]):
        c = t.rows[0].cells[j]
        c.text = ""
        rr = c.paragraphs[0].add_run(h)
        set_run(rr, size=11, bold=True, color=WHITE)
        shade_cell(c, HEADER_BG)
        cell_borders(c, "1F4E79")
    for j, v in enumerate(["1", ROLL, NAME, "M"]):
        c = t.rows[1].cells[j]
        c.text = ""
        rr = c.paragraphs[0].add_run(v)
        set_run(rr, size=11)
        cell_borders(c, "D0D7DE")
    doc.add_paragraph()

    for line in [
        "DEPARTMENT OF ARTIFICIAL INTELLIGENCE & MACHINE LEARNING (AIML)",
        "VASIREDDY VENKATADRI INSTITUTE OF TECHNOLOGY",
        "(Approved by AICTE and permanently affiliated to JNTUK)",
        "Accredited by NBA and NAAC with 'A' Grade",
        "NAMBUR (V), PEDAKAKANI (M), GUNTUR-522 508",
    ]:
        R.para(line, size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    R.para("DECEMBER 2026", size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=18)

    # ------------------------------------------------------- DECLARATION ---
    R.front_title("DECLARATION")
    R.para(
        f"I, {NAME} ({ROLL}), hereby declare that the project entitled \"{TITLE}\", "
        f"developed by me as part of the {PROGRAMME} ({COURSE}) conducted by the Yuva "
        "Internship Programme, is submitted in partial fulfillment of the academic "
        "requirements for the evaluation of INDUSTRY INTERNSHIP for the award of the "
        "BACHELOR OF TECHNOLOGY in Artificial Intelligence & Machine Learning at "
        "Vasireddy Venkatadri Institute of Technology.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    R.para(
        "I further declare that the work presented in this report is based on my project "
        "work and has not been submitted to any other university or institution for the "
        "same purpose.",
    )
    R.para("DATE :", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=24, after=16)
    R.para("PLACE :", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=48)
    R.para("SIGNATURE OF THE CANDIDATE", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    # -------------------------------------------------------- CERTIFICATE ---
    R.front_title("DEPARTMENT OF ARTIFICIAL INTELLIGENCE & MACHINE LEARNING (AIML)")
    R.para(
        "VASIREDDY VENKATADRI INSTITUTE OF TECHNOLOGY: NAMBUR\n"
        "JAWAHARLAL NEHRU TECHNOLOGICAL UNIVERSITY KAKINADA",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=18,
    )
    R.para("CERTIFICATE", size=15, bold=True, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER, after=16)
    R.para(
        f"This certificate attests that the following student has completed the project "
        f"entitled \"{TITLE}\" and that this report accurately represents the work carried "
        f"out during the period from {START} to {END}, as part of the {PROGRAMME} "
        f"conducted in the course {COURSE}.",
    )
    R.table("", "", ["S. No.", "Roll Number", "Team Member Name"],
            [["1", ROLL, NAME]])
    R.para(
        "The project report is submitted in partial fulfillment of the academic "
        "requirements for the evaluation of INDUSTRY INTERNSHIP for the award of the "
        "Bachelor of Technology degree in Artificial Intelligence & Machine Learning, "
        "Vasireddy Venkatadri Institute of Technology.",
    )
    R.para("", after=30)
    p = R.para("Mrs. M. Lavanya (Asst Prof.)", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    R.para("Internship Coordinator", align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
    R.para("Dr. G. Sanjay Gandhi (Prof.)", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    R.para("Head of the Department", align=WD_ALIGN_PARAGRAPH.CENTER)

    # ------------------------------------------------- PROGRAMME OVERVIEW --
    R.front_title("YUVA INTERNSHIP 2026 – PROGRAMME OVERVIEW")
    R.para(
        f"The \"{TITLE}\" project was developed as part of the {PROGRAMME}, a structured "
        "industry internship programme that provided me with opportunities to gain "
        "practical knowledge and hands-on experience in Machine Learning using Python "
        "through end-to-end project development. The internship was completed "
        f"individually over {DURATION}, from {START} to {END}, under faculty guidance."
    )
    R.para(f"Project Title: {TITLE}", align=WD_ALIGN_PARAGRAPH.LEFT, bold=True)
    R.para(f"Programme: {PROGRAMME}", align=WD_ALIGN_PARAGRAPH.LEFT, bold=True)
    R.para(f"Course: {COURSE}", align=WD_ALIGN_PARAGRAPH.LEFT, bold=True)
    R.para(f"Duration: {START} to {END} ({DURATION})", align=WD_ALIGN_PARAGRAPH.LEFT, bold=True)
    R.para("Guidance:", align=WD_ALIGN_PARAGRAPH.LEFT, bold=True, after=2)
    R.bullet("M. Ruthumma (Faculty Guide)")

    # ------------------------------------------------------ UNDERTAKING ----
    R.front_title("LETTER OF UNDERTAKING")
    R.para("To", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    R.para("The Principal", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    R.para("Vasireddy Venkatadri Institute of Technology", align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    R.para("Namburu, Guntur.", align=WD_ALIGN_PARAGRAPH.LEFT, after=10)
    R.para(
        f"Sub: Submission of Internship Report on \"{TITLE}\".",
        bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=10,
    )
    R.para("Dear Sir/Madam,", align=WD_ALIGN_PARAGRAPH.LEFT, after=8)
    R.para(
        f"I am pleased to submit my Internship Evaluation Report titled \"{TITLE}\", "
        f"based on the internship completed in the {PROGRAMME}, in partial fulfillment "
        "of the academic requirements for the award of the Degree of Bachelor of "
        "Technology in Artificial Intelligence & Machine Learning."
    )
    R.para(
        "I hereby undertake that the information presented in this report is based on my "
        "internship experience, the knowledge and practical skills acquired, and the "
        "activities carried out during the internship period. I have made every effort to "
        "present the details accurately and include the relevant information regarding the "
        "internship, work performed, learning outcomes, and individual contributions."
    )
    R.para(
        "This internship provided me with an opportunity to gain practical exposure to my "
        "chosen domain, understand its real-world applications, and improve my technical, "
        "professional, documentation, and problem-solving skills."
    )
    R.para(
        "I assure you that this report has been prepared sincerely for academic evaluation, "
        "and I shall be available to provide any clarification if required. Therefore, I "
        "kindly request you to accept my Internship Evaluation Report."
    )
    R.para("Yours obediently,", align=WD_ALIGN_PARAGRAPH.LEFT, before=8, after=16)
    R.para(NAME, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    R.para(f"ID: {ROLL}", align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    R.para("Department: Artificial Intelligence & Machine Learning",
           align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    R.para(f"Email: {EMAIL}", align=WD_ALIGN_PARAGRAPH.LEFT)

    # ------------------------------------------- CERTIFICATE OF INTERNSHIP --
    R.front_title("CERTIFICATE OF INTERNSHIP")
    R.para("", after=30)
    R.para(
        f"Certificate issued by the Yuva Internship Programme to {NAME} ({ROLL})",
        size=13, italic=True, color=GRAY, align=WD_ALIGN_PARAGRAPH.CENTER, after=10,
    )
    R.para(
        "[Scanned copy of the internship completion certificate to be pasted here]",
        size=11, italic=True, color=GRAY, align=WD_ALIGN_PARAGRAPH.CENTER,
    )

    # ---------------------------------------------------- ACKNOWLEDGEMENT ---
    R.front_title("ACKNOWLEDGEMENT")
    R.para(
        "I express my sincere gratitude to Mr. Vasireddy Vidyasagar, Chairman, Vasireddy "
        "Venkatadri Institute of Technology, for providing the necessary facilities and "
        "support."
    )
    R.para(
        "I extend my heartfelt thanks to Dr. Y. Mallikarjuna Reddy, Principal, and "
        "Dr. G. Sanjay Gandhi, Professor & HOD, Department of Artificial Intelligence and "
        "Machine Learning, for their encouragement and support."
    )
    R.para(
        "I am grateful to Mr. Y. V. Subba Reddy, SPOC, and Mrs. M. Lavanya, Internship "
        "Coordinator, for their valuable guidance and coordination throughout the "
        "internship programme."
    )
    R.para(
        f"I sincerely thank the {PROGRAMME} for conducting the internship and providing an "
        "excellent platform to learn Machine Learning using Python. I also thank my "
        "faculty guide, M. Ruthumma, for her guidance and support during the development "
        "of the project."
    )
    R.para(
        "I also thank Vasireddy Venkatadri Institute of Technology, my faculty mentors, "
        "and all my classmates for their guidance, cooperation, and contributions towards "
        "the successful completion of the Employee Attrition Prediction and Risk "
        "Analytics System."
    )
    R.para("Team Member", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=10, after=2)
    R.para(NAME, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT)

    # ============================== SECTION B — roman front matter =========
    R.new_section(fmt="lowerRoman", start=1)

    # ------------------------------------------------------------ ABSTRACT --
    R.front_title("ABSTRACT", page_break=False)
    R.para(
        "The Machine Learning-Based Employee Attrition Prediction and Risk Analytics "
        "System is an intelligent web-based application designed to identify employees "
        "who are at risk of leaving an organisation, using structured human-resources "
        "data and supervised machine learning techniques. The system aims to assist HR "
        "professionals, managers, and analysts in detecting attrition risk at an early "
        "stage, thereby reducing turnover costs and improving workforce planning. It "
        "leverages Python, pandas, NumPy, Scikit-learn's Random Forest Classifier, "
        "FastAPI, Joblib, HTML, and CSS to provide an easy-to-use attrition prediction "
        "platform."
    )
    R.para(
        "The system consists of four major modules: data preprocessing and exploratory "
        "analysis (process_data.py), supervised and unsupervised modelling "
        "(process_week2.py, process_week3.py), pipeline training and serialisation "
        "(train_model.py), and a FastAPI-based web application (app.py). Employee records "
        "are cleaned, imputed, encoded, and normalised; classifiers such as Logistic "
        "Regression, Decision Tree, Random Forest, and K-Nearest Neighbors are trained "
        "and compared using accuracy, precision, recall, F1, and ROC-AUC; employees are "
        "segmented with K-Means and hierarchical clustering; and the final Random Forest "
        "Pipeline is serialised with Joblib and Pickle. During prediction, a user enters "
        "employee details through the web interface, where they are processed by the same "
        "preprocessing pipeline before being scored by the trained model. The application "
        "then displays the predicted attrition status together with a Low, Medium, or "
        "High risk band derived from the predicted probability."
    )
    R.para(
        f"The internship was completed over {DURATION}, from {START} to {END}, and was "
        "planned as four phases of three weeks each so that every stage of the machine "
        "learning life cycle received deeper coverage. On the held-out test set, the "
        "deployed model achieved an accuracy of 78.8%, precision of 66.7%, recall of "
        "25.6%, F1 of 37.0%, and ROC-AUC of 0.738, against a stay-always baseline of "
        "about 75.6%. Threshold analysis and Low/Medium/High risk bands (0.30 / 0.55) "
        "expose the precision–recall trade-off to the HR user instead of hiding it."
    )
    R.para(
        "The proposed system provides a fast, reliable, and user-friendly solution for "
        "automated attrition risk assessment. By integrating machine learning with a "
        "responsive web interface, it reduces the need for manual review and supports "
        "timely, data-driven retention decisions. The project demonstrates the practical "
        "application of traditional machine learning techniques in human resources "
        "analytics and serves as a scalable foundation for future enhancements such as "
        "model explainability, probability calibration, interactive dashboards, and cloud "
        "deployment."
    )

    # -------------------------------------------------- TABLE OF CONTENTS --
    R.front_title("TABLE OF CONTENTS")
    toc_fallback = [
        (1, "1. INTRODUCTION TO THE INTERNSHIP"),
        (2, "1.1 BACKGROUND"),
        (2, "1.2 PURPOSE AND SCOPE OF THE INTERNSHIP"),
        (2, "1.3 OBJECTIVES OF THE INTERNSHIP"),
        (2, "1.4 OVERVIEW OF THE PROJECT UNDERTAKEN"),
        (2, "1.5 ORGANIZATION OF THE REPORT"),
        (1, "2. INTERNSHIP ORGANIZATION / PROGRAMME OVERVIEW"),
        (2, "2.1 ABOUT THE YUVA INTERNSHIP PROGRAMME"),
        (2, "2.2 YUVA INTERNSHIP 2026"),
        (2, "2.3 CERTIFICATION"),
        (2, "2.4 ACADEMIC INSTITUTION AND GUIDANCE"),
        (1, "3. TRAINING AND KNOWLEDGE ACQUISITION"),
        (2, "3.1 LEARNING APPROACH"),
        (2, "3.2 KNOWLEDGE AREAS ACQUIRED"),
        (2, "3.3 SKILLS ACQUIRED"),
        (1, "4. PRACTICAL LEARNING ACTIVITIES"),
        (2, "4.1 TWELVE-WEEK INTERNSHIP SCHEDULE"),
        (2, "4.2 DATASET PREPARATION"),
        (2, "4.3 DATA PREPROCESSING"),
        (2, "4.4 MODEL TRAINING AND COMPARISON"),
        (2, "4.5 MODEL SELECTION AND PERSISTENCE"),
        (2, "4.6 DEPLOYMENT DEVELOPMENT AND TESTING"),
        (2, "4.7 DOCUMENTATION AND REVIEW"),
        (1, "5. INTERNSHIP PROJECT / WORK OVERVIEW"),
        (2, "5.1 PROBLEM STATEMENT"),
        (2, "5.2 OBJECTIVES OF THE PROJECT"),
        (2, "5.3 EXISTING SYSTEM"),
        (2, "5.4 PROPOSED SYSTEM"),
        (1, "6. METHODOLOGY AND TECHNOLOGY STACK"),
        (2, "6.1 METHODOLOGY"),
        (2, "6.2 SYSTEM ARCHITECTURE"),
        (2, "6.3 MACHINE LEARNING WORKFLOW"),
        (2, "6.4 TECHNOLOGY STACK"),
        (2, "6.5 HARDWARE REQUIREMENTS"),
        (2, "6.6 SOFTWARE REQUIREMENTS"),
        (2, "6.7 DEVELOPMENT ENVIRONMENT"),
        (1, "7. IMPLEMENTATION / EXECUTION"),
        (2, "7.1 MODULES OF THE APPLICATION"),
        (2, "7.2 ALGORITHMS IMPLEMENTED"),
        (2, "7.3 FEATURES USED FOR PREDICTION"),
        (2, "7.4 EXECUTION FLOW OF THE APPLICATION"),
        (1, "8. TESTING, RESULTS AND EVALUATION"),
        (2, "8.1 EVALUATION METHODOLOGY"),
        (2, "8.2 MODEL PERFORMANCE COMPARISON"),
        (2, "8.3 CONFUSION MATRIX ANALYSIS"),
        (2, "8.4 FEATURE IMPORTANCE ANALYSIS"),
        (2, "8.5 OVERALL PERFORMANCE ANALYSIS AND DISCUSSION"),
        (2, "8.6 LIMITATIONS AND VALIDITY OF THE RESULTS"),
        (1, "9. TEAM CONTRIBUTIONS AND COLLABORATION"),
        (2, "9.1 TEAM COMPOSITION"),
        (2, "9.2 WORKING APPROACH AND COLLABORATION"),
        (2, "9.3 BENEFITS OF THE STRUCTURED APPROACH"),
        (1, "10. INDIVIDUAL INTERNSHIP EXPERIENCE AND LEARNING OUTCOMES"),
        (2, "10.1 INTERNSHIP EXPERIENCE"),
        (2, "10.2 LEARNING OUTCOMES"),
        (2, "10.3 CHALLENGES FACED"),
        (2, "10.4 RELEVANCE TO CAREER GOALS"),
        (1, "11. CONCLUSION AND FUTURE SCOPE"),
        (2, "11.1 CONCLUSION"),
        (2, "11.2 FUTURE SCOPE"),
        (1, "12. REFERENCES"),
    ]
    R.toc_field(toc_fallback)

    # ------------------------------------------------------ LIST OF FIGURES
    R.front_title("LIST OF FIGURES")
    figures = [
        ("Fig 1.1", "Overview of the employee attrition prediction and risk analytics system"),
        ("Fig 4.1", "Distribution of attrition in the employee dataset"),
        ("Fig 4.2", "Correlation heatmap of the employee features"),
        ("Fig 5.1", "Problem statement, proposed solution, and expected outcomes"),
        ("Fig 5.2", "Workflow and limitations of the existing manual system"),
        ("Fig 6.1", "System architecture of the employee attrition prediction system"),
        ("Fig 6.2", "Machine Learning workflow of the project"),
        ("Fig 8.1", "ROC curves of the default and tuned Random Forest models"),
        ("Fig 8.2", "Confusion matrices — default versus tuned Random Forest"),
        ("Fig 8.3", "Feature importances of the deployed Random Forest model"),
        ("Fig 8.4", "Precision, recall, and F1 versus the decision threshold"),
        ("Fig 8.5", "K-Means employee segments projected by PCA"),
    ]
    R.table("", "", ["S. No.", "Name"], [[str(i + 1), f"{lbl}: {cap}"] for i, (lbl, cap) in enumerate(figures)],
            widths=[2.0, 14.6], font=10.5)

    # ------------------------------------------------------ LIST OF TABLES
    R.front_title("LIST OF TABLES")
    tables = [
        ("Table 2.1", "Details of the internship programme"),
        ("Table 3.1", "Knowledge areas and their application in the project"),
        ("Table 4.1", "Phase structure of the 12-week internship"),
        ("Table 4.2", "Week-wise internship schedule (12 weeks)"),
        ("Table 6.1", "Technologies used in the project"),
        ("Table 6.2", "Hardware requirements"),
        ("Table 6.3", "Software requirements"),
        ("Table 7.1", "Algorithms and key parameters used in the project"),
        ("Table 8.1", "Sample prediction results from the deployed API"),
        ("Table 8.2", "System performance metrics"),
        ("Table 8.3", "Stratified 5-fold cross-validation results (mean ± sd)"),
        ("Table 8.4", "Comparison of employee attrition prediction approaches"),
        ("Table 8.5", "Limitations and suggested improvements"),
        ("Table 9.1", "Team member and contributions"),
    ]
    R.table("", "", ["S. No.", "Name"], [[str(i + 1), f"{lbl}: {cap}"] for i, (lbl, cap) in enumerate(tables)],
            widths=[2.0, 14.6], font=10.5)

    # ------------------------------------------------ LIST OF ABBREVIATIONS
    R.front_title("LIST OF ABBREVIATIONS")
    abbr = [
        ("AICTE", "All India Council for Technical Education"),
        ("API", "Application Programming Interface"),
        ("AUC", "Area Under the Curve"),
        ("CSV", "Comma-Separated Values"),
        ("EDA", "Exploratory Data Analysis"),
        ("F1", "F1 Score (harmonic mean of precision and recall)"),
        ("HR", "Human Resources"),
        ("HTML", "HyperText Markup Language"),
        ("CSS", "Cascading Style Sheets"),
        ("IQR", "Interquartile Range"),
        ("JNTUK", "Jawaharlal Nehru Technological University Kakinada"),
        ("KNN", "K-Nearest Neighbors"),
        ("ML", "Machine Learning"),
        ("PCA", "Principal Component Analysis"),
        ("PKL", "Pickle (serialised model file)"),
        ("RAM", "Random Access Memory"),
        ("RF", "Random Forest"),
        ("ROC", "Receiver Operating Characteristic"),
        ("UI", "User Interface"),
    ]
    R.table("", "", ["Abbreviation", "Full Form"], [[a, b] for a, b in abbr],
            widths=[3.6, 13.0], font=10.5)

    # ============================== SECTION C — arabic body ================
    R.new_section(fmt="decimal", start=1)

    # ============================================ CHAPTER 1 ================
    R.h1("1. INTRODUCTION TO THE INTERNSHIP", first=True)
    R.h2("1.1 BACKGROUND")
    R.para(
        "Employee attrition – the rate at which employees leave an organisation – is one "
        "of the most expensive people-analytics problems faced by modern companies. "
        "Replacing a trained employee costs a significant fraction of that employee's "
        "annual salary, and unplanned departures disrupt teams, delay projects, and reduce "
        "overall productivity. Human Resources (HR) departments traditionally depend on "
        "periodic manual reviews, exit interviews, and intuition to identify employees "
        "who may leave – an approach that is slow, subjective, and usually acts only "
        "after the resignation has already been submitted."
    )
    R.para(
        "With the rapid advancement of Machine Learning (ML) and data analytics, "
        "organisations can now analyse historical employee records to predict which "
        "employees are at risk of leaving and to take retention action in advance. This "
        "observation formed the motivation for the internship project, in which a "
        "web-based system was built that predicts employee attrition from HR data and "
        "exposes the result as an easy-to-understand risk band through a web application."
    )

    R.h2("1.2 PURPOSE AND SCOPE OF THE INTERNSHIP")
    R.para(
        f"The {PROGRAMME} was completed in online/project mode from {START} to {END}, a "
        f"duration of {DURATION}. The internship course, {COURSE}, gave me an opportunity "
        "to learn the Python ecosystem for Machine Learning and to apply it to a practical "
        "problem from the human-resources domain. I undertook the project individually "
        "from the Department of Artificial Intelligence & Machine Learning and developed "
        "a complete working application as the internship project."
    )
    R.para(
        "The scope of the internship covered generation and preprocessing of an employee "
        "dataset, exploratory data analysis, training and comparison of supervised "
        "classifiers for attrition, unsupervised segmentation of employees with K-Means "
        "and hierarchical clustering, rigorous model evaluation with stratified "
        "cross-validation and grid search, and delivery of the final model through a "
        "FastAPI service with a browser-based HR interface that displays an attrition "
        "risk band for every employee profile."
    )

    R.h2("1.3 OBJECTIVES OF THE INTERNSHIP")
    R.para("The main objectives of the internship were:", after=4)
    for b in [
        "To gain working knowledge of Python programming and its libraries (pandas, "
        "NumPy, Matplotlib, seaborn, Scikit-learn) for Machine Learning.",
        "To understand the complete Machine Learning pipeline: data collection, "
        "preprocessing, exploratory analysis, model training, evaluation, and deployment.",
        "To classify employee attrition using supervised algorithms such as Logistic "
        "Regression, Decision Tree, Random Forest, and K-Nearest Neighbors.",
        "To explore unsupervised learning with K-Means clustering, hierarchical "
        "clustering, and Principal Component Analysis for employee segmentation.",
        "To evaluate models honestly with confusion matrices, precision, recall, F1, "
        "ROC-AUC, stratified k-fold cross-validation, and GridSearchCV.",
        "To deploy the trained model as a FastAPI web service with an easy-to-use HR "
        "interface and a Low / Medium / High attrition risk band.",
        "To develop teamwork, documentation, and presentation skills through structured "
        "weekly project work.",
    ]:
        R.bullet(b)

    R.h2("1.4 OVERVIEW OF THE PROJECT UNDERTAKEN")
    R.para(
        f"The internship project, \"{TITLE}\", is an intelligent web-based application "
        "developed using Python, pandas, Scikit-learn, FastAPI, Joblib, HTML, and CSS. "
        "The user enters the details of an employee – age, gender, department, city, "
        "years of experience, monthly salary, and performance score – through the web "
        "page; the values are standardised and one-hot encoded by the same Scikit-learn "
        "Pipeline that was used during training, and a Random Forest classifier returns "
        "the probability that the employee will leave. The application then displays the "
        "prediction together with a Low, Medium, or High attrition risk band so that an "
        "HR lead can decide where to focus retention efforts. Fig 1.1 gives an overview "
        "of the system."
    )
    R.image(ASSETS / "fig_overview.png", "Fig 1.1",
            "Overview of the employee attrition prediction and risk analytics system")

    R.h2("1.5 ORGANIZATION OF THE REPORT")
    R.para(
        "This report documents the complete internship journey. Chapter 2 describes the "
        "organization and the programme. Chapter 3 summarizes the knowledge acquired and "
        "Chapter 4 the practical learning activities, including the twelve-week schedule. "
        "Chapter 5 presents the internship project, and Chapter 6 explains the methodology "
        "and technology stack. Chapter 7 describes the implementation, while Chapter 8 "
        "presents testing, results, and evaluation. Chapter 9 describes the project "
        "contributions and working approach, and Chapter 10 records the individual "
        "internship experience and learning outcomes. Chapter 11 gives the conclusion and "
        "future scope, and Chapter 12 lists the references."
    )

    # ============================================ CHAPTER 2 ================
    R.h1("2. INTERNSHIP ORGANIZATION / PROGRAMME OVERVIEW")
    R.h2("2.1 ABOUT THE YUVA INTERNSHIP PROGRAMME")
    R.para(
        "The Yuva Internship Programme provides engineering students with structured, "
        "project-based industry internship experience that bridges classroom learning and "
        "real-world application. The programme is designed to make students complete a "
        "full technology project – from problem definition to deployment – within a "
        "fixed weekly schedule, under faculty guidance, and to submit documented evidence "
        "of their work at the end of every week. The programme emphasises practical "
        "skills, regular deliverables, and professional communication in addition to "
        "technical correctness."
    )

    R.h2("2.2 YUVA INTERNSHIP 2026")
    R.para(
        f"The {PROGRAMME} was conducted in online/project mode over a period of "
        f"{DURATION}, from {START} to {END}. The course undertaken was {COURSE}. "
        "Table 2.1 summarises the details of the programme."
    )
    R.table("Table 2.1", "Details of the internship programme",
            ["Particular", "Details"],
            [
                ["Organization", "Yuva Internship Programme – 2026"],
                ["Programme", "Yuva Internship Programme – 2026 (Industry Internship)"],
                ["Course", COURSE],
                ["Mode", "Online / Project-based"],
                ["Duration", f"{START} to {END} ({DURATION})"],
                ["Student", f"{NAME} ({ROLL})"],
                ["Project Undertaken", TITLE],
                ["Institution", "Vasireddy Venkatadri Institute of Technology, Nambur, Guntur"],
                ["Faculty Guide", "M. Ruthumma"],
            ],
            widths=[4.2, 12.4])

    R.h2("2.3 CERTIFICATION")
    R.para(
        "On successful completion, a certificate is issued to each participating student. "
        "The certificate states that the student has successfully completed the course "
        f"{COURSE} under the {PROGRAMME}, conducted from {START} to {END}. A copy of the "
        "internship certificate is included in the preliminary pages of this report."
    )

    R.h2("2.4 ACADEMIC INSTITUTION AND GUIDANCE")
    R.para(
        "The internship was carried out as part of the B.Tech curriculum of the Department "
        "of Artificial Intelligence & Machine Learning at Vasireddy Venkatadri Institute "
        "of Technology, which is approved by AICTE, permanently affiliated to JNTUK, and "
        "accredited by NBA and NAAC with 'A' Grade. I worked under the guidance of "
        "M. Ruthumma, with coordination by the Internship Coordinator, Mrs. M. Lavanya, "
        "and the Head of the Department, Dr. G. Sanjay Gandhi."
    )

    # ============================================ CHAPTER 3 ================
    R.h1("3. TRAINING AND KNOWLEDGE ACQUISITION")
    R.h2("3.1 LEARNING APPROACH")
    R.para(
        "The internship followed a structured, weekly learning approach supported by "
        "guided sessions, weekly submissions, and a final project. The theoretical "
        "concepts of Machine Learning were learned first and were then applied step by "
        "step to the employee dataset, so that every concept studied had a direct "
        "practical use in the project. The twelve-week schedule was divided into four "
        "phases of three weeks each (Chapter 4), which allowed each stage of the machine "
        "learning life cycle – preprocessing, supervised learning, unsupervised "
        "learning and evaluation, and deployment – to be practiced in depth rather "
        "than rushed."
    )

    R.h2("3.2 KNOWLEDGE AREAS ACQUIRED")
    R.h3("3.2.1 Python Programming")
    R.para(
        "Python was the primary language of the internship. I learned its syntax, data "
        "structures, functions, and modules, and used it for data preprocessing, model "
        "training, prediction logic, clustering, and the backend of the web application."
    )
    R.h3("3.2.2 Data Analysis with pandas and NumPy")
    R.para(
        "pandas was used to load the employee CSV files into DataFrames, inspect dtypes "
        "and missing values, remove duplicates, group records by department and salary "
        "band, and prepare model-ready tables. NumPy provided the numerical arrays used "
        "for scaling, distance calculations, and matrix operations."
    )
    R.h3("3.2.3 Data Visualisation with Matplotlib and seaborn")
    R.para(
        "Matplotlib and seaborn were used to study the data graphically: attrition counts, "
        "age and salary distributions, department composition, box plots before and after "
        "outlier treatment, correlation heatmaps, ROC curves, confusion matrices, elbow "
        "and silhouette plots, and threshold sweeps. Every chart used in this report was "
        "generated by the project scripts and saved as a PNG file."
    )
    R.h3("3.2.4 Machine Learning Fundamentals")
    R.para(
        "The internship covered the difference between supervised and unsupervised "
        "learning, train/test splitting with a fixed random state, the meaning of "
        "overfitting and generalisation, and the effect of class imbalance – in the "
        "capstone dataset only 24.4% of employees had left, so a model that always "
        "predicts 'stay' already reaches about 75.6% accuracy."
    )
    R.h3("3.2.5 Classification and Regression Algorithms")
    R.para(
        "Traditional algorithms such as Logistic Regression, Decision Tree, Random Forest, "
        "and K-Nearest Neighbors were implemented for the attrition classification task, "
        "and Linear Regression and a Decision Tree Regressor were used to predict Monthly "
        "Salary. Random Forest was chosen as the final classifier because it is robust to "
        "noisy data and combines many decision trees to reduce overfitting."
    )
    R.h3("3.2.6 Unsupervised Learning")
    R.para(
        "K-Means clustering (with the elbow method and silhouette analysis), Ward "
        "hierarchical clustering with a dendrogram, and Principal Component Analysis were "
        "used to segment employees into interpretable career-stage personas and to "
        "visualise the data in two dimensions."
    )
    R.h3("3.2.7 Model Evaluation")
    R.para(
        "I learned to evaluate trained models with confusion matrices, precision, recall, "
        "F1, and ROC-AUC; to use stratified 5-fold cross-validation so that metrics are "
        "not an accident of one split; to tune hyperparameters with GridSearchCV; and to "
        "sweep the decision threshold to understand the precision–recall trade-off "
        "before choosing a cutoff."
    )
    R.h3("3.2.8 Model Deployment")
    R.para(
        "Scikit-learn Pipelines, Joblib and Pickle serialisation, FastAPI, Pydantic "
        "validation, Uvicorn, and HTML/CSS were used to turn the trained model into a "
        "usable web service with a browser interface, an interactive API documentation "
        "page at /docs, and a presentation deck."
    )
    R.table("Table 3.1", "Knowledge areas and their application in the project",
            ["Knowledge Area", "Tool / Concept", "Application in the Project"],
            [
                ["Programming", "Python 3.x", "Backend logic, preprocessing, training, prediction"],
                ["Data analysis", "pandas, NumPy", "Loading, cleaning, and transforming employee records"],
                ["Visualisation", "Matplotlib, seaborn", "EDA charts, ROC curves, heatmaps, sweeps"],
                ["Machine Learning", "Scikit-learn", "Classification, regression, clustering, PCA"],
                ["Evaluation", "GridSearchCV, cross-validation", "Hyperparameter tuning and honest model comparison"],
                ["Model persistence", "Joblib, Pickle", "Saving and loading attrition_pipeline.joblib / .pkl"],
                ["Web application", "FastAPI, HTML5, CSS3, Pydantic", "Prediction API and the HR risk interface"],
            ],
            widths=[3.4, 5.0, 8.2])

    R.h2("3.3 SKILLS ACQUIRED")
    for b in [
        "Technical skills: Python programming, data preprocessing with pandas, model "
        "building and evaluation with Scikit-learn, clustering and PCA, and web "
        "application development with FastAPI.",
        "Analytical skills: understanding the strengths and limitations of different "
        "algorithms, interpreting confusion matrices and ROC curves, and reasoning about "
        "the precision–recall trade-off of a decision threshold.",
        "Professional skills: time management against a twelve-week schedule, technical "
        "documentation, version control with Git/GitHub, and presentation of project work.",
    ]:
        R.bullet(b)

    # ============================================ CHAPTER 4 ================
    R.h1("4. PRACTICAL LEARNING ACTIVITIES")
    R.para(
        "The practical work of the internship was organised as a sequence of hands-on "
        "activities spread over twelve weeks, each of which produced a concrete output "
        "used in the final system. Because the academic requirement is a twelve-week "
        "internship, each stage of the four-week project plan was expanded into three "
        "weeks of deeper, more detailed work: the original Week 1 became Weeks 1–3, "
        "the original Week 2 became Weeks 4–6, the original Week 3 became Weeks "
        "7–9, and the original Week 4 became Weeks 10–12. Table 4.1 summarises "
        "the phase structure and Table 4.2 gives the week-wise schedule."
    )
    R.table("Table 4.1", "Phase structure of the 12-week internship",
            ["Phase", "Weeks", "Corresponds to", "Focus"],
            [
                ["Phase 1 – Foundations & Data Preprocessing", "Weeks 1–3",
                 "Original Week 1", "Python, EDA, cleaning, encoding, scaling"],
                ["Phase 2 – Supervised Learning", "Weeks 4–6",
                 "Original Week 2", "Classification and regression model comparison"],
                ["Phase 3 – Unsupervised Learning & Evaluation", "Weeks 7–9",
                 "Original Week 3", "Clustering, PCA, cross-validation, tuning"],
                ["Phase 4 – Deployment & Capstone", "Weeks 10–12",
                 "Original Week 4", "Pipeline, FastAPI, web UI, documentation"],
            ],
            widths=[5.6, 2.6, 3.0, 5.4])

    R.table("Table 4.2", "Week-wise internship schedule (12 weeks)",
            ["Week", "Dates (2026)", "Key Activities", "Deliverables"],
            [
                ["Week 1", "01 Aug – 07 Aug",
                 "Orientation and project setup; Python and pandas refresher; environment "
                 "setup (NumPy, Matplotlib, seaborn, Scikit-learn); loading the raw "
                 "employee dataset and inspecting shape, dtypes, and missing values",
                 "Git repository, project plan, dataset inventory"],
                ["Week 2", "08 Aug – 14 Aug",
                 "Exploratory data analysis: attrition distribution, age and salary "
                 "distributions, department and city composition, salary versus "
                 "performance, correlation heatmap; documented insights",
                 "EDA charts (PNG), insights note"],
                ["Week 3", "15 Aug – 21 Aug",
                 "Data cleaning: missing-value imputation, duplicate removal, "
                 "inconsistent-category fixes, IQR outlier treatment, feature selection, "
                 "one-hot encoding, Min-Max normalisation",
                 "cleaned_preprocessed_employee_data.csv, process_data.py, Week 1 report"],
                ["Week 4", "22 Aug – 28 Aug",
                 "Machine Learning fundamentals; stratified train/test split (80/20, "
                 "random_state 42); Logistic Regression and Decision Tree classifiers for "
                 "attrition; baseline metrics",
                 "Baseline models, metric computation script"],
                ["Week 5", "29 Aug – 04 Sep",
                 "Random Forest and K-Nearest Neighbors training; comparison with "
                 "accuracy, precision, recall, F1, and ROC-AUC; confusion matrices and "
                 "ROC curves for all classifiers",
                 "clf_metric_comparison, confusion_matrices, roc_curves charts"],
                ["Week 6", "05 Sep – 11 Sep",
                 "Regression side of the project: Linear Regression and Decision Tree "
                 "Regressor for MonthlySalary; residual and predicted-versus-actual "
                 "plots; feature-importance study; model selection summary",
                 "process_week2.py, Week 2 report"],
                ["Week 7", "12 Sep – 18 Sep",
                 "Unsupervised learning: standardising Age, YearsExperience, MonthlySalary "
                 "and PerformanceScore; K-Means for k = 2–8; elbow and silhouette "
                 "analysis; cluster profiling",
                 "Elbow/silhouette charts, cluster profile table"],
                ["Week 8", "19 Sep – 25 Sep",
                 "Ward hierarchical clustering with a 60-row dendrogram; Principal "
                 "Component Analysis (98.3% variance in two components); visualising the "
                 "employee segments in PCA space",
                 "Dendrogram, PCA scatter plots, segment personas"],
                ["Week 9", "26 Sep – 02 Oct",
                 "Model evaluation: stratified 5-fold cross-validation inside a Pipeline; "
                 "GridSearchCV over 72 Random Forest configurations; threshold sweep and "
                 "class_weight='balanced' refit",
                 "process_week3.py, evaluation charts, Week 3 report"],
                ["Week 10", "03 Oct – 09 Oct",
                 "Capstone training: StandardScaler + OneHotEncoder + Random Forest "
                 "Pipeline; GridSearchCV on F1 (12 configurations × 5 folds); "
                 "serialisation with Joblib and Pickle",
                 "attrition_pipeline.joblib, attrition_pipeline.pkl, metadata.json"],
                ["Week 11", "10 Oct – 16 Oct",
                 "FastAPI service: Pydantic request validation, POST /predict, GET "
                 "/health and /metadata, OpenAPI docs at /docs; HR web form; Low/Medium/"
                 "High risk bands at 0.30 and 0.55; endpoint testing",
                 "app.py, HTML/CSS templates, endpoint test log"],
                ["Week 12", "17 Oct – 24 Oct",
                 "Final hold-out evaluation and threshold analysis; presentation deck; "
                 "report writing and figure preparation; GitHub submission and review",
                 "Capstone report, /presentation deck, final submission"],
            ],
            widths=[1.7, 3.0, 7.6, 4.3], font=9)

    R.h2("4.1 TWELVE-WEEK INTERNSHIP SCHEDULE")
    R.para(
        "Table 4.2 is the working schedule of the internship. Every activity of the "
        "original four-week plan appears three times over, spread across three weeks, "
        "with additional depth in each stage: exploratory analysis and cleaning receive "
        "their own weeks instead of a single week, model comparison is separated from "
        "regression practice, clustering is split from evaluation, and deployment is "
        "separated from final documentation. Weekly deliverables were submitted to the "
        "faculty guide, and the four Word reports of the individual phases were combined "
        "into this internship report."
    )

    R.h2("4.2 DATASET PREPARATION")
    R.para(
        "The project uses a structured employee dataset in CSV form with the "
        "human-resources schema used throughout the internship: Age, Gender, Department, "
        "City, YearsExperience, MonthlySalary, PerformanceScore, and Attrition (Yes/No). "
        "The dataset was prepared with realistic data-quality issues – missing values, "
        "duplicate rows, inconsistent text categories, and outliers – so that the "
        "preprocessing stage had genuine problems to solve. The cleaned version of the "
        "same table is produced by process_data.py and is reused by every later script."
    )
    R.image(W1 / "attrition_count.png", "Fig 4.1",
            "Distribution of attrition in the employee dataset")

    R.h2("4.3 DATA PREPROCESSING")
    R.para(
        "Every employee record is checked for missing values (mean/median/mode "
        "imputation), duplicate rows are removed, inconsistent category text is "
        "standardised, outliers are treated with the Interquartile Range (IQR) method, "
        "categorical variables are one-hot encoded, and numerical variables are normalised "
        "with Min-Max scaling. The same transformations are later encoded inside the "
        "deployment Pipeline, so that training and prediction data are always consistent."
    )
    R.image(W1 / "correlation_heatmap.png", "Fig 4.2",
            "Correlation heatmap of the employee features")

    R.h2("4.4 MODEL TRAINING AND COMPARISON")
    R.para(
        "The cleaned data is split into 80% training and 20% testing sets with a fixed "
        "random state (42). Attrition is predicted with Logistic Regression, Decision "
        "Tree, Random Forest, and K-Nearest Neighbors; MonthlySalary is predicted with "
        "Linear Regression and a Decision Tree Regressor. Every classifier is scored with "
        "accuracy, precision, recall, F1, and ROC-AUC, and the comparison is visualised "
        "in the outputs folder of Week 2."
    )

    R.h2("4.5 MODEL SELECTION AND PERSISTENCE")
    R.para(
        "Random Forest was selected as the final classifier because it combines many "
        "decision trees, reduces overfitting, is robust to noisy data, and gives stable "
        "results while remaining lightweight and fast. The final model is wrapped "
        "together with StandardScaler and OneHotEncoder in a single Scikit-learn Pipeline "
        "and saved in both serialisation formats used by the project – "
        "attrition_pipeline.joblib (loaded by the API) and attrition_pipeline.pkl "
        "(Pickle) – so the web application can load it directly without retraining."
    )

    R.h2("4.6 DEPLOYMENT DEVELOPMENT AND TESTING")
    R.para(
        "The user interface was developed with FastAPI, HTML5, and CSS3. It has a home "
        "page with a form for the seven employee features and a result section that shows "
        "the predicted attrition status, the leave probability, and the Low/Medium/High "
        "risk band. The application runs on the Uvicorn server and was tested by "
        "submitting sample employee profiles through the browser form and through the "
        "POST /predict endpoint (Chapter 8)."
    )

    R.h2("4.7 DOCUMENTATION AND REVIEW")
    R.para(
        "Each phase produced a Word report (Week 1 preprocessing, Week 2 supervised "
        "modelling, Week 3 unsupervised learning and evaluation, Week 4 capstone "
        "deployment), a README describing how to run the scripts, and a set of charts. "
        "All code and reports were pushed to the project GitHub repository, reviewed with "
        "the faculty guide, and finally consolidated into this twelve-week internship "
        "report."
    )

    # ============================================ CHAPTER 5 ================
    R.h1("5. INTERNSHIP PROJECT / WORK OVERVIEW")
    R.h2("5.1 PROBLEM STATEMENT")
    R.para(
        "Identifying employees who are about to leave depends on manual observation, "
        "periodic reviews, and the intuition of experienced HR staff. This process is "
        "slow, labour-intensive, and prone to human error, and it usually begins only "
        "after a resignation letter has already been submitted. Departures then force the "
        "organisation into expensive, reactive hiring and cause loss of knowledge and "
        "momentum."
    )
    R.para(
        "There is a need for an automated system that can analyse historical employee "
        "records, estimate the probability that a given employee will leave, and present "
        "that estimate as an actionable risk level before the employee resigns. The "
        "proposed system addresses this need through a Machine Learning-based web "
        "application. Fig 5.1 summarises the problem, the proposed solution, and the "
        "expected outcomes."
    )
    R.image(ASSETS / "fig_problem.png", "Fig 5.1",
            "Problem statement, proposed solution, and expected outcomes")

    R.h2("5.2 OBJECTIVES OF THE PROJECT")
    for b in [
        "To develop an automated employee attrition prediction system using Machine "
        "Learning.",
        "To predict attrition from HR records using the Random Forest Classifier and to "
        "compare it with Logistic Regression, Decision Tree, and KNN.",
        "To preprocess employee data with imputation, outlier treatment, encoding, and "
        "normalisation.",
        "To segment employees with unsupervised learning so that risk can be understood "
        "in the context of career stages.",
        "To provide an easy-to-use web interface for entering employee details and "
        "receiving a risk band.",
        "To expose the precision–recall trade-off through probability thresholds "
        "instead of hiding it behind a single number.",
        "To build a scalable foundation for future AI-based people-analytics "
        "applications.",
    ]:
        R.bullet(b)

    R.h2("5.3 EXISTING SYSTEM")
    R.para(
        "Traditionally, attrition risk is identified through manual inspection of "
        "employee records by experienced HR staff, supported by exit interviews after an "
        "employee has already resigned. Although this method can be insightful when "
        "performed by an expert, it is slow, subjective, and not easily scalable across "
        "departments and locations. Spreadsheet-only reporting, rule-based dashboards, and "
        "Deep Learning approaches also exist, but each has limitations, as compared in "
        "Table 8.4. Fig 5.2 shows the workflow of the existing manual system."
    )
    R.image(ASSETS / "fig_existing.png", "Fig 5.2",
            "Workflow and limitations of the existing manual system")
    R.h3("5.3.1 Limitations of the Existing System")
    for b in [
        "Requires experienced HR judgement and is therefore subjective.",
        "Time-consuming and labour-intensive across large organisations.",
        "Not easily scalable across departments, cities, and locations.",
        "Prone to human errors and inconsistent decisions between reviewers.",
        "No quantitative early-warning signal – action begins only after the "
        "resignation.",
        "Rule-based dashboards describe the past; they do not predict the future.",
        "Deep Learning needs large datasets and GPU resources for a tabular problem that "
        "classical ML solves cheaply.",
    ]:
        R.bullet(b)

    R.h2("5.4 PROPOSED SYSTEM")
    R.para(
        "The proposed system is a lightweight, web-based Machine Learning solution that "
        "predicts employee attrition from HR records. It uses pandas for preprocessing, a "
        "Random Forest Classifier inside a Scikit-learn Pipeline for prediction, and a "
        "FastAPI web application for the user interface. After the leave probability is "
        "computed, the system converts it into a Low, Medium, or High risk band using "
        "thresholds of 0.30 and 0.55 and displays the result to the user."
    )
    R.h3("5.4.1 Advantages of the Proposed System")
    for b in [
        "Automatic attrition prediction from seven simple employee attributes.",
        "Risk band shown with every prediction, not just a bare class label.",
        "Fast, lightweight model that does not need a GPU.",
        "The preprocessing travels inside the Pipeline, so the API cannot skip a step.",
        "A simple browser-based interface that needs minimal technical knowledge.",
        "Interactive API documentation at /docs and a presentation deck at "
        "/presentation.",
        "Modular design (preprocessing, modelling, evaluation, deployment) that is easy "
        "to maintain and upgrade.",
    ]:
        R.bullet(b)

    # ============================================ CHAPTER 6 ================
    R.h1("6. METHODOLOGY AND TECHNOLOGY STACK")
    R.h2("6.1 METHODOLOGY")
    R.para(
        "The project follows a systematic approach consisting of data collection, data "
        "cleaning, exploratory analysis, feature encoding and scaling, model training, "
        "hyperparameter tuning, evaluation, serialisation, and deployment. Employee "
        "records are loaded from CSV, cleaned of missing values, duplicates, and "
        "outliers, and split into training (80%) and testing (20%) sets. Classifiers are "
        "trained and compared with accuracy, precision, recall, F1, and ROC-AUC; the best "
        "Random Forest configuration is selected with GridSearchCV and wrapped into a "
        "Pipeline with StandardScaler and OneHotEncoder. At run time, an employee profile "
        "submitted to the API is transformed by the same Pipeline, scored by the forest, "
        "converted into a risk band, and displayed on the web page."
    )

    R.h2("6.2 SYSTEM ARCHITECTURE")
    R.para(
        "The system follows a modular architecture. It begins with dataset preparation "
        "and model training, followed by profile input, attrition prediction, and the "
        "display of the risk band through a web application, as shown in Fig 6.1."
    )
    R.image(W4 / "architecture.png", "Fig 6.1",
            "System architecture of the employee attrition prediction system", width=6.4)
    R.para("The architecture consists of five modules:", after=4)
    for b in [
        "Data Preprocessing Module (process_data.py) – generates the employee "
        "dataset, cleans it, and produces the EDA charts of Week 1.",
        "Supervised Modelling Module (process_week2.py) – trains and compares the "
        "classification and regression algorithms of Week 2.",
        "Unsupervised & Evaluation Module (process_week3.py) – runs K-Means, "
        "hierarchical clustering, PCA, cross-validation, and grid search.",
        "Pipeline Training Module (train_model.py) – builds the deployment Pipeline, "
        "tunes it, evaluates it, and serialises it with Joblib and Pickle.",
        "Web Application Module (app.py) – FastAPI service that validates input, "
        "calls the model, and displays the result in the browser.",
    ]:
        R.bullet(b)
    R.h3("6.2.1 Working of the System")
    for b in [
        "The user opens the web application and fills in the employee form (age, gender, "
        "department, city, years of experience, monthly salary, performance score).",
        "The browser submits the form to the relative path /predict (POST), so the "
        "interface works on any host without hard-coded addresses.",
        "Pydantic validates the request body against the expected schema.",
        "The Pipeline standardises the four numerical features and one-hot encodes the "
        "three categorical features exactly as during training.",
        "The Random Forest predicts the probability of leaving by averaging the votes of "
        "its decision trees.",
        "The probability is converted into a class (0.5 cut-off) and a Low / Medium / "
        "High risk band (0.30 / 0.55).",
        "The web page displays the predicted status, the probability, and the risk band.",
    ]:
        R.bullet(b)

    R.h2("6.3 MACHINE LEARNING WORKFLOW")
    R.para(
        "The Machine Learning workflow followed in the project is shown in Fig 6.2. It "
        "begins with dataset collection and cleaning and ends with the evaluation of the "
        "model and its serialisation for deployment."
    )
    R.image(ASSETS / "fig_workflow.png", "Fig 6.2",
            "Machine Learning workflow of the project")

    R.h2("6.4 TECHNOLOGY STACK")
    R.table("Table 6.1", "Technologies used in the project",
            ["Technology", "Purpose"],
            [
                ["Python 3.x", "Primary programming language for the entire application"],
                ["pandas, NumPy", "Data loading, cleaning, transformation, and numerical arrays"],
                ["Matplotlib, seaborn", "Exploratory charts and evaluation plots"],
                ["Scikit-learn", "Classifiers, regressors, clustering, PCA, Pipeline, GridSearchCV"],
                ["FastAPI", "Web framework for the /predict API and the application routes"],
                ["Pydantic", "Request validation and response models"],
                ["Uvicorn", "ASGI server that runs the FastAPI application"],
                ["Joblib, Pickle", "Saving and loading the trained Pipeline"],
                ["HTML5, CSS3", "Frontend user interface"],
                ["Employee HR dataset", "Training, validation, and testing of the models"],
            ],
            widths=[4.6, 12.0])

    R.h2("6.5 HARDWARE REQUIREMENTS")
    R.table("Table 6.2", "Hardware requirements",
            ["Component", "Requirement"],
            [
                ["Processor", "Intel Core i3 / i5 or higher"],
                ["RAM", "Minimum 4 GB (8 GB recommended)"],
                ["Hard Disk", "Free space sufficient for the dataset and the ~7 MB trained models"],
                ["Monitor", "1366 × 768 resolution or higher"],
                ["Keyboard and Mouse", "Standard keyboard and optical mouse"],
                ["Internet", "Required for installing packages and for pushing to GitHub"],
            ],
            widths=[4.6, 12.0])

    R.h2("6.6 SOFTWARE REQUIREMENTS")
    R.table("Table 6.3", "Software requirements",
            ["Software", "Purpose"],
            [
                ["Operating System", "Windows 10/11 or Linux"],
                ["Programming Language", "Python 3.x"],
                ["Libraries", "pandas, numpy, matplotlib, seaborn, scikit-learn, scipy, "
                              "joblib, fastapi, uvicorn, pydantic"],
                ["Frontend", "HTML5, CSS3"],
                ["IDE", "Any Python IDE (IDLE, VS Code, PyCharm, or Jupyter Notebook)"],
                ["Browser", "Any modern web browser (Google Chrome / Microsoft Edge)"],
            ],
            widths=[4.6, 12.0])

    R.h2("6.7 DEVELOPMENT ENVIRONMENT")
    R.para(
        "The system was developed entirely in Python. The required libraries are "
        "installed with a single command (pip install -r requirements.txt). The "
        "preprocessing and modelling scripts are run directly with Python, the deployment "
        "model is trained with python train_model.py, and the web application is started "
        "with uvicorn app:app --host 0.0.0.0 --port 8000, which serves the HR form at /, "
        "the prediction API at /predict, the interactive API documentation at /docs, and "
        "the slide deck at /presentation."
    )

    # ============================================ CHAPTER 7 ================
    R.h1("7. IMPLEMENTATION / EXECUTION")
    R.h2("7.1 MODULES OF THE APPLICATION")
    R.para(
        "The application consists of five functional modules that work together to "
        "prepare the data, train and evaluate the models, serialise the final Pipeline, "
        "and present the result to the user."
    )
    R.h3("7.1.1 Data Preprocessing Module (process_data.py)")
    R.para(
        "Generates the employee dataset with realistic data-quality issues, imputes "
        "missing values, removes duplicates, standardises categories, treats outliers "
        "with the IQR method, selects features, applies one-hot encoding and Min-Max "
        "scaling, and writes the cleaned CSV together with the eight EDA charts used in "
        "Chapter 4."
    )
    R.h3("7.1.2 Supervised Modelling Module (process_week2.py)")
    R.para(
        "Trains Logistic Regression, Decision Tree, Random Forest, and K-Nearest "
        "Neighbors for attrition and Linear Regression and Decision Tree Regressor for "
        "MonthlySalary, then produces the metric-comparison, ROC, confusion-matrix, "
        "coefficient, and feature-importance charts."
    )
    R.h3("7.1.3 Unsupervised & Evaluation Module (process_week3.py)")
    R.para(
        "Standardises the clustering features, runs K-Means for k = 2–8 with elbow "
        "and silhouette analysis, cuts a Ward dendrogram, projects the clusters with PCA, "
        "then evaluates the attrition classifiers with stratified 5-fold cross-validation, "
        "GridSearchCV, a threshold sweep, and a class_weight='balanced' refit."
    )
    R.h3("7.1.4 Pipeline Training Module (train_model.py)")
    R.para(
        "Builds the 800-row deployment dataset (24.4% leavers), wraps StandardScaler and "
        "OneHotEncoder with a Random Forest inside one Scikit-learn Pipeline, selects "
        "hyperparameters with GridSearchCV on F1 (12 configurations × 5 stratified "
        "folds), computes the hold-out metrics, and saves the fitted Pipeline as "
        "attrition_pipeline.joblib and attrition_pipeline.pkl together with metadata.json."
    )
    R.h3("7.1.5 Web Application Module (app.py)")
    R.para(
        "A FastAPI application bound to 0.0.0.0 with Pydantic validation, POST /predict, "
        "GET /health, GET /metadata, OpenAPI documentation at /docs, an HR form at / that "
        "calls the relative path /predict, and an eight-slide deck at /presentation."
    )

    R.h2("7.2 ALGORITHMS IMPLEMENTED")
    R.para(
        "The Random Forest Classifier from Scikit-learn was implemented as the final "
        "attrition predictor. Random Forest is an ensemble technique that combines "
        "multiple decision trees: it randomly selects subsets of the training data, "
        "builds several decision trees independently, lets each tree predict a class, and "
        "obtains the final prediction by majority voting among all trees. This reduces "
        "overfitting and improves prediction accuracy. Logistic Regression, Decision Tree, "
        "and K-Nearest Neighbors were implemented for comparison, Linear Regression and a "
        "Decision Tree Regressor for the salary task, and K-Means, Ward hierarchical "
        "clustering, and PCA for employee segmentation. The key parameters of the "
        "deployed model are given in Table 7.1."
    )
    R.table("Table 7.1", "Algorithms and key parameters used in the project",
            ["Parameter", "Value", "Description"],
            [
                ["Algorithm", "Random Forest Classifier", "Attrition classification inside a Pipeline"],
                ["Numeric scaling", "StandardScaler", "z-score normalisation of the four numeric features"],
                ["Categorical encoding", "OneHotEncoder", "Dummy columns for gender, department, and city"],
                ["n_estimators", "300 (best from grid)", "Decision trees in the forest"],
                ["max_depth", "None (best from grid)", "Trees grown to full depth on bootstrap samples"],
                ["min_samples_split", "2 (best from grid)", "Minimum samples required to split a node"],
                ["max_features", "sqrt (best from grid)", "Features considered at each split"],
                ["Test Size", "20% (640 train / 160 test)", "Share of the dataset held out for testing"],
                ["Random State", "42", "Ensures reproducible results"],
                ["Model Selection", "GridSearchCV on F1", "12 configurations × 5 stratified folds"],
                ["Model Format", "Joblib + Pickle", "attrition_pipeline.joblib and .pkl"],
            ],
            widths=[4.2, 5.4, 7.0], font=9.5)

    R.h2("7.3 FEATURES USED FOR PREDICTION")
    R.para(
        "Seven input features are accepted from the user: age, gender, department, city, "
        "years of experience, monthly salary, and performance score. Inside the Pipeline "
        "they become 16 model columns – four standardised numeric columns "
        "(age, years_experience, monthly_salary, performance_score) and twelve one-hot "
        "columns (gender_Female, gender_Male, department_Finance, department_HR, "
        "department_IT, department_Marketing, department_Sales, city_Chicago, "
        "city_Houston, city_Los_Angeles, city_New_York, city_Phoenix). The same "
        "transformation is used during training and during prediction."
    )
    R.para(
        "For example, a 29-year-old employee is transformed to z = (29 − 40.92) / "
        "11.14 = −1.07, where 40.92 and 11.14 are the mean and standard deviation "
        "of age in the training data; similarly monthly salary 38000 becomes (38000 − "
        "52160.8) / 9570.87 = −1.48. The forest then sees only these numbers – "
        "it never sees the original text categories."
    )

    R.h2("7.4 EXECUTION FLOW OF THE APPLICATION")
    R.para(
        "The libraries are first installed with the command pip install -r "
        "requirements.txt. The execution then proceeds as follows:"
    )
    for b in [
        "Run python process_data.py to generate, clean, and visualise the Week 1 "
        "dataset.",
        "Run python process_week2.py to train and compare the supervised models.",
        "Run python process_week3.py to run clustering, PCA, cross-validation, and grid "
        "search.",
        "Run python train_model.py to build, tune, evaluate, and serialise the "
        "deployment Pipeline.",
        "Run uvicorn app:app --host 0.0.0.0 --port 8000 to start the web application.",
        "Open a browser and visit http://127.0.0.1:8000 (or /docs for the API "
        "documentation and /presentation for the slide deck).",
        "Fill in the employee form and click Predict to view the predicted status, the "
        "leave probability, and the risk band.",
    ]:
        R.bullet(b)

    # ============================================ CHAPTER 8 ================
    R.h1("8. TESTING, RESULTS AND EVALUATION")
    R.h2("8.1 EVALUATION METHODOLOGY")
    R.para(
        "The dataset was divided into 80% training and 20% testing data with a fixed "
        "random state (42), and the final model was evaluated on the unseen 160 test "
        "records (640 training records, 24.4% leavers overall). In addition to the "
        "hold-out split, every classifier was scored with stratified 5-fold "
        "cross-validation in which scaling happens inside the Pipeline, so no test fold "
        "information leaks into training. Hyperparameters were chosen with GridSearchCV "
        "on the F1 score of the training folds only, and the decision threshold was "
        "swept from 0.20 to 0.70 to expose the precision–recall trade-off. The "
        "complete application was then run on the Uvicorn server and tested by submitting "
        "sample employee profiles through the browser and through POST /predict. Fig 8.1 "
        "shows the ROC curves of the default and tuned Random Forest from the evaluation "
        "phase, and Fig 8.2 shows their confusion matrices."
    )
    R.image(W3 / "roc_curves.png", "Fig 8.1",
            "ROC curves of the default and tuned Random Forest models")
    R.image(W3 / "confusion_matrices.png", "Fig 8.2",
            "Confusion matrices — default versus tuned Random Forest")

    R.h2("8.2 MODEL PERFORMANCE COMPARISON")
    R.para(
        "Table 8.1 lists three scored employee profiles submitted to the API together "
        "with the probability, class, and risk band returned by the application. Table "
        "8.2 summarises the performance-related details of the deployed system."
    )
    R.table("Table 8.1", "Sample prediction results from the deployed API",
            ["Profile", "Age / Exp / Salary / Perf", "P(leave)", "Prediction", "Risk Band"],
            [
                ["Junior, low performance (Sales, Phoenix)", "24 / 1 / 28000 / 1",
                 "0.493", "No (stay)", "Medium"],
                ["UI default example (Sales, New York)", "29 / 3 / 38000 / 2",
                 "0.487", "No (stay)", "Medium"],
                ["Senior high performer (IT, Chicago)", "48 / 22 / 92000 / 5",
                 "0.127", "No (stay)", "Low"],
            ],
            widths=[5.4, 4.0, 2.2, 2.6, 2.4], font=9.5)
    R.para(
        "The three profiles move in the expected direction: the senior high performer "
        "scores 0.127 (Low risk), while the two junior profiles sit just below the 0.5 "
        "cut-off in the Medium band, where an HR lead would still want to look."
    )
    R.table("Table 8.2", "System performance metrics",
            ["Metric", "Result"],
            [
                ["Machine Learning Algorithm", "Random Forest Classifier inside a Scikit-learn Pipeline"],
                ["Dataset", "Employee HR dataset (800 rows, 24.4% leavers)"],
                ["Training / Test Split", "640 / 160 (80% / 20%), random_state 42"],
                ["Accuracy (hold-out)", "78.8%"],
                ["Precision (hold-out)", "66.7%"],
                ["Recall (hold-out)", "25.6%"],
                ["F1 (hold-out)", "37.0%"],
                ["ROC-AUC (hold-out)", "0.738"],
                ["Stay-always baseline accuracy", "≈ 75.6%"],
                ["Numeric scaling", "StandardScaler (inside Pipeline)"],
                ["Prediction speed", "Less than 1 second per request"],
                ["Model storage", "Joblib (.joblib, 6.93 MB) and Pickle (.pkl, 6.91 MB)"],
                ["Web framework", "FastAPI + Uvicorn"],
                ["Risk bands", "Low < 0.30 ≤ Medium < 0.55 ≤ High"],
            ],
            widths=[6.0, 10.6])
    R.para(
        "Table 8.3 reports the stratified 5-fold cross-validation results of the four "
        "classifiers from the evaluation phase (mean ± standard deviation)."
    )
    R.table("Table 8.3", "Stratified 5-fold cross-validation results (mean ± sd)",
            ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
            [
                ["Logistic Regression", "77.6 ± 2.5", "66.0 ± 7.8",
                 "47.8 ± 5.9", "54.8 ± 3.6", "0.802 ± 0.029"],
                ["Decision Tree", "76.8 ± 1.8", "63.0 ± 5.3",
                 "45.4 ± 6.1", "52.5 ± 5.1", "0.763 ± 0.033"],
                ["Random Forest", "76.9 ± 3.2", "63.7 ± 10.0",
                 "48.8 ± 5.3", "54.7 ± 4.4", "0.796 ± 0.032"],
                ["K-Nearest Neighbors", "69.7 ± 3.5", "44.9 ± 12.3",
                 "22.9 ± 5.9", "30.1 ± 7.3", "0.683 ± 0.025"],
            ],
            widths=[4.4, 2.5, 2.5, 2.4, 2.4, 2.4], font=9.5)
    R.para(
        "Table 8.4 compares the proposed system with the other approaches considered "
        "during the literature survey."
    )
    R.table("Table 8.4", "Comparison of employee attrition prediction approaches",
            ["Approach", "Technology Used", "Limitation"],
            [
                ["Manual HR Inspection", "Human expert",
                 "Time-consuming, subjective, prone to error, no early warning"],
                ["Spreadsheet Dashboards", "Excel / BI reports",
                 "Describe the past; cannot predict who will leave next"],
                ["Logistic Regression", "Scikit-learn",
                 "Assumes a linear boundary; misses non-linear interactions"],
                ["K-Nearest Neighbors", "Scikit-learn",
                 "Slow prediction and sensitive to unscaled features"],
                ["Deep Learning (MLP)", "TensorFlow / PyTorch",
                 "Needs large data and GPU resources; hard to explain to HR"],
                ["Proposed System", "Random Forest + Pipeline + FastAPI",
                 "Lightweight, explainable by feature importance, web-based, with risk "
                 "bands and threshold control"],
            ],
            widths=[3.8, 4.4, 8.4], font=9.5)

    R.h2("8.3 CONFUSION MATRIX ANALYSIS")
    R.para(
        "A confusion matrix shows how many employees who stayed were correctly kept, how "
        "many leavers were correctly caught, and where the model was wrong. For the "
        "deployed model the hold-out matrix is TN = 116, FP = 5, FN = 29, TP = 10:"
    )
    for b in [
        "Precision = TP / (TP + FP) = 10 / 15 = 66.7% – when the model warns about "
        "an employee, it is right two times out of three.",
        "Recall = TP / (TP + FN) = 10 / 39 = 25.6% – at the default 0.5 cut-off the "
        "model catches about one in four actual leavers.",
        "F1 = 2 × precision × recall / (precision + recall) = 37.0%.",
        "Accuracy = (116 + 10) / 160 = 78.8%, only slightly above the ≈ 75.6% a "
        "stay-always dummy would score – which is why accuracy alone was not used "
        "to claim success.",
    ]:
        R.bullet(b)
    R.para(
        "The 29 false negatives are the important number: they are leavers the model "
        "missed at the 0.5 cut-off. This is treated as a product decision rather than "
        "hidden: lowering the cut-off to 0.30 raises recall to 56.4% (precision 43.1%), "
        "and the API therefore also returns a risk band so the HR lead can choose how "
        "conservative to be. In the evaluation phase the default and tuned Random Forest "
        "matrices (95/8/23/18 versus 94/9/23/18, Fig 8.2) confirmed that tuning moved "
        "ROC-AUC from 0.812 to 0.816 while F1 stayed essentially flat (53.7% → 52.9%) – "
        "an honest result showing that the grid was flat, not that tuning always wins."
    )

    R.h2("8.4 FEATURE IMPORTANCE ANALYSIS")
    R.para(
        "The deployed forest reports which of the 16 model columns drove its decisions "
        "(Fig 8.3). Four numerical features dominate: monthly_salary (0.253), age "
        "(0.176), years_experience (0.164), and performance_score (0.155). The one-hot "
        "columns contribute far less individually (city_Houston 0.024, gender_Male 0.023, "
        "department_Finance 0.022, department_IT 0.022), which is expected because each "
        "category occupies only a narrow slice of the data. The interpretation is "
        "business-sensible: pay, tenure, and performance – not city or gender – "
        "dominate attrition risk in this dataset, and the near-equal weight of the "
        "demographic dummies is a useful fairness check."
    )
    R.image(W4 / "feature_importance.png", "Fig 8.3",
            "Feature importances of the deployed Random Forest model")

    R.h2("8.5 OVERALL PERFORMANCE ANALYSIS AND DISCUSSION")
    R.para(
        "The deployed model's accuracy of 78.8% must be read next to the ≈ 75.6% "
        "stay-always baseline: the real value of the system is not raw accuracy but the "
        "ranked probability it produces for every employee. Precision of 66.7% means "
        "warnings are usually worth investigating, while recall of 25.6% at the default "
        "cut-off is deliberately surfaced instead of hidden: the threshold table and the "
        "Low/Medium/High bands (0.30 / 0.55, Fig 8.4) are what the API exposes so an HR "
        "lead can trade false alarms for caught leavers without retraining the model."
    )
    R.image(W4 / "threshold_sweep.png", "Fig 8.4",
            "Precision, recall, and F1 versus the decision threshold")
    R.para(
        "The unsupervised half of the internship supports the same story. On the "
        "720-row evaluation dataset, K-Means inertia fell by 508 points from k = 2 to "
        "k = 3 and by only 150 points from k = 3 to k = 4 (the elbow), silhouette "
        "peaked at k = 2 (0.483) with k = 3 a close second (0.472), and k = 3 was chosen "
        "because it separates the early-career, mid-career, and senior personas that HR "
        "can actually act on. PCA kept 98.3% of the variance in two components because "
        "age, tenure, and pay are collinear, and the clustering recovered the hidden "
        "career-stage segments for 94.3% of rows (Fig 8.5). A class_weight='balanced' "
        "refit in the evaluation phase pushed recall to 80.5% with F1 64.7%, confirming "
        "that the decision threshold – not another grid search – is the "
        "strongest lever for catching leavers."
    )
    R.image(W3 / "kmeans_pca_scatter.png", "Fig 8.5",
            "K-Means employee segments projected by PCA")

    R.h2("8.6 LIMITATIONS AND VALIDITY OF THE RESULTS")
    R.para(
        "The results represent the performance of the system on the experimental dataset "
        "and on the sample profiles tested through the web interface. The dataset is a "
        "realistic simulation of HR records rather than live company data, so the model "
        "must be retrained and re-validated on real organisational data before any "
        "workplace use. Table 8.5 lists the main limitations and the suggested "
        "improvements."
    )
    R.table("Table 8.5", "Limitations and suggested improvements",
            ["Current Limitation", "Suggested Improvement"],
            [
                ["Recall at the 0.5 cut-off is only 25.6%",
                 "Expose threshold selection to HR users and add calibrated probabilities"],
                ["Trained on a simulated employee dataset",
                 "Retrain on real, anonymised HR data with proper consent"],
                ["Global feature importance only",
                 "Add SHAP / LIME explanations for individual predictions"],
                ["No handling of feature drift over time",
                 "Schedule periodic retraining and monitor metrics in production"],
                ["Web application runs locally",
                 "Deploy on cloud platforms such as AWS, Azure, or Google Cloud"],
                ["Four models compared, no boosting methods",
                 "Try XGBoost / LightGBM and stacking ensembles"],
                ["No integration with existing HR systems",
                 "Connect to HRIS / employee databases through secure APIs"],
            ],
            widths=[7.6, 9.0], font=9.5)

    # ============================================ CHAPTER 9 ================
    R.h1("9. TEAM CONTRIBUTIONS AND COLLABORATION")
    R.h2("9.1 TEAM COMPOSITION")
    R.para(
        "The project was carried out as an individual project by one student of the "
        "Department of Artificial Intelligence & Machine Learning under the guidance of "
        "M. Ruthumma. Table 9.1 lists the student and the areas of contribution. Testing, "
        "documentation, and the review presentation were also part of the individual "
        "work."
    )
    R.table("Table 9.1", "Team member and contributions",
            ["S. No.", "Roll Number", "Team Member Name", "Role and Contribution"],
            [
                ["1", ROLL, NAME,
                 " Overall project coordination and weekly planning; dataset generation, "
                 "cleaning, and EDA (process_data.py); training and comparison of the "
                 "supervised models (process_week2.py); clustering, PCA, cross-validation, "
                 "and grid search (process_week3.py); deployment Pipeline training and "
                 "Joblib/Pickle serialisation (train_model.py); FastAPI service and HR "
                 "web interface (app.py); documentation, figures, and the final report."],
            ],
            widths=[1.4, 3.0, 4.4, 7.8], font=9.5)

    R.h2("9.2 WORKING APPROACH AND COLLABORATION")
    R.para(
        "The work was planned in twelve weekly sprints matching Table 4.2: dataset "
        "preprocessing, supervised modelling, unsupervised learning and evaluation, and "
        "deployment. Progress was discussed regularly with the faculty guide, each week's "
        "deliverables were reviewed before the next phase began, and the individual "
        "modules were integrated into one application at the end of Phase 4. All code, "
        "charts, and reports were maintained in the project GitHub repository so that "
        "every version of the work is traceable."
    )

    R.h2("9.3 BENEFITS OF THE STRUCTURED APPROACH")
    for b in [
        "Weekly deliverables kept the twelve-week schedule on track and made progress "
        "visible to the guide.",
        "Review of code, results, and documentation every week improved the quality and "
        "correctness of the final project.",
        "Owning every module end-to-end built depth in preprocessing, modelling, "
        "evaluation, and deployment rather than a narrow slice of the project.",
        "Working to a fixed schedule improved communication, time management, and "
        "problem-solving skills.",
    ]:
        R.bullet(b)

    # ============================================ CHAPTER 10 ===============
    R.h1("10. INDIVIDUAL INTERNSHIP EXPERIENCE AND LEARNING OUTCOMES")
    R.h2("10.1 INTERNSHIP EXPERIENCE")
    R.para(
        f"The {PROGRAMME} gave me my first end-to-end experience of a Machine Learning "
        "project over an extended, structured period. I moved from learning individual "
        "concepts in Python to combining them into a working system – from "
        "preparing an employee dataset and training models to delivering it through a web "
        "interface that an HR team can use. Working on a problem from the human-resources "
        "domain showed me how Machine Learning can address real organisational and "
        "economic needs, and the twelve-week format let me go deeper into evaluation and "
        "deployment than a shorter internship would have allowed."
    )
    R.h2("10.2 LEARNING OUTCOMES")
    for b in [
        "Applied Python, pandas, and NumPy to load, clean, encode, and normalise "
        "employee records.",
        "Trained and compared Logistic Regression, Decision Tree, Random Forest, and KNN "
        "with Scikit-learn and understood how an ensemble of decision trees reduces "
        "overfitting.",
        "Used K-Means, hierarchical clustering, and PCA to segment employees and "
        "visualise them in two dimensions.",
        "Evaluated models with confusion matrices, precision/recall/F1/ROC-AUC, "
        "stratified 5-fold cross-validation, GridSearchCV, and threshold sweeps.",
        "Saved and reused a trained model with Joblib and Pickle, and wrapped "
        "preprocessing and the model into one Pipeline.",
        "Built a FastAPI web application with validation, a browser form, risk bands, "
        "and interactive API documentation.",
        "Improved documentation, version-control, and presentation skills through weekly "
        "deliverables.",
    ]:
        R.bullet(b)
    R.h2("10.3 CHALLENGES FACED")
    R.para(
        "The main challenges were making sure that training and prediction use exactly "
        "the same preprocessing pipeline, handling the class imbalance of the attrition "
        "label honestly instead of over-claiming accuracy, and designing an interface "
        "simple enough for non-technical users. These were addressed by moving scaling "
        "and encoding inside a single Scikit-learn Pipeline, by reporting the "
        "stay-always baseline next to every metric and exposing thresholds and risk bands "
        "in the UI, and by organising the application into small, clearly named modules."
    )
    R.h2("10.4 RELEVANCE TO CAREER GOALS")
    R.para(
        "The internship strengthened my foundation in Artificial Intelligence and Machine "
        "Learning and gave me a project that demonstrates both technical and practical "
        "skills – data preparation, modelling, honest evaluation, and deployment. "
        "It has motivated me to continue learning advanced topics such as gradient "
        "boosting, model explainability, dashboarding, and cloud deployment, and to "
        "pursue opportunities in data science and machine learning engineering."
    )

    # ============================================ CHAPTER 11 ===============
    R.h1("11. CONCLUSION AND FUTURE SCOPE")
    R.h2("11.1 CONCLUSION")
    R.para(
        f"The {TITLE} was successfully designed and developed using Python, pandas, "
        "Scikit-learn, FastAPI, Joblib, HTML, and CSS. The system follows a modular "
        "architecture consisting of data preprocessing (process_data.py), supervised "
        "modelling (process_week2.py), unsupervised learning and evaluation "
        "(process_week3.py), pipeline training (train_model.py), and the FastAPI web "
        "application (app.py), which makes it easy to understand, maintain, and upgrade."
    )
    R.para(
        "The Random Forest Pipeline was trained on an employee HR dataset of 800 records "
        "with 24.4% leavers and evaluated on a held-out test set, achieving 78.8% "
        "accuracy, 66.7% precision, 25.6% recall, 37.0% F1, and 0.738 ROC-AUC, with the "
        "precision–recall trade-off exposed through decision thresholds and Low / "
        "Medium / High risk bands. The project demonstrates how Machine Learning "
        "techniques can assist HR teams in identifying attrition risk early, reduce "
        "manual effort, and enable timely retention decisions. The twelve-week internship "
        "gave me valuable practical exposure to the complete Machine Learning life cycle "
        "and to disciplined, documented project development."
    )
    R.h2("11.2 FUTURE SCOPE")
    for b in [
        "Gradient Boosting Models: replace or ensemble the Random Forest with XGBoost, "
        "LightGBM, or stacking to improve F1 and recall.",
        "Model Explainability: add SHAP or LIME so every risk score can be explained to "
        "the employee and the manager.",
        "Real HR Data: retrain the system on anonymised organisational data with proper "
        "consent and privacy safeguards.",
        "Interactive Dashboards: build Power BI / Tableau dashboards for attrition trends "
        "by department, tenure, and salary band.",
        "Cloud Deployment: deploy the FastAPI service on AWS, Microsoft Azure, or Google "
        "Cloud for organisation-wide accessibility.",
        "HRIS Integration: connect the model to existing HR systems so scores update "
        "automatically as records change.",
        "Calibrated Probabilities: apply probability calibration and cost-sensitive "
        "learning so the risk band reflects the true cost of a missed leaver.",
        "Retention Recommendation Engine: suggest concrete retention actions "
        "(compensation review, engagement programmes) for each high-risk profile.",
        "Mobile Access: provide a lightweight mobile interface for managers on the go.",
    ]:
        R.bullet(b)

    # ============================================ CHAPTER 12 ===============
    R.h1("12. REFERENCES")
    R.para(
        "The following references were used during the development of the project and "
        "the preparation of this report:"
    )
    refs = [
        "Scikit-learn Developers, Scikit-learn Documentation, 2024. Available: "
        "https://scikit-learn.org/",
        "pandas Developers, pandas Documentation, 2024. Available: "
        "https://pandas.pydata.org/docs/",
        "NumPy Developers, NumPy Documentation, 2024. Available: https://numpy.org/doc/",
        "FastAPI Documentation, FastAPI Web Framework, 2024. Available: "
        "https://fastapi.tiangolo.com/",
        "Uvicorn Documentation, ASGI Server, 2024. Available: https://www.uvicorn.org/",
        "Joblib Documentation, Joblib: Running Python Functions as Pipeline Jobs, 2024. "
        "Available: https://joblib.readthedocs.io/",
        "Matplotlib Developers, Matplotlib Documentation, 2024. Available: "
        "https://matplotlib.org/stable/",
        "Seaborn Developers, Seaborn Documentation, 2024. Available: "
        "https://seaborn.pydata.org/",
        "IBM, HR Analytics Employee Attrition & Performance Dataset, Kaggle, 2024. "
        "Available: https://www.kaggle.com/datasets/pavansubhasht/"
        "ibm-hr-analytics-attrition-dataset",
        "L. Breiman, “Random Forests,” Machine Learning, vol. 45, no. 1, "
        "pp. 5–32, 2001.",
        "F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” "
        "Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "Python Software Foundation, Python Documentation, 2024. Available: "
        "https://docs.python.org/",
        "Pydantic Documentation, Data Validation Using Python Type Annotations, 2024. "
        "Available: https://docs.pydantic.dev/",
        f"{PROGRAMME}, {COURSE} – Internship Course Material, 2026.",
    ]
    for i, r in enumerate(refs, 1):
        R.para(f"[{i}] {r}", align=WD_ALIGN_PARAGRAPH.LEFT, after=6)

    path = R.save()
    print("saved:", path)
    print("toc entries collected:", len(R.toc_entries))
    return path


if __name__ == "__main__":
    build()
