"""
build_second_revision_docx.py — Builds PLOS ONE Submission-Ready Manuscript DOCX
===============================================================================
Strictly follows PLOS ONE official manuscript formatting and reporting guidelines:
  1. Title Page: Sentence-case full title (no period), short title <= 100 chars,
     authors with superscript affiliation indices (Rifat Miah^1*, Shaharia Jahan^1,
     ASM Shihavuddin^2), Department/Institution/City/Country only (no degrees, job
     titles, or postal codes), corresponding author email marked with *.
  2. Abstract: Unstructured single paragraph, strictly <= 300 words, zero citations,
     all abbreviations defined on first use.
  3. Main Body Structure (Sentence Case Headings):
     - Introduction (with theoretical background Heading 2 subsections)
     - Materials and methods (starting with Ethics statement)
     - Results
     - Discussion (including Study limitations)
     - Conclusions
  4. Vancouver Citations & References: Strict sequential first-appearance order
     [1]-[69], brackets before punctuation, en-dash for ranges.
  5. Figures, Tables & Supporting Information:
     - No embedded images; bold title + plain legend immediately after first citation.
     - Editable Word tables immediately after first citation, bold title above,
       concise footnotes below, formatted to fit cleanly within 6.5 in text width.
     - Supporting information placed AFTER References (matching S1_Supporting_Information.docx).
  6. Back Matter & Submission Checklist:
     - Acknowledgments (no funding information).
     - Separate "PLOS ONE Editorial Manager submission checklist" at the end with
       Data Availability Statement, Funding Statement (no external funding),
       Competing Interests Statement, CRediT Author Contributions, Word export
       formatting verification, and summary of author portal placeholders.
  7. Word Formatting: Times New Roman 12 pt body text, double-spaced (2.0),
     continuous line numbering enabled in section properties.
"""

import os
import re
import sys
import shutil
import tempfile
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omml_math import build_equation_omml, add_rich_math_runs

os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TABLES_DIR = os.path.join(ROOT_DIR, "FINAL_TABLES")
MANUSCRIPT_DIR = os.path.join(ROOT_DIR, "manuscript")
PARENT_DIR = os.path.abspath(os.path.join(ROOT_DIR, ".."))
PROF_DIR = os.path.join(PARENT_DIR, "Final_Paper_For_Professor")
os.makedirs(PROF_DIR, exist_ok=True)


def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=80, bottom=80, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def enable_continuous_line_numbers(section):
    sectPr = section._sectPr
    for child in list(sectPr):
        if child.tag.endswith("lnNumType"):
            sectPr.remove(child)
    sectPr.append(parse_xml(f'<w:lnNumType {nsdecls("w")} w:countBy="1" w:restart="continuous"/>'))


def add_heading_1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 2.0
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Arial"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    return p


def add_heading_2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 2.0
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Arial"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    return p


def add_body_p(doc, text, space_after=6, italic=False, double_space=True):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 2.0 if double_space else 1.15
    add_rich_math_runs(
        p, text, font_name="Times New Roman", font_size=12.0,
        italic=italic, color_rgb=RGBColor(0x00, 0x00, 0x00),
    )
    return p


def add_figure_caption_p(doc, fig_title, fig_legend):
    """PLOS ONE format: Bold 'Fig X. Title.' followed by plain legend."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 2.0
    add_rich_math_runs(
        p, fig_title.strip() + " ", font_name="Times New Roman", font_size=12.0,
        bold=True, color_rgb=RGBColor(0x00, 0x00, 0x00),
    )
    add_rich_math_runs(
        p, fig_legend.strip(), font_name="Times New Roman", font_size=12.0,
        bold=False, color_rgb=RGBColor(0x00, 0x00, 0x00),
    )
    return p


def add_bullet_p(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 2.0
    if bold_prefix:
        add_rich_math_runs(
            p, bold_prefix, font_name="Times New Roman", font_size=12.0,
            bold=True, color_rgb=RGBColor(0x00, 0x00, 0x00),
        )
    add_rich_math_runs(
        p, text, font_name="Times New Roman", font_size=12.0,
        color_rgb=RGBColor(0x00, 0x00, 0x00),
    )
    return p


def add_equation_p(doc, eq_label, eq_math):
    """Insert a genuine Microsoft Word OMML (<m:oMath>) display equation centered with right-aligned number."""
    eq_num = int(re.search(r"(\d+)", eq_label).group(1))
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.tab_stops.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(6.50), WD_TAB_ALIGNMENT.RIGHT)

    p.add_run("\t")
    p._element.append(build_equation_omml(eq_num))
    r_num = p.add_run(f"\t({eq_num})")
    r_num.font.name = "Times New Roman"
    r_num.font.size = Pt(11.5)
    r_num.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    return p


def insert_styled_table(doc, table_num, title, headers, rows_data, col_widths=None, footnote=None):
    p_tbl_lbl = doc.add_paragraph()
    p_tbl_lbl.paragraph_format.space_before = Pt(10)
    p_tbl_lbl.paragraph_format.space_after = Pt(3)
    p_tbl_lbl.paragraph_format.line_spacing = 1.5
    p_tbl_lbl.paragraph_format.keep_with_next = True
    r_t = p_tbl_lbl.add_run(f"Table {table_num}. {title}")
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(11.5)
    r_t.font.bold = True
    r_t.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    table = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="1B365D"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1B365D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:insideV w:val="none"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

    hdr_row = table.rows[0]
    hdr_row._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        set_cell_background(cell, "1B365D")
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.1
        add_rich_math_runs(
            p, str(h_text), font_name="Arial", font_size=8.5,
            bold=True, color_rgb=RGBColor(0xFF, 0xFF, 0xFF),
        )

    for r_idx, row_vals in enumerate(rows_data):
        row = table.rows[r_idx + 1]
        bg = "F8FAFC" if (r_idx % 2 == 1) else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            set_cell_background(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.1
            val_str = str(val) if val is not None else ""
            if c_idx > 0 and any(ch.isdigit() for ch in val_str) and not any(
                w in val_str.lower()
                for w in ["basin", "usgs", "foen", "bwdb", "ana", "practically", "indeterminate", "significant", "essential", "statistically", "equivalent"]
            ):
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_rich_math_runs(p, val_str, font_name="Times New Roman", font_size=8.5)

    if col_widths and len(col_widths) == len(headers):
        for row in table.rows:
            for c_idx, w in enumerate(col_widths):
                row.cells[c_idx].width = Inches(w)

    if footnote:
        p_fn = doc.add_paragraph()
        p_fn.paragraph_format.space_before = Pt(3)
        p_fn.paragraph_format.space_after = Pt(10)
        p_fn.paragraph_format.line_spacing = 1.35
        add_rich_math_runs(
            p_fn, footnote, font_name="Times New Roman", font_size=10.0,
            italic=True, color_rgb=RGBColor(0x33, 0x41, 0x55),
        )
    else:
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_before = Pt(2)
        p_sp.paragraph_format.space_after = Pt(6)


def build_revised_docx():
    print("\n>>> Building PLOS ONE Submission-Ready Manuscript DOCX...")
    doc = docx.Document()

    # 1. Page Setup: 1-inch margins, continuous line numbers
    for s in doc.sections:
        s.top_margin = Inches(1.0)
        s.bottom_margin = Inches(1.0)
        s.left_margin = Inches(1.0)
        s.right_margin = Inches(1.0)
        enable_continuous_line_numbers(s)

        hdr = s.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_hdr = hdr.add_run("HydroRAG hydrological forecasting evaluation")
        r_hdr.font.name = "Times New Roman"
        r_hdr.font.size = Pt(9.5)
        r_hdr.font.italic = True
        r_hdr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # ═══════════════════════════════════════════════════════════════════════════
    # TITLE PAGE (PLOS ONE Rule 1)
    # ═══════════════════════════════════════════════════════════════════════════
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(10)
    p_title.paragraph_format.line_spacing = 1.5
    full_title = (
        "HydroRAG: Evaluating retrieval-augmented multimodal deep learning, "
        "physics-inspired regularization, and conformal uncertainty for river stage "
        "forecasting across heterogeneous catchments"
    )
    r_t = p_title.add_run(full_title)
    r_t.font.name = "Arial"
    r_t.font.size = Pt(16)
    r_t.font.bold = True
    r_t.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    short_title = "HydroRAG hydrological forecasting evaluation"
    assert len(short_title) <= 100, f"Short title too long: {len(short_title)}"
    p_st = doc.add_paragraph()
    p_st.paragraph_format.space_after = Pt(12)
    p_st.paragraph_format.line_spacing = 2.0
    r_st_lbl = p_st.add_run("Short title: ")
    r_st_lbl.font.name = "Times New Roman"
    r_st_lbl.font.size = Pt(12)
    r_st_lbl.font.bold = True
    r_st_val = p_st.add_run(short_title)
    r_st_val.font.name = "Times New Roman"
    r_st_val.font.size = Pt(12)

    # Authors with superscript affiliation indices (no degrees, no titles)
    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(8)
    p_auth.paragraph_format.line_spacing = 2.0
    authors_spec = [
        ("Rifat Miah", "1*"),
        (", ", None),
        ("Shaharia Jahan", "1"),
        (", ", None),
        ("ASM Shihavuddin", "2"),
    ]
    for name_part, sup_part in authors_spec:
        rn = p_auth.add_run(name_part)
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(12)
        rn.font.bold = sup_part is not None
        if sup_part:
            rs = p_auth.add_run(sup_part)
            rs.font.name = "Times New Roman"
            rs.font.size = Pt(12)
            rs.font.superscript = True

    # Affiliations: Department, Institution, City, Country ONLY
    p_aff1 = doc.add_paragraph()
    p_aff1.paragraph_format.space_after = Pt(2)
    p_aff1.paragraph_format.line_spacing = 2.0
    rs1 = p_aff1.add_run("1 ")
    rs1.font.name = "Times New Roman"
    rs1.font.size = Pt(11.5)
    rs1.font.superscript = True
    ra1 = p_aff1.add_run("Department of Computer Science and Engineering, Presidency University, Dhaka, Bangladesh")
    ra1.font.name = "Times New Roman"
    ra1.font.size = Pt(11.5)

    p_aff2 = doc.add_paragraph()
    p_aff2.paragraph_format.space_after = Pt(8)
    p_aff2.paragraph_format.line_spacing = 2.0
    rs2 = p_aff2.add_run("2 ")
    rs2.font.name = "Times New Roman"
    rs2.font.size = Pt(11.5)
    rs2.font.superscript = True
    ra2 = p_aff2.add_run("Department of Electrical and Electronic Engineering, University of Liberal Arts Bangladesh, Dhaka, Bangladesh")
    ra2.font.name = "Times New Roman"
    ra2.font.size = Pt(11.5)

    # Corresponding author line
    p_corr = doc.add_paragraph()
    p_corr.paragraph_format.space_after = Pt(12)
    p_corr.paragraph_format.line_spacing = 2.0
    r_c = p_corr.add_run("* Corresponding author\nE-mail: rifatmiah1992003@gmail.com (RM)")
    r_c.font.name = "Times New Roman"
    r_c.font.size = Pt(11.5)

    doc.add_page_break()

    # ═══════════════════════════════════════════════════════════════════════════
    # ABSTRACT (PLOS ONE Rule 2: <= 300 words, single paragraph, no citations)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Abstract")
    revised_abstract = (
        "Operational river stage forecasting across transboundary basins requires balancing empirical accuracy, "
        "physical plausibility, and certified uncertainty quantification. While neural networks model non-linear "
        "hydrology, conventional sequence predictors omit disaster intelligence and produce uncalibrated crest "
        "intervals. Here, we present HydroRAG, a retrieval-augmented multimodal framework coupling 36 "
        "hydro-meteorological features with causal disaster bulletins via hybrid Okapi BM25 and dense semantic "
        "fusion (λ_r=0.40), Cross-Modal Temporal Attention Fusion (CM-TAF), and split conformal prediction. "
        "Evaluation across five semi-synthetic international stage benchmarks (Ohio, Colorado, Upper Rhine, "
        "Brahmaputra, Paraná; N=25 runs/model) under a four-way zero-leakage chronological partition alongside "
        "authentic United States Geological Survey (USGS) streamflow validation exposes key operational trade-offs. "
        "L2-regularized Ridge regression achieves superior master-benchmark point skill (Nash–Sutcliffe Efficiency "
        "[NSE]=0.967±0.031; Root Mean Squared Error [RMSE]=0.054±0.011 m) over HydroRAG (NSE=0.957±0.027; "
        "RMSE=0.080±0.056 m) and lag-1 persistence (NSE=0.918±0.058). In controlled blending experiments, "
        "tree models command 70% of blending weight, while a matched numerical Long Short-Term Memory (LSTM) "
        "ensemble achieves equivalent skill (NSE=0.9436 vs. 0.9408). Ablations confirm auxiliary precipitation "
        "loss and continuity damping yield negligible test accuracy change (unrounded ΔNSE=−0.0001), with zero "
        "damper activations because tributary routing delays cause downstream stages to recede on 26.7% of heavy "
        "storm days. Cross-modal attention collapses onto earliest lookback index t−29 (A_0=89.20%). Crucially, "
        "fixed split conformal prediction undercovers flood crests (71.43% in Paraná; 67.98% for LSTM), whereas "
        "online Adaptive Conformal Inference (ACI) tracks regime shifts, restoring nominal coverage "
        "(90.09%±0.10% at 90%; 95.05%±0.15% at 95%) with 38.0% narrower intervals. Executed on a Ryzen 7 PRO "
        "5850U central processing unit, the warning cycle takes 0.959 ms (telemetry network delay: 250–1,500 ms), "
        "generating five-language bulletins in 0.084 ms. HydroRAG provides a transparent, calibrated operational "
        "disaster-warning architecture."
    )
    abs_wc = len(revised_abstract.split())
    print(f"  Abstract word count: {abs_wc} words")
    assert 200 <= abs_wc <= 300, f"Abstract word count out of bounds: {abs_wc}"
    add_body_p(doc, revised_abstract, space_after=10)

    # ═══════════════════════════════════════════════════════════════════════════
    # HEADING 1: Introduction (PLOS ONE Rule 3 & Rule 4 strict citation order)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Introduction")
    add_body_p(doc, (
        "Flooding represents one of the most destructive natural hazards globally, accounting for substantial "
        "socioeconomic losses and human displacement across both developed and developing river basins. According "
        "to the Emergency Events Database (EM-DAT), 164 flood disasters in 2023 inflicted an estimated US$20.4 "
        "billion in reported economic losses and affected 32.4 million people worldwide [1], underscoring "
        "intensifying hydrometeorological hazards documented globally by the World Meteorological Organization [2]. "
        "Advancing global flood prediction in ungauged watersheds [3], operational reanalysis pipelines such as "
        "GloFAS-ERA5 [4, 5], and compound weather and climate hazard events [6] has heightened the urgency of "
        "data-driven flood early warning systems benchmarked rigorously against conceptual baselines [7]. "
        "Effective operational early warning requires river stage forecasts at actionable 24-hour lead times that "
        "combine accurate point estimates with certified uncertainty intervals and physically consistent behavior "
        "during hydrological extremes."
    ))
    add_body_p(doc, (
        "Operational streamflow and river stage forecasting historically relies on physically based hydrodynamic "
        "models numerically solving the Saint-Venant shallow water equations [8] alongside data-driven machine "
        "learning approaches. While physically rigorous, distributed hydrodynamic calibration across data-sparse "
        "international basins is frequently constrained by high computational latency, extensive bathymetric data "
        "requirements, and parameter equifinality [9]. Shared across 153 countries with an average of only 58% "
        "of basin area covered by operational cooperation agreements [10], international river basins encompass "
        "45.3% of the Earth's land surface excluding Antarctica [11], making cross-border parameter exchange "
        "politically or logistically restricted during rapid emergency response."
    ))

    add_heading_2(doc, "Sequence modeling and machine learning in hydrology")
    add_body_p(doc, (
        "Data-driven hydrological modeling has progressed from localized regression to deep learning and ensemble "
        "machine learning paradigms across water resources sciences [12–14]. Building on Long Short-Term Memory "
        "(LSTM) sequence networks [15] adapted for catchment rainfall–runoff simulation [16], recurrent hidden "
        "states internalize dynamic catchment memory such as soil moisture deficits and snowpack accumulation "
        "across large-sample benchmarks including CAMELS [17] and Entity-Aware LSTMs [18]. Subsequent studies "
        "developed multi-timescale LSTMs [19], operational streamflow post-processing [20], continental flood "
        "forecasting systems [21], classification-enhanced river water-level predictors [22], and community "
        "datasets such as Caravan [23]. Temporal Transformers and self-attention architectures have similarly "
        "been explored for long-sequence hydrological and multivariate forecasting [24–26]."
    ))

    add_heading_2(doc, "Physics-informed machine learning in water resources")
    add_body_p(doc, (
        "Physics-informed and physics-guided neural networks integrate governing differential constraints or "
        "empirical conservation laws into optimization objectives [27–29]. Evaluating the physical realism of "
        "deep learning hydrologic projections under climate change [30] and enforcing mass conservation closures "
        "such as MC-LSTM [31] stabilizes extrapolation. Because strict mass conservation demands closed "
        "watershed water-balance accounting that is rarely attainable across transboundary gauges, blending "
        "process understanding with flexible deep learning regularizers [32] motivates soft penalties that "
        "discourage unphysical behavior without imposing brittle constraints."
    ))

    add_heading_2(doc, "Retrieval-augmented multimodal situational intelligence")
    add_body_p(doc, (
        "Despite strong point-forecasting skill, purely numerical sequence models remain vulnerable to sensor "
        "communication outages during extreme storms and omit unstructured qualitative operational context. "
        "Retrieval-Augmented Generation (RAG) integrates parametric neural models with non-parametric text "
        "retrieval from external corpora [33, 34]. Recent environmental and multivariate forecasting studies "
        "have explored large language model reprogramming for time series [35], vision-language fine-tuning "
        "for flood depth estimation [36], multimodal time-series fusion [37], and automated processing of "
        "emergency disaster reports [38]. In river stage forecasting, official disaster bulletins issued by "
        "humanitarian and hydrometric agencies capture dam gate operations, levee breaches, and upstream surges "
        "invisible to point gauges."
    ))

    add_heading_2(doc, "Conformal prediction and uncertainty quantification in hydrology")
    add_body_p(doc, (
        "Distribution-free uncertainty quantification via conformal prediction establishes finite-sample coverage "
        "guarantees without Gaussian or parametric error assumptions [39, 40]. Although conformalized quantile "
        "regression [41] and the Jackknife+ [42] guarantee coverage under exchangeability, hydrometeorological "
        "series exhibit seasonal non-stationarity and flood regime shifts requiring conformal calibration beyond "
        "exchangeability [43] alongside data-centric hydrologic uncertainty analysis [44]. Adaptive Conformal "
        "Inference (ACI) dynamically adjusts non-coverage levels online in response to observed errors under "
        "arbitrary distribution shifts [45, 46]."
    ))
    add_body_p(doc, (
        "To synthesize and critically audit these paradigms, this study develops and evaluates HydroRAG, a "
        "retrieval-augmented multimodal deep learning and conformal uncertainty framework for 24-hour-ahead "
        "river stage forecasting (Fig 1). Rather than assuming uniform neural superiority, we conduct a "
        "transparent negative-finding audit comparing HydroRAG against 14 linear, tree-based, kernel, and "
        "recurrent baselines across five international catchments and two authentic USGS gauges (Table 1)."
    ))

    add_figure_caption_p(
        doc,
        "Fig 1. HydroRAG dual-stream retrieval-augmented architecture overview.",
        "Schematic of the HydroRAG operational forecasting pipeline showing the 36-feature numerical telemetry "
        "BiLSTM encoder, causal Okapi BM25 and dense semantic text retriever (λ_r = 0.40), Cross-Modal Temporal "
        "Attention Fusion (CM-TAF), physics-inspired multi-objective training loss, multi-model convex blending "
        "ensemble, online Adaptive Conformal Inference (ACI) bounds, and five-language emergency bulletin output."
    )

    t1_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_1_Literature_Taxonomy.csv"))
    insert_styled_table(
        doc,
        table_num=1,
        title="Systematic literature taxonomy of hydrological forecasting paradigms.",
        headers=t1_df.columns.tolist(),
        rows_data=t1_df.values.tolist(),
        col_widths=[1.05, 1.05, 0.85, 1.15, 1.20, 1.20],
        footnote="Abbreviations: CM-TAF, Cross-Modal Temporal Attention Fusion; ACI, Adaptive Conformal Inference; RAG, Retrieval-Augmented Generation; LSTM, Long Short-Term Memory."
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # HEADING 1: Materials and methods (PLOS ONE Rule 3)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Materials and methods")

    add_heading_2(doc, "Ethics statement")
    add_body_p(doc, (
        "This computational study exclusively analyzed secondary, publicly available meteorological reanalysis "
        "products, historical hydrological telemetry records, and published institutional disaster bulletins. No "
        "human participants, clinical records, vertebrate animals, or restricted field experiments were involved; "
        "accordingly, institutional ethics committee review and informed consent were not applicable."
    ))

    add_heading_2(doc, "Study catchments and data provenance")
    add_body_p(doc, (
        "We evaluated forecasting skill across five heterogeneous international river basins spanning four "
        "continents over 2,191 continuous daily records (2018–2023), paired with two authentic continuous "
        "streamflow validation stations operated by the United States Geological Survey (USGS) (Fig 2; Table 2). "
        "We explicitly differentiate target variable provenance across these two evaluation tiers: (1) Authentic "
        "observational USGS discharge records (m³/s) were analyzed directly at Allegheny River at Natrona, PA "
        "(USGS 03049500; 29,630 km²) and Gunnison River near Gunnison, CO (USGS 09114500; 10,160 km²); and "
        "(2) Across the five international benchmarks (Ohio, Colorado, Upper Rhine, Brahmaputra, and Upper "
        "Paraná), daily water stage (y_t, m) constitutes a semi-synthetic autoregressive hydrological series "
        "calibrated to regional analogue hydrometric statistics because continuous transboundary gauging and "
        "rating curves are restricted. In the international benchmark files, volumetric discharge proxy values "
        "were computed via an unclipped deterministic affine mapping Q_t = 125 y_t − 250 (Pearson r = 1.000000), "
        "producing 192 negative proxy artifacts in Colorado (minimum −14.4885 m³/s) and 1 negative value in "
        "Paraná (−0.6360 m³/s) when stage fell below 2.0 m; future applications should enforce Q_t = max(0, "
        "125 y_t − 250). Catchment soil moisture descriptors in these five basins are static constants (e.g., "
        "0.2521 in Ohio, 0.0527 in Brahmaputra, 0.0000 in Paraná), whereas daily precipitation, air temperature, "
        "humidity, wind speed, and solar insolation forcings are authentic NASA POWER atmospheric reanalyses."
    ))

    add_figure_caption_p(
        doc,
        "Fig 2. Geographic study area map and regional hydrometric analogue gauge locations.",
        "Five study catchments across four continents evaluated in the benchmark alongside authentic USGS "
        "validation stations: Ohio River Basin (USGS 03049500 analogue), Upper Colorado Basin (USGS 09114500 "
        "analogue), Upper Rhine Basin (FOEN 2289 analogue), Brahmaputra Basin (BWDB SW46.9 analogue), and "
        "Upper Paraná Basin (ANA 64843000 analogue). Cartography generated from Natural Earth 1:10m vectors."
    )

    t2_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_2_Catchments_Attributes.csv"))
    t2_headers = ["Basin", "Analogue ID", "Country", "Coords (Lat, Lon)", "Area (km²)", "Mean Q (m³/s)", "Hydroclimatic regime"]
    t2_rows = [
        [
            r["Basin_Name"],
            r["Gauge_ID"],
            r["Country"],
            f"{r['Latitude']}, {r['Longitude']}",
            f"{int(r['Drainage_Area_km2']):,}",
            f"{float(r['Mean_Discharge_m3s']):,.1f}",
            r["Hydroclimatic_Regime"],
        ]
        for _, r in t2_df.iterrows()
    ]
    insert_styled_table(
        doc,
        table_num=2,
        title="Physical catchment attributes, hydrometric analogue stations, and hydroclimatic classifications.",
        headers=t2_headers,
        rows_data=t2_rows,
        col_widths=[1.20, 0.90, 0.85, 0.95, 0.70, 0.75, 1.15],
        footnote="Record length is 2,191 daily observations (2018–2023) per catchment. Five international catchments serve as semi-synthetic stage benchmarks calibrated to regional station analogues; USGS 03049500 and 09114500 are additionally evaluated directly on authentic observational discharge (m³/s)."
    )

    add_heading_2(doc, "Daily hydrological feature space")
    add_body_p(doc, (
        "At each daily origin t, the tabular input vector x_t ∈ ℝ³⁶ encodes 36 domain-engineered features "
        "spanning six groups: (1) meteorological forcings (precipitation P_t, maximum/minimum/mean air "
        "temperatures, dew point, relative humidity, 2 m wind speed, solar radiation, and Priestley–Taylor "
        "potential evapotranspiration); (2) antecedent precipitation accumulations over 3, 7, 14, and 30 days; "
        "(3) autoregressive stage and discharge lags at t−1, t−2, t−3, t−7, and t−14; (4) hydraulic rates of "
        "change (Δy_t, Δy_{t−2}, ΔQ_t); (5) 7-day rolling mean, standard deviation, minimum, and maximum; and "
        "(6) annual sine and cosine seasonal harmonics. Requiring 14-day antecedent stage lags fixes the first "
        "eligible target date at 2018-01-15."
    ))

    add_heading_2(doc, "Causal disaster corpus and dense-sparse retrieval")
    add_body_p(doc, (
        "The qualitative text database comprises 25 curated event-driven disaster situation reports and flood "
        "advisories sourced from UN OCHA ReliefWeb, BWDB, FOEN, ANA, and USGS (5 documents per basin). For "
        "each query day t, sparse lexical Okapi BM25 scores and dense cosine similarities from 384-dimensional "
        "all-MiniLM-L6-v2 sentence embeddings ϕ(·) are combined via convex hybrid fusion:"
    ))
    add_equation_p(doc, "Eq (1)", "score_BM25(D, Q) = Σ_{q ∈ Q} IDF(q) · [f(q, D) · (k_1 + 1)] / [f(q, D) + k_1 · (1 - b + b · |D| / avgdl)]")
    add_equation_p(doc, "Eq (2)", "IDF(q) = ln( [N(t) - n(q, t) + 0.5] / [n(q, t) + 0.5] + 1 ),   D_t = { D_j ∈ D | t_pub(D_j) < t }")
    add_equation_p(doc, "Eq (3)", "S_dense(D, Q) = [ϕ(D) · ϕ(Q)] / [||ϕ(D)||_2 · ||ϕ(Q)||_2]")
    add_equation_p(doc, "Eq (4)", "S_hybrid = λ_r · S_dense + (1 - λ_r) · S_BM25_norm,   λ_r = 0.40")
    add_equation_p(doc, "Eq (5)", "x_text(t) = Σ_{i=1}^K w_i · ϕ(D_i),   w_i = softmax(S_hybrid,i / τ_r)")
    add_body_p(doc, (
        "Strict causal timestamp filtering (t_pub < t in Eq 2) prevents future disaster advisories from "
        "entering retrieval windows or inverse document frequency counts."
    ))

    add_heading_2(doc, "Multimodal sequential encoding and attention fusion")
    add_body_p(doc, (
        "A 30-day lookback window X_t = [x_{t−29}, …, x_t] ∈ ℝ^{30×36} is encoded by a bidirectional LSTM "
        "encoder with hidden dimension d_h = 64 (128 concatenated directional units), and fused with pooled "
        "text context via Cross-Modal Temporal Attention Fusion (CM-TAF):"
    ))
    add_equation_p(doc, "Eq (6)", "h_t = [h_fwd,t ; h_rev,t] ∈ ℝ^{2 d_h},   d_h = 64")
    add_equation_p(doc, "Eq (7)", "Q = W_Q · h_t + b_Q,   W_Q ∈ ℝ^{d_k × 2 d_h} = ℝ^{32 × 128}")
    add_equation_p(doc, "Eq (8)", "K = W_K · x_text + b_K,   W_K ∈ ℝ^{d_k × d_e} = ℝ^{32 × 384}")
    add_equation_p(doc, "Eq (9)", "V = W_V · x_text + b_V,   W_V ∈ ℝ^{d_k × d_e} = ℝ^{32 × 384}")
    add_equation_p(doc, "Eq (10)", "A = softmax( (Q K^T) / √d_k ) ∈ ℝ^{B × T}")
    add_equation_p(doc, "Eq (11)", "C = A · V ∈ ℝ^{B × d_k}")
    add_equation_p(doc, "Eq (12)", "z_t = LayerNorm( W_c · [h_t ; C] + b_c ),   W_c ∈ ℝ^{d_h × (2 d_h + d_k)}")

    add_heading_2(doc, "Multi-objective regularized loss formulation")
    add_body_p(doc, (
        "Model weights are optimized under a composite loss pairing Huber regression error (Eq 13) with "
        "directional heavy-rainfall underprediction (Eq 14), extreme crest emphasis (Eq 15), L2 weight "
        "decay (Eq 16), and an evaluated post-hoc continuity damping penalty (Eq 17):"
    ))
    add_equation_p(doc, "Eq (13)", "L_Huber(y, ŷ) = 0.5 (y - ŷ)^2  if |y - ŷ| ≤ δ,  else δ (|y - ŷ| - 0.5 δ)")
    add_equation_p(doc, "Eq (14)", "L_precip = (1 / B) Σ I(P_b > 25 ∧ ŷ < y) · (y - ŷ)^2 · (P_b / 50)")
    add_equation_p(doc, "Eq (15)", "L_peak = w_peak · (y_t - ŷ_t)^2 · I(y_t ≥ y_95)")
    add_equation_p(doc, "Eq (16)", "L_total = L_Huber + λ_P · L_precip + λ_peak · L_peak + λ_w · ||W||_2^2")
    add_equation_p(doc, "Eq (17)", "L_cont = L_Huber,c( max(0, -Δy_{t+1}) ),   Δy_{t+1} = ŷ_{t+1} - y_t")
    add_body_p(doc, (
        "Importantly, Eq 14 imposes a soft directional penalty only when rainfall exceeds 25 mm/d and the model "
        "underpredicts observed stage (ŷ < y), rather than assuming universal rising stage monotonicity. "
        "Post-hoc continuity damping (Eq 17) yielded 0 activations during testing because tributary travel-time "
        "delays naturally cause downstream stages to recede on 26.7% of heavy-precipitation days. Hyperparameter "
        "configurations are detailed in Table 3."
    ))

    t3_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_3_Hyperparameters_and_Loss_Weights.csv"))
    def _clean_t3_text(s):
        return (
            str(s)
            .replace("lambda_precip", "λ_precip")
            .replace("lambda_peak", "λ_peak")
            .replace("sigma_y", "σ_y")
            .replace("gamma * C", "γ C")
            .replace("gamma", "γ")
            .replace("delta", "δ")
            .replace("t-29", "t−29")
        )
    t3_rows = [[_clean_t3_text(v) for v in row] for row in t3_df.values.tolist()]
    insert_styled_table(
        doc,
        table_num=3,
        title="Hyperparameter configurations, model dimensions, and optimization weights.",
        headers=["Symbol", "Parameter", "Value", "Units / Domain", "Description"],
        rows_data=t3_rows,
        col_widths=[0.85, 1.35, 0.70, 1.15, 2.45],
        footnote="Hyperparameters were frozen prior to holdout test evaluation using Partition 2 (Tuning)."
    )

    add_heading_2(doc, "Hydrological evaluation metrics and chronological partition protocol")
    add_body_p(doc, (
        "Forecasting skill is quantified using Nash–Sutcliffe Efficiency (NSE; Eq 18) [47], the Kling–Gupta "
        "decomposition [48] in its scale-invariant modified KGE'-2012 formulation (Eq 19) [49], and Root Mean "
        "Squared Error (RMSE) and Mean Absolute Error (MAE; Eq 20). Following best practices against uncalibrated "
        "metric over-interpretation [50], all models are judged relative to persistence benchmarks and tested "
        "via Harvey–Leybourne–Newbold corrected Diebold–Mariano statistics [51], Holm–Bonferroni family-wise "
        "error control [52], and block-bootstrap resampling [53]."
    ))
    add_equation_p(doc, "Eq (18)", "NSE = 1 - [ Σ_{t=1}^N (y_t - ŷ_t)^2 ] / [ Σ_{t=1}^N (y_t - ȳ)^2 ]")
    add_equation_p(doc, "Eq (19)", "KGE'-2012 = 1 - √[ (r - 1)^2 + (β - 1)^2 + (γ - 1)^2 ],   γ = (σ̂ / μ̂) / (σ / μ)")
    add_equation_p(doc, "Eq (20)", "RMSE = √[ (1 / N) Σ_{t=1}^N (y_t - ŷ_t)^2 ],   MAE = (1 / N) Σ_{t=1}^N |y_t - ŷ_t|")
    add_body_p(doc, (
        "To eliminate temporal and calibration leakage, the 2,191-day record is partitioned into four disjoint "
        "chronological segments: Partition 1 Training (2018-01-15 to 2021-08-31; parameter fitting, scaler "
        "normalization, and flood percentile thresholds), Partition 2 Tuning (2021-09-01 to 2022-06-30; "
        "hyperparameter selection and ensemble weight validation), Partition 3 Calibration (2022-07-01 to "
        "2023-03-31; split-conformal nonconformity scores), and Partition 4 Holdout Test (2023-04-01 to "
        "2023-12-28; 327 common evaluation origins across the unified benchmark window). In an earlier legacy "
        "three-way split, validation residuals were shared between blending optimization and conformal calibration; "
        "the four-way protocol enforces strict isolation. Table 4 summarizes Equations (1)–(29)."
    ))

    t4_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_4_Equations_Summary.csv"))
    insert_styled_table(
        doc,
        table_num=4,
        title="Systematic mathematical inventory of Equations (1)–(29).",
        headers=["Equation", "Component", "Domain / Units", "Verification"],
        rows_data=t4_df[["Eq_Number", "Component_Name", "Parameter_Bounds_Units", "Status"]].values.tolist(),
        col_widths=[0.85, 2.25, 2.30, 1.10],
        footnote="Each equation maps directly to implemented pipeline modules audited across five random seeds."
    )

    add_heading_2(doc, "Baseline benchmark model suite")
    add_body_p(doc, (
        "HydroRAG was evaluated against 14 benchmark models spanning four methodological families evaluated on "
        "identical chronological targets: (1) naive lag-1 persistence and 365-day seasonal persistence baselines "
        "[54, 55], plus autoregressive hydrometry (AR-Stage); (2) Ordinary Least Squares (OLS) regression [56], "
        "L2-regularized Ridge regression [57], and ElasticNet regularization [58]; (3) kernel Support Vector "
        "Regression (SVR-RBF) [59] and k-Nearest Neighbors (KNN) [60, 61]; and (4) non-linear neural and tree "
        "ensembles including Multi-Layer Perceptrons (Deep MLP) [62, 63], Extremely Randomized Trees (Extra "
        "Trees) [64], Random Forests [65, 66], Histogram-based Gradient Boosting (HGB) [67], a purely numerical "
        "Kratzert-style LSTM [16], and convex ensemble blending baselines [68, 69]."
    ))

    add_heading_2(doc, "Distribution-free conformal uncertainty quantification")
    add_body_p(doc, (
        "Finite-sample split conformal calibration (Eqs 21–22) uses absolute calibration residuals, while online "
        "Adaptive Conformal Inference (ACI; Eqs 23–26) updates the effective non-coverage target α_{t+1} using "
        "strictly causal prior-day indicator errors err_t = I(y_t ∉ C_t) before day t+1 prediction issuance:"
    ))
    add_equation_p(doc, "Eq (21)", "s_i = |y_i - ŷ_i| ∈ ℝ_+")
    add_equation_p(doc, "Eq (22)", "q_{1-α} = Quantile(s_{1:n},  ⌈(n + 1)(1 - α)⌉ / n )")
    add_equation_p(doc, "Eq (23)", "α_{t+1} = α_t + γ (α - err_t),   err_t = I(y_t ∉ C_t),   γ = 0.005")
    add_equation_p(doc, "Eq (24)", "C_t = [ŷ_t - q_{1-α_t},  ŷ_t + q_{1-α_t}]")
    add_equation_p(doc, "Eq (25)", "W_t = 2 · q_{1-α_t}")
    add_equation_p(doc, "Eq (26)", "IS_α(l, u, y) = (u - l) + (2 / α)(l - y) I(y < l) + (2 / α)(y - u) I(y > u)")

    add_heading_2(doc, "Convex multi-model blending and statistical hypothesis testing")
    add_body_p(doc, (
        "Operational predictions combine four base learners via fixed convex weights (Eq 27), distinct from "
        "unconstrained meta-learning stacking. Pairwise statistical comparisons apply continuity-corrected "
        "Wilcoxon signed-rank tests (Eq 28) and HLN-corrected Diebold–Mariano tests (Eq 29):"
    ))
    add_equation_p(doc, "Eq (27)", "ŷ_blend = Σ_{m=1}^M w_m · ŷ_m,   w = [0.40 HGB, 0.30 ET, 0.20 HydroRAG, 0.10 MLP]")
    add_equation_p(doc, "Eq (28)", "W = Σ_{i=1}^{N_r} sgn(d_i) · R_i,   z = (W - 0.5) / σ_W")
    add_equation_p(doc, "Eq (29)", "DM* = √[ (N + 1 - 2h + h(h-1)/N) / N ] · [ d̄ / √( V̂(d̄) / N ) ]")

    # ═══════════════════════════════════════════════════════════════════════════
    # HEADING 1: Results
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Results")

    add_heading_2(doc, "Multi-model benchmark master results")
    add_body_p(doc, (
        "Across five international catchments and five random seeds (N = 25 runs per model; Table 5), "
        "L2-regularized Ridge regression achieved the highest overall point accuracy (NSE = 0.9671 ± 0.0310, "
        "KGE' = 0.9805 ± 0.0140, RMSE = 0.0541 ± 0.0114 m, MAE = 0.0409 ± 0.0063 m), exceeding lag-1 "
        "persistence (NSE = 0.9176 ± 0.0576, RMSE = 0.1184 ± 0.0675 m). The full HydroRAG pipeline achieved "
        "strong balanced point and flood-event detection skill (NSE = 0.9571 ± 0.0272, KGE' = 0.9381 ± 0.0553, "
        "RMSE = 0.0799 ± 0.0556 m, F1 = 99.16% ± 1.97%), outperforming the standalone Kratzert-style LSTM "
        "(NSE = 0.9388 ± 0.0382, RMSE = 0.1139 ± 0.0834 m, F1 = 96.46% ± 5.15%), SVR-RBF (NSE = 0.8760 ± "
        "0.1275), and KNN (NSE = 0.9109 ± 0.0496). In a separate controlled blending sensitivity experiment "
        "across the 4-simplex (N_test = 327 days), substituting the Kratzert LSTM directly for HydroRAGNet in "
        "the fixed [0.40, 0.30, 0.20, 0.10] ensemble yielded practically indistinguishable point skill "
        "(matched numerical LSTM ensemble NSE = 0.9436 vs. historical HydroRAG ensemble NSE = 0.9408), while "
        "validation-constrained SLSQP optimization allocated 59.4%–74.6% weight to tree models across four of "
        "five basins. Cross-model performance distributions and forecast hydrographs are presented in Fig 3 and Fig 4."
    ))

    add_figure_caption_p(
        doc,
        "Fig 3. Multi-model empirical benchmark performance comparison across models.",
        "Comparative evaluation across Nash–Sutcliffe Efficiency (NSE), Kling–Gupta Efficiency (KGE'-2012), "
        "Root Mean Squared Error (RMSE, m), and absolute Peak Percentage Error (|PE|%). Bars represent empirical "
        "means across five international semi-synthetic stage catchments and five random seeds (N = 25 runs per "
        "model); error bars denote ± 1 standard deviation."
    )
    add_figure_caption_p(
        doc,
        "Fig 4. Observed river stage target versus HydroRAG and baseline forecasts.",
        "Out-of-sample 327-day test hydrographs comparing semi-synthetic observed stage targets, Full HydroRAG "
        "Ensemble predictions, Ridge regression, and Kratzert numerical LSTM across (A) Ohio River and (B) "
        "Brahmaputra River. Dashed horizontal line marks the 85th-percentile flood watch threshold (y_85)."
    )

    t5_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_5_Benchmark_Master_Results.csv"))
    t5_headers = ["Model", "NSE (Mean ± SD)", "KGE' (Mean ± SD)", "RMSE, m", "MAE, m", "|PE|, %", "F1 (y_85), %"]
    t5_rows = [
        [
            r["Model_Name"],
            f"{r['NSE_mean']:.4f} ± {r['NSE_std']:.4f}",
            f"{r['KGE_mean']:.4f} ± {r['KGE_std']:.4f}",
            f"{r['RMSE_mean']:.4f} ± {r['RMSE_std']:.4f}",
            f"{r['MAE_mean']:.4f} ± {r['MAE_std']:.4f}",
            f"{r['Peak_Err_mean']:.2f} ± {r['Peak_Err_std']:.2f}",
            f"{r['F1_mean']:.2f} ± {r['F1_std']:.2f}",
        ]
        for _, r in t5_df.iterrows()
    ]
    insert_styled_table(
        doc,
        table_num=5,
        title="Global benchmark master results across five international basins and five random seeds (N = 25 runs per model).",
        headers=t5_headers,
        rows_data=t5_rows,
        col_widths=[1.75, 0.90, 0.90, 0.80, 0.75, 0.70, 0.70],
        footnote="Values represent equal-basin averages of 5 catchments × 5 seeds (327 holdout test days per basin-seed). Stage errors are reported in metres (m); F1 evaluates 85th-percentile watch threshold exceedances."
    )

    add_heading_2(doc, "Comprehensive ablation study")
    add_body_p(doc, (
        "Ablation analysis across 14 ablated configurations relative to the Full HydroRAG pipeline (375 runs "
        "across 15 total configurations × 5 basins × 5 seeds; Table 6, Fig 5) demonstrates three key empirical "
        "findings: (1) Removing text retrieval completely (Variant 02, Numerical-Only Ensemble) yields an "
        "unrounded paired difference ΔNSE = −0.000115 (Wilcoxon p = 0.411), proving qualitative bulletins "
        "neither improve nor degrade aggregate point accuracy during clean sensor telemetry; (2) Removing the "
        "multi-model tree ensemble (Variant 03, Core Without Ensemble) causes substantial skill loss "
        "(ΔNSE = +0.0175, ΔRMSE = −0.0315 m, p < 0.0001), confirming that convex tree blending rather than "
        "standalone neural architecture drives aggregate accuracy; and (3) Injecting Gaussian noise (Variant 08, "
        "ΔNSE = +0.0174) or temporally shuffled text (Variant 09, ΔNSE = +0.0175) yields identical outcomes to "
        "zero-fallback text removal (Variant 04, ΔNSE = +0.0174), confirming gating insensitivity to corrupted text."
    ))

    add_figure_caption_p(
        doc,
        "Fig 5. Comprehensive ablation study across 14 ablated architectural configurations.",
        "Paired within-sample performance differences (ΔNSE = NSE_Full − NSE_Variant and ΔRMSE) across 375 "
        "experimental runs (5 catchments × 5 seeds). Error bars indicate 95% moving-block bootstrap confidence "
        "intervals. Removing text retrieval yields negligible change (ΔNSE = −0.0001), whereas removing "
        "tree-based ensemble blending causes substantial degradation (ΔNSE = +0.0175)."
    )

    t6_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_6_Ablation_Study_Results.csv"))
    t6_headers = ["Ablated variant", "ΔNSE", "ΔRMSE (m)", "95% Bootstrap CI", "ΔMAE (m)", "Wilcoxon p", "Interpretation"]
    t6_rows = [
        [
            r["Ablated_Variant"],
            f"{r['Mean_Delta_NSE']:+.5f}",
            f"{r['Mean_Delta_RMSE_m']:+.5f}",
            f"[{r['RMSE_Bootstrap_CI_95_Lower']:+.4f}, {r['RMSE_Bootstrap_CI_95_Upper']:+.4f}]",
            f"{r['Mean_Delta_MAE_m']:+.5f}",
            f"{r['Wilcoxon_P_Value']:.2e}",
            "Indistinguishable" if not r["Statistically_Significant_p05"] else ("Practical + Stat." if r["Practically_Significant_NSE01"] else "Stat. only"),
        ]
        for _, r in t6_df.iterrows()
    ]
    insert_styled_table(
        doc,
        table_num=6,
        title="Comprehensive ablation study results relative to the Full HydroRAG pipeline.",
        headers=t6_headers,
        rows_data=t6_rows,
        col_widths=[1.55, 0.65, 0.70, 1.10, 0.70, 0.75, 1.05],
        footnote="Positive ΔNSE and negative ΔRMSE indicate superiority of Full HydroRAG over the ablated variant (Full − Variant). Variant 15 shows negative ΔNSE (−0.0103) because standalone Ridge outperforms the full ensemble in stationary daily stage metrics."
    )

    add_heading_2(doc, "Conformal uncertainty calibration across flow regimes")
    add_body_p(doc, (
        "Stratified evaluation of split conformal prediction versus online Adaptive Conformal Inference (ACI, "
        "γ = 0.005) across hydrological regimes (Table 7; Fig 6) exposes severe peak-crest undercoverage in "
        "fixed calibration. Across the five international benchmarks at 90% nominal confidence, fixed split "
        "conformal coverage on extreme peak flows (>90th percentile) dropped to 85.35% for HydroRAG (falling "
        "to 71.43% in the Paraná basin) and collapsed to 67.98% for the standalone LSTM; on non-stationary "
        "authentic USGS gauges, fixed HydroRAG peak coverage fell to 33.33% (03049500) and 8.64% (09114500). "
        "Online ACI dynamically tracks regime shifts, restoring empirical overall coverage to 90.09% ± 0.10% "
        "(89.19% on peak flows) at 90% nominal confidence and 95.05% ± 0.15% (92.66% on peak flows) at 95% "
        "nominal confidence, while reducing mean interval width by 38.0% (0.2145 m vs. 0.3459 m at 90%) and "
        "33.9% (0.2831 m vs. 0.4282 m at 95%)."
    ))

    add_figure_caption_p(
        doc,
        "Fig 6. Conformal uncertainty interval coverage, width efficiency, and temporal trajectory.",
        "(A) Empirical coverage at nominal 90% and 95% levels for fixed split conformal prediction and online "
        "Adaptive Conformal Inference (ACI). (B) Mean prediction interval widths across hydrological regimes. "
        "(C) Out-of-sample temporal hydrograph illustrating dynamic interval adaptation during rising, peak, and "
        "receding flow regimes."
    )

    t7_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_7_Conformal_Prediction_Coverage.csv"))
    t7_headers = ["Model", "Nom.", "Mode", "Overall (%)", "Width (m)", "Winkler", "Base (%)", "Rising (%)", "Peak (%)", "Recess (%)"]
    t7_rows = [
        [
            r["Model_Label"].replace("Numerical_Ensemble", "Num. Ens."),
            r["Nominal_Coverage"],
            r["Conformal_Mode"],
            f"{r['Empirical_Coverage_Pct']:.2f}",
            f"{r['Mean_Interval_Width']:.4f}",
            f"{r['Winkler_Score']:.3f}",
            f"{r['Coverage_Baseflow_Pct']:.2f}",
            f"{r['Coverage_RisingLimb_Pct']:.2f}",
            f"{r['Coverage_PeakFlow_Pct']:.2f}",
            f"{r['Coverage_RecessionLimb_Pct']:.2f}",
        ]
        for _, r in t7_df.iterrows()
    ]
    insert_styled_table(
        doc,
        table_num=7,
        title="Conformal prediction coverage and interval efficiency across hydrological flow regimes.",
        headers=t7_headers,
        rows_data=t7_rows,
        col_widths=[0.85, 0.45, 0.65, 0.65, 0.65, 0.60, 0.65, 0.65, 0.65, 0.70],
        footnote="Averages across the five international semi-synthetic stage basins (327 test days per catchment). Peak flow corresponds to observations above the 90th percentile training stage."
    )

    add_heading_2(doc, "Cross-modal attention dynamics and boundary collapse diagnostic")
    add_body_p(doc, (
        "Diagnostic audit of the CM-TAF cross-attention tensor reveals structural boundary collapse onto the "
        "earliest sequence boundary index (lookback position t−29), capturing A_0 = 89.20% ± 22.90% mean "
        "attention weight across catchments (and 72.03% ± 33.34% in single-seed aggregated profile diagnostics; "
        "Fig 7). Mean Shannon entropy across test queries falls to H = 0.69 nats versus the theoretical uniform "
        "capacity of ln(30) = 3.40 nats. This degeneracy arises because layer normalization across BiLSTM "
        "backward-pass boundary states interacts with low-variance static bulletin embeddings (σ² = 0.0026), "
        "converting the initial boundary slot into an uninformative default sink rather than dynamically aligning "
        "specific antecedent rainfall peaks."
    ))

    add_figure_caption_p(
        doc,
        "Fig 7. Cross-modal temporal attention weight distributions and boundary collapse profiles.",
        "(A) Cross-modal temporal attention heatmap over a 60-day window showing persistent column concentration "
        "at earliest lookback step t−29. (B) Mean attention weight profile across the 30-day lookback window with "
        "± 1 SD envelope relative to the uniform baseline (3.33%). (C) Shannon entropy distribution confirming "
        "structural boundary collapse (0.69 nats vs. 3.40 nats uniform capacity)."
    )

    add_heading_2(doc, "Extreme flood crest accuracy and observational validation")
    add_body_p(doc, (
        "During extreme crest exceedances (Table 8), Ridge regression achieved the lowest peak magnitude error "
        "(2.01%) and timing error (−0.12 days), whereas HydroRAG achieved superior event detection skill "
        "(Critical Success Index [CSI] = 0.934, F1 = 96.3%, timing lag +0.81 days, magnitude error 5.13%), "
        "outperforming the standalone Kratzert LSTM (+2.40 days lag, 7.54% magnitude error, CSI = 0.913). "
        "On authentic continuous USGS streamflow records (Fig 8A), HydroRAG generalized strongly on both the "
        "rain-dominated Allegheny River (USGS 03049500: NSE = 0.9673 vs. Ridge 0.9404 and LSTM 0.8920) and the "
        "snowmelt-driven Gunnison River (USGS 09114500: NSE = 0.9783 vs. Ridge 0.9941 and LSTM 0.9108). "
        "Under simulated meteorological NWP dropout (Fig 8B), tree ensembles preserved high invariance (Extra "
        "Trees ΔNSE = −0.0037; HGB ΔNSE = −0.0062), whereas the pure Kratzert LSTM suffered an order-of-magnitude "
        "larger skill loss (ΔNSE = −0.0665) and HydroRAG experienced moderate attenuation (ΔNSE = −0.0116)."
    ))

    add_figure_caption_p(
        doc,
        "Fig 8. Authentic USGS streamflow validation and operational outage stress degradation.",
        "(A) Continuous daily streamflow hydrographs (m³/s) for authentic USGS gauging stations 09114500 "
        "(Gunnison River, CO) and 03049500 (Allegheny River, PA) comparing observed discharge, Ridge regression, "
        "and HydroRAG forecasts. (B) Operational degradation curves (ΔNSE) across six simulated telemetry gap, "
        "meteorological NWP dropout, and text loss stress scenarios."
    )

    t8_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_8_Extreme_and_Robustness_Results.csv"))
    t8_headers = ["Model", "Peak lag (days)", "Peak mag. err (%)", "POD (y_85)", "FAR (y_85)", "CSI (y_85)", "F1 (y_85)"]
    t8_rows = [
        [
            r["Model"],
            f"{r['Mean_Peak_Timing_Err_Days']:+.3f}",
            f"{r['Mean_Peak_Mag_Err_Pct']:.2f}",
            f"{r['POD_y85']:.3f}",
            f"{r['FAR_y85']:.3f}",
            f"{r['CSI_y85']:.3f}",
            f"{r['F1_y85']:.3f}",
        ]
        for _, r in t8_df.iterrows()
    ]
    insert_styled_table(
        doc,
        table_num=8,
        title="Extreme flood crest accuracy and threshold exceedance detection benchmark.",
        headers=t8_headers,
        rows_data=t8_rows,
        col_widths=[1.75, 0.85, 0.95, 0.75, 0.75, 0.75, 0.70],
        footnote="POD, Probability of Detection; FAR, False Alarm Ratio; CSI, Critical Success Index evaluated at the 85th-percentile flood watch threshold (y_85)."
    )

    add_heading_2(doc, "Formal statistical hypothesis testing matrix and Deep MLP reconciliation")
    add_body_p(doc, (
        "Pairwise HLN-corrected Diebold–Mariano tests with Holm–Bonferroni family-wise error control (Table 9) "
        "confirm statistically significant error reductions on authentic USGS streamflow over Persistence "
        "(p_Holm = 2.35 × 10⁻⁴), Seasonal-Naive (p_Holm = 0.0104), ElasticNet (p_Holm = 2.33 × 10⁻⁴), SVR-RBF "
        "(p_Holm = 0.0481), KNN (p_Holm = 4.81 × 10⁻⁴), Random Forest (p_Holm = 0.0333), and Kratzert LSTM "
        "(p_Holm = 0.0386), whereas differences versus Extra Trees (p_Holm = 0.275) and Deep MLP "
        "(p_Holm = 0.668) fall inside the 5% Region of Practical Equivalence (ROPE). Across the five "
        "international stage benchmarks, HydroRAG significantly outperforms Seasonal-Naive and KNN while "
        "exhibiting practical equivalence to Extra Trees, Random Forest, and HGB."
    ))
    add_body_p(doc, (
        "Empirical reconciliation of the Deep MLP comparison resolves an unnormalized +0.0278 m artifact in "
        "early draft notes: across all 8,175 paired test records (327 days × 5 catchments × 5 seeds), equal-basin "
        "mean MAEs in Table 5 yield Deep MLP MAE = 0.0663 m versus HydroRAG MAE = 0.0501 m (difference "
        "+0.0162 m; pooled paired reduction +0.0172 m), while on seed-averaged daily stage series (N = 1,635; "
        "Table 9) the difference is +0.0020 m (p_Holm = 0.647, overlapping ROPE) and on authentic USGS "
        "streamflow (N = 654) the difference is +0.0107 m³/s (19.7135 vs. 19.7027 m³/s, p_Holm = 0.668, "
        "practically equivalent)."
    ))

    t9_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_9_Statistical_Significance_Matrix.csv"))
    t9_rows = [
        [
            "USGS Streamflow" if "Observational" in r["Stratum_Name"] else "Intl. Stage (5 Basins)",
            r["Baseline_Name"],
            f"{r['DM_Stat']:+.3f}",
            f"{r['DM_p_value_Holm']:.3e}" if r["DM_p_value_Holm"] < 0.001 else f"{r['DM_p_value_Holm']:.4f}",
            f"{r['Delta_MAE_Reduction']:+.4f}",
            f"{r['Cohen_d_z']:+.3f}",
            r["ROPE_Equivalence_Status"].replace("Indeterminate / Overlapping ROPE", "Overlapping ROPE").replace("Practically Superior (HydroRAG)", "Superior (HydroRAG)").replace("Practically Equivalent", "Equivalent"),
        ]
        for _, r in t9_df.iterrows()
    ]
    insert_styled_table(
        doc,
        table_num=9,
        title="Formal pairwise Diebold–Mariano statistical hypothesis testing matrix with Holm–Bonferroni control.",
        headers=["Stratum", "Baseline model", "DM*", "p_Holm", "ΔMAE", "Cohen d_z", "ROPE status"],
        rows_data=t9_rows,
        col_widths=[1.15, 1.55, 0.55, 0.70, 0.65, 0.65, 1.25],
        footnote="Positive ΔMAE denotes Baseline MAE minus HydroRAG MAE (m³/s on USGS streamflow, N = 654; m on international stage, N = 1,635). Negative DM* indicates lower baseline point error."
    )

    add_heading_2(doc, "Operational computational latency and automated multilingual dissemination")
    add_body_p(doc, (
        "Across 1,000 warm execution trials on an AMD Ryzen 7 PRO 5850U central processing unit (Table 10), "
        "the PyTorch HydroRAG neural core executes in 0.842 ± 0.225 ms and the complete in-memory operational "
        "warning cycle runs in 0.959 ms (warm cache) and 0.994 ms (cold cache). Localized emergency flood "
        "advisories across five agency languages (English, Spanish, German, Bengali, and Portuguese) are "
        "synthesized in 0.033 ms (full multilingual cycle 0.992 ms). Real-world end-to-end deployment latency "
        "remains dominated by upstream physical sensor polling and telemetry transport delays (250–1,500 ms)."
    ))

    t10_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_10_Operational_Latency.csv"))
    t10_rows = [
        [
            str(r["Component_ID"]),
            r["Pipeline_Component"],
            f"{r['Mean_ms']:.4f}",
            f"{r['Median_ms']:.4f}",
            f"{r['P95_ms']:.4f}",
            f"{r['Max_ms']:.4f}",
        ]
        for _, r in t10_df.iterrows()
    ]
    insert_styled_table(
        doc,
        table_num=10,
        title="Operational latency breakdown across 20 pipeline components (N = 1,000 runs on CPU).",
        headers=["ID", "Pipeline component", "Mean (ms)", "Median (ms)", "P95 (ms)", "Max (ms)"],
        rows_data=t10_rows,
        col_widths=[0.45, 2.85, 0.80, 0.80, 0.80, 0.80],
        footnote="Measured single-host execution in milliseconds on AMD Ryzen 7 PRO 5850U (CPU, 8 Torch threads); excludes external cellular/satellite telemetry network latency (250–1,500 ms)."
    )

    add_body_p(doc, (
        "Automated multilingual warning bulletin dissemination examples synthesized from conformal alert tiers:\n"
        "• English (NOAA NWS): FLOOD WATCH: River stage forecast at -0.78 m in next 24 h. Low-lying areas prepare precautions.\n"
        "• Spanish (CENAPRED): ALERTA DE INUNDACIÓN: Pronóstico de nivel del río en -0.78 m en próximas 24 h. Tome precauciones.\n"
        "• German (DWD / FOEN): HOCHWASSERWARNUNG: Pegelstandsvorhersage bei -0.78 m in nächsten 24 h. Schutzmaßnahmen treffen.\n"
        "• Bengali (BWDB FFWC): বন্যা সতর্কতা: পরবর্তী 24 ঘণ্টায় নদীর পানির স্তর -0.78 মিটারে পৌঁছানোর পূর্বাভাস। সতর্ক থাকুন।\n"
        "• Portuguese (CEMADEN): ALERTA DE INUNDAÇÃO: Previsão do nível do río em -0.78 m nas próximas 24 h. Adote precauções."
    ), double_space=False)

    # ═══════════════════════════════════════════════════════════════════════════
    # HEADING 1: Discussion
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Discussion")

    add_heading_2(doc, "Operational trade-offs and mechanistic interpretation")
    add_body_p(doc, (
        "Four rigorous insights emerge from auditing HydroRAG across heterogeneous hydrological benchmarks. "
        "First, daily river stage series exhibit pronounced lag-1 autocorrelation, enabling L2-regularized Ridge "
        "regression to capture stationary baseflow variance cleanly with minimal overfitting risk. Neural "
        "architectures should therefore be justified for threshold-driven flood detection and authentic non-linear "
        "streamflow routing (where HydroRAG outperformed Ridge on Allegheny River USGS 03049500) rather than "
        "expected to defeat linear regression on smooth daily persistence. Second, gradient-boosted and "
        "randomized decision trees capture tabular rainfall-runoff trigger thresholds directly, explaining their "
        "70% aggregate blending weight and strong resilience under NWP outages."
    ))
    add_body_p(doc, (
        "Third, negative architectural findings provide actionable guidance for hydrological AI engineering: "
        "qualitative disaster bulletins neither improved nor harmed clean-sensor point accuracy (ΔNSE = −0.0001), "
        "uninspected cross-modal attention collapsed onto the earliest lookback slot (A_0 = 89.20%) due to "
        "static query variance and BiLSTM boundary normalization, and continuity damping recorded zero test "
        "activations because downstream stages naturally recede on 26.7% of heavy storm days due to tributary "
        "routing delays. Fourth, static split conformal calibration systematically fails during extreme flood "
        "surges because residual inflation violates exchangeability; online Adaptive Conformal Inference "
        "resolves this fragility with finite-sample empirical tracking and substantially tighter intervals."
    ))

    add_heading_2(doc, "Study limitations")
    add_body_p(doc, (
        "Six limitations bound the interpretation of this study: (1) international benchmark stages in the five "
        "global catchments rely on semi-synthetic autoregressive series calibrated to regional station analogues "
        "rather than raw restricted cross-border gauge telemetry; (2) the international volumetric discharge "
        "proxy used an unclipped linear affine relation (Q = 125y − 250), generating negative values during "
        "Colorado low flow; (3) international catchment soil moisture attributes were static constants; (4) CM-TAF "
        "cross-attention collapsed onto the earliest temporal slot t−29, serving operationally as a regularized "
        "gating pathway rather than an interpretable storm-lag localizer; (5) evaluation targeted single-station "
        "24-hour lead times rather than multi-day horizons (48–72 h) or regional ungauged transfer; and (6) "
        "sub-millisecond inference benchmarks exclude physical sensor polling and network transport delays."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # HEADING 1: Conclusions
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Conclusions")
    add_body_p(doc, (
        "This study developed and critically audited HydroRAG across five semi-synthetic international stage "
        "benchmarks and two authentic USGS continuous streamflow gauges. Transparent ablation and statistical "
        "reconciliation establish that Ridge regression remains highly competitive during stationary persistence, "
        "tree ensembles drive convex blending accuracy and outage robustness, and naive monotonicity penalties "
        "fail where tributary routing lags induce storm-day recessions. HydroRAG's primary operational "
        "contribution lies in coupling sub-millisecond multi-model inference and multilingual emergency bulletin "
        "generation with online Adaptive Conformal Inference (ACI), restoring certified 90% and 95% nominal "
        "uncertainty coverage across non-stationary flood crests."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # HEADING 1: Acknowledgments (No funding info here per PLOS ONE Rule 6)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Acknowledgments")
    add_body_p(doc, (
        "The authors acknowledge the public open-data initiatives of the United States Geological Survey (USGS), "
        "the NASA Prediction Of Worldwide Energy Resources (POWER) project, the Swiss Federal Office for the "
        "Environment (FOEN), the Bangladesh Water Development Board (BWDB), the Brazilian National Water and "
        "Basic Sanitation Agency (ANA), and the United Nations Office for the Coordination of Humanitarian "
        "Affairs (UN OCHA) ReliefWeb, whose publicly accessible hydrological reanalyses, gauge telemetry, and "
        "disaster situation archives enabled this cross-continental evaluation."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # HEADING 1: References [1]-[69] (PLOS ONE Rule 4 strict Vancouver order)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "References")
    from reference_data import REFERENCES_DATA
    for idx, r in enumerate(REFERENCES_DATA, 1):
        authors = r["authors"].rstrip(".")
        title = r["title"].rstrip(".")
        journal = r["journal_or_publisher"].rstrip(".")
        year = r["year"]
        vol = r["volume"]
        issue = r["issue"]
        pages = r["pages_or_artnum"]
        doi = r["doi"]
        url = r["url"]
        t = r["type"]

        if t == "Journal Article":
            vi = f"{vol}({issue})" if issue else f"{vol}"
            pg = f":{pages}" if pages else ""
            pub_str = f"{journal}. {year};{vi}{pg}."
        elif t == "Book":
            pub_str = f"{r.get('address', 'New York')}: {journal}; {year}."
        elif t == "Conference Paper":
            pg_str = f" p. {pages}." if pages and pages != "Conference Paper" else "."
            pub_str = f"In: {journal}. {year}.{pg_str}"
        elif t == "Report":
            pub_str = f"{r.get('address', 'Geneva')}: {journal}; {year}."
        else:
            pub_str = f"{journal} [Preprint]. {year}."

        ref_line = f"{idx}. {authors}. {title}. {pub_str}"
        if doi:
            ref_line += f" doi:{doi}"
        elif url:
            ref_line += f" Available from: {url}"

        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.space_before = Pt(0)
        p_ref.paragraph_format.space_after = Pt(4)
        p_ref.paragraph_format.line_spacing = 2.0
        r_ref = p_ref.add_run(ref_line)
        r_ref.font.name = "Times New Roman"
        r_ref.font.size = Pt(11.0)

    # ═══════════════════════════════════════════════════════════════════════════
    # HEADING 1: Supporting information (AFTER References per PLOS ONE Rule 5)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Supporting information")
    s_items = [
        ("S1 Table. Catchment geographical, geological, and land cover metadata.",
         "Detailed topographical, climatological, and soil/land cover descriptors for all five international study basins and two authentic USGS gauging stations (contained in S1_Supporting_Information.docx)."),
        ("S2 Table. Okapi BM25 disaster corpus vocabulary, token frequencies, and point-in-time IDF statistics.",
         "Complete keyword vocabulary and causal publication timestamp inventory across the 25 curated flood disaster bulletins (contained in S1_Supporting_Information.docx)."),
        ("S3 Table. Extended conformal prediction empirical coverage stratified across five hydrological flow regimes.",
         "Empirical coverage rates, interval widths, and Winkler scores partitioned across low flow (<10th percentile), ordinary baseflow (10–75th), transition flow (75–90th), flood crest (>90th), and recession regimes (contained in S1_Supporting_Information.docx)."),
        ("S4 Table. Complete pairwise Diebold–Mariano statistical hypothesis tests with Holm–Bonferroni FWER control.",
         "Full pairwise matrix of HLN-adjusted Diebold–Mariano statistics, loss differentials, adjusted p-values, effect sizes, and ROPE classifications (contained in S1_Supporting_Information.docx)."),
        ("S5 Table. Multilingual emergency flood bulletin translation accuracy and naturalness evaluation.",
         "Translation consistency, BLEU, and ROUGE-L evaluation metrics across English, Spanish, German, Bengali, and Portuguese bulletin templates (contained in S1_Supporting_Information.docx)."),
        ("S1 Text. Algorithmic pseudocode for online Adaptive Conformal Inference (ACI) under distribution shift.",
         "Step-by-step causal quantile calibration and adaptive non-coverage tracking routine (contained in S1_Supporting_Information.docx)."),
        ("S2 Text. Analytical and empirical proof of tributary routing delay refutation of stage monotonicity.",
         "Hydrodynamic derivation and basin-level empirical frequencies confirming downstream stage recessions during 26.7% of heavy precipitation days (contained in S1_Supporting_Information.docx)."),
    ]
    for s_title, s_desc in s_items:
        p_s = doc.add_paragraph()
        p_s.paragraph_format.space_before = Pt(2)
        p_s.paragraph_format.space_after = Pt(4)
        p_s.paragraph_format.line_spacing = 2.0
        rs_t = p_s.add_run(s_title + " ")
        rs_t.font.name = "Times New Roman"
        rs_t.font.size = Pt(12.0)
        rs_t.font.bold = True
        rs_d = p_s.add_run(s_desc)
        rs_d.font.name = "Times New Roman"
        rs_d.font.size = Pt(12.0)

    # ═══════════════════════════════════════════════════════════════════════════
    # SEPARATE SECTION: PLOS ONE Editorial Manager submission checklist (Rule 6 & 7)
    # ═══════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    add_heading_1(doc, "PLOS ONE Editorial Manager submission checklist")

    add_heading_2(doc, "Drafted Data Availability Statement")
    add_body_p(doc, (
        "All primary hydrometeorological reanalysis datasets (NASA POWER: https://power.larc.nasa.gov), "
        "observational streamflow gauge series (USGS NWIS Stations 03049500 and 09114500: "
        "https://waterdata.usgs.gov/nwis), and disaster situation bulletins (UN OCHA ReliefWeb: "
        "https://reliefweb.int) are publicly accessible without restriction. The processed feature matrices, "
        "semi-synthetic benchmark series, trained weights, and reproducible evaluation scripts underlying all "
        "tables and figures in this study will be archived publicly prior to publication at "
        "[INSERT PUBLIC ZENODO/FIGSHARE REPOSITORY DOI AND GITHUB URL UPON DEPOSIT]."
    ), double_space=False)

    add_heading_2(doc, "Drafted Funding Statement")
    add_body_p(doc, (
        "The authors received no specific funding for this work. No external grants or commercial sponsors "
        "had any role in study design, data collection and analysis, decision to publish, or preparation of the "
        "manuscript."
    ), double_space=False)

    add_heading_2(doc, "Drafted Competing Interests Statement")
    add_body_p(doc, (
        "The authors have declared that no competing interests exist."
    ), double_space=False)

    add_heading_2(doc, "Drafted Author Contributions (CRediT Taxonomy)")
    add_body_p(doc, (
        "• Rifat Miah: Conceptualization, Data curation, Formal analysis, Investigation, Methodology, Project "
        "administration, Software, Validation, Visualization, Writing – original draft, Writing – review & editing.\n"
        "• Shaharia Jahan: Conceptualization (initial research topic identification).\n"
        "• ASM Shihavuddin: Supervision, Methodology, Writing – review & editing."
    ), double_space=False)

    add_heading_2(doc, "Word (.docx) and PLOS ONE portal formatting checklist")
    checklist_items = [
        ("Double-spacing & typography: ", "Enabled across the entire manuscript body (Times New Roman 12 pt, line spacing 2.0; Arial 12–14 pt sentence-case headings)."),
        ("Continuous line numbers: ", "Enabled natively in Word section XML (w:lnNumType continuous, increment 1)."),
        ("Separate high-resolution figures: ", "Images are NOT embedded inside this .docx file; upload Figure_1 through Figure_8 separately in Editorial Manager converted to PLOS ONE .tif or .eps format at 300–600 DPI (current master figures exist as 300 DPI PNGs in HydroRAG_v9/figures/)."),
        ("Supporting information file: ", "Upload S1_Supporting_Information.docx separately as 'Supporting Information' in Editorial Manager."),
        ("Remove checklist before portal upload: ", "Delete this 'PLOS ONE Editorial Manager submission checklist' page from the final uploaded manuscript Word file after pasting the statements above into the Editorial Manager portal fields."),
    ]
    for b_pre, b_txt in checklist_items:
        p_ck = doc.add_paragraph(style="List Bullet")
        p_ck.paragraph_format.space_after = Pt(3)
        p_ck.paragraph_format.line_spacing = 1.3
        r1 = p_ck.add_run(b_pre)
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11.0)
        r1.font.bold = True
        r2 = p_ck.add_run(b_txt)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(11.0)

    add_heading_2(doc, "Summary of missing items / placeholders requiring author action")
    missing_items = [
        ("Author ORCID iDs: ", "[INSERT ORCID iD FOR RIFAT MIAH], [INSERT ORCID iD FOR SHAHARIA JAHAN], and [INSERT ORCID iD FOR ASM SHIHAVUDDIN] when registering co-authors in PLOS Editorial Manager."),
        ("Public Repository Archive Link / DOI: ", "[INSERT PUBLIC ZENODO/FIGSHARE REPOSITORY DOI AND GITHUB URL UPON DEPOSIT] — upload the HydroRAG_v9 code and dataset bundle to Zenodo/GitHub to mint a live public DOI before submitting."),
        ("Figure File Format Conversion: ", "Convert HydroRAG_v9/figures/Figure_1_*.png through Figure_8_*.png to 300–600 DPI TIFF (.tif) or EPS (.eps) using PACE (https://pacev2.apexcovantage.com/) if required by Editorial Manager."),
    ]
    for m_pre, m_txt in missing_items:
        p_ms = doc.add_paragraph(style="List Bullet")
        p_ms.paragraph_format.space_after = Pt(3)
        p_ms.paragraph_format.line_spacing = 1.3
        r1 = p_ms.add_run(m_pre)
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11.0)
        r1.font.bold = True
        r2 = p_ms.add_run(m_txt)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(11.0)

    # Save Deliverable A directly to Final_Paper_For_Professor (single canonical copy, zero duplicates)
    revised_docx_path = os.path.join(PROF_DIR, "HydroRAG_PLOS_ONE_Second_Revision.docx")
    doc.save(revised_docx_path)
    print(f"  [SAVED] Submission-ready DOCX saved to {revised_docx_path}")

    # Self-verify strict Vancouver citation first-appearance order [1]-[69]
    ref_heading_idx = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "References")
    body_text_joined = "\n".join(p.text for p in doc.paragraphs[:ref_heading_idx])
    seen = []
    seen_set = set()
    for m in re.findall(r"\[(\d+(?:[,\s–-]+\d+)*)\]", body_text_joined):
        for part in re.split(r"[,;]", m):
            part = part.strip()
            if "–" in part or "-" in part:
                bounds = re.split(r"[–-]", part)
                if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                    for n in range(int(bounds[0]), int(bounds[1]) + 1):
                        if n not in seen_set:
                            seen.append(n)
                            seen_set.add(n)
            elif part.isdigit():
                n = int(part)
                if n not in seen_set:
                    seen.append(n)
                    seen_set.add(n)
    expected = list(range(1, 70))
    assert seen == expected, f"Citation sequence mismatch! Got len={len(seen)}: {seen}"
    print(f"  [VERIFIED] Strict Vancouver first-appearance sequence [1]..[69] passed!")

    # Self-verify Fig 1..Fig 8 consecutive appearance
    fig_order = []
    for m in re.findall(r"\bFig (\d+)\b", body_text_joined):
        n = int(m)
        if n not in fig_order:
            fig_order.append(n)
    assert fig_order == list(range(1, 9)), f"Figure first-appearance order mismatch: {fig_order}"
    print(f"  [VERIFIED] Consecutive figure callouts {fig_order} passed!")

    # Self-verify all 29 native OMML <m:oMath> equations exist
    omath_nodes = doc._element.xpath(".//*[local-name()='oMath']")
    assert len(omath_nodes) == 29, f"Expected 29 OMML equations, found {len(omath_nodes)}"
    print(f"  [VERIFIED] All 29 native Word OMML (<m:oMath>) equations verified!")


if __name__ == "__main__":
    build_revised_docx()
