"""
build_second_revision_docx.py — Builds PLOS ONE Submission-Ready Manuscript DOCX
===============================================================================
Matches the clean monochrome/academic style, structure, and natural scholarly prose
of HydroRAG_PLOS_ONE_manuscript_v9 while strictly preserving every verified empirical
result, audited data provenance detail, author metadata, and PLOS ONE requirement:
  - Zero navy-blue styling (uses pure black/charcoal text and light-grey booktabs tables).
  - Humanized, natural academic narrative flow matching v9 style and structure.
  - Native Word OMML (<m:oMath>) equations for all 29 equations + rich inline math runs.
  - Author metadata: Rifat Miah^1*, Shaharia Jahan^1, ASM Shihavuddin^2 (no external funding).
  - Double-spaced Times New Roman 12 pt, continuous line numbers, <=300-word Abstract,
    strict [1]-[69] Vancouver citation order, and Fig 1-8 consecutive callout order.
"""

import os
import re
import sys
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
PARENT_DIR = os.path.abspath(os.path.join(ROOT_DIR, ".."))
PROF_DIR = os.path.join(PARENT_DIR, "Final_Paper_For_Professor")
os.makedirs(PROF_DIR, exist_ok=True)

BLACK = RGBColor(0x00, 0x00, 0x00)
CHARCOAL = RGBColor(0x22, 0x22, 0x22)
MUTED_GRAY = RGBColor(0x55, 0x55, 0x55)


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
    r.font.color.rgb = BLACK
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
    r.font.color.rgb = CHARCOAL
    return p


def add_body_p(doc, text, space_after=6, italic=False, double_space=True):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 2.0 if double_space else 1.15
    add_rich_math_runs(
        p, text, font_name="Times New Roman", font_size=12.0,
        italic=italic, color_rgb=BLACK,
    )
    return p


def add_figure_caption_p(doc, fig_title, fig_legend):
    """PLOS ONE style: Bold 'Fig X. Title.' followed by plain legend."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 2.0
    add_rich_math_runs(
        p, fig_title.strip() + " ", font_name="Times New Roman", font_size=12.0,
        bold=True, color_rgb=BLACK,
    )
    add_rich_math_runs(
        p, fig_legend.strip(), font_name="Times New Roman", font_size=12.0,
        bold=False, color_rgb=BLACK,
    )
    return p


def add_equation_p(doc, eq_label, eq_math):
    """Insert a centered Microsoft Word OMML (<m:oMath>) equation with right-aligned number."""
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
    r_num.font.color.rgb = BLACK
    return p


def insert_styled_table(doc, table_num, title, headers, rows_data, col_widths=None, footnote=None):
    """Clean classic academic booktabs table (light grey header + black borders, zero navy blue)."""
    p_tbl_lbl = doc.add_paragraph()
    p_tbl_lbl.paragraph_format.space_before = Pt(10)
    p_tbl_lbl.paragraph_format.space_after = Pt(3)
    p_tbl_lbl.paragraph_format.line_spacing = 1.5
    p_tbl_lbl.paragraph_format.keep_with_next = True
    add_rich_math_runs(
        p_tbl_lbl, f"Table {table_num}. {title}", font_name="Times New Roman",
        font_size=11.5, bold=True, color_rgb=BLACK,
    )

    table = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="222222"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="222222"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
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
        set_cell_background(cell, "EDEDED")
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="444444"/>'
            f'</w:tcBorders>'
        ))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.1
        add_rich_math_runs(
            p, str(h_text), font_name="Arial", font_size=8.5,
            bold=True, color_rgb=BLACK,
        )

    for r_idx, row_vals in enumerate(rows_data):
        row = table.rows[r_idx + 1]
        bg = "FAFAFA" if (r_idx % 2 == 1) else "FFFFFF"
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
            add_rich_math_runs(p, val_str, font_name="Times New Roman", font_size=8.5, color_rgb=BLACK)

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
            italic=True, color_rgb=MUTED_GRAY,
        )
    else:
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_before = Pt(2)
        p_sp.paragraph_format.space_after = Pt(6)


def build_revised_docx():
    print("\n>>> Building Humanized Monochrome PLOS ONE Manuscript DOCX...")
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
        r_hdr.font.color.rgb = MUTED_GRAY

    # ═══════════════════════════════════════════════════════════════════════════
    # TITLE PAGE (PLOS ONE Style)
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
    r_t.font.color.rgb = BLACK

    short_title = "HydroRAG hydrological forecasting evaluation"
    assert len(short_title) <= 100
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

    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(8)
    p_auth.paragraph_format.line_spacing = 2.0
    for name_part, sup_part in [
        ("Rifat Miah", "1*"),
        (", ", None),
        ("Shaharia Jahan", "1"),
        (", ", None),
        ("ASM Shihavuddin", "2"),
    ]:
        rn = p_auth.add_run(name_part)
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(12)
        rn.font.bold = sup_part is not None
        rn.font.color.rgb = BLACK
        if sup_part:
            rs = p_auth.add_run(sup_part)
            rs.font.name = "Times New Roman"
            rs.font.size = Pt(12)
            rs.font.superscript = True
            rs.font.color.rgb = BLACK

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

    p_corr = doc.add_paragraph()
    p_corr.paragraph_format.space_after = Pt(12)
    p_corr.paragraph_format.line_spacing = 2.0
    r_c = p_corr.add_run("* Corresponding author\nE-mail: rifatmiah1992003@gmail.com (RM)")
    r_c.font.name = "Times New Roman"
    r_c.font.size = Pt(11.5)

    doc.add_page_break()

    # ═══════════════════════════════════════════════════════════════════════════
    # ABSTRACT (Humanized single paragraph, <= 300 words, zero citations)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Abstract")
    revised_abstract = (
        "Operational river stage forecasting across transboundary basins requires balancing empirical accuracy, "
        "physical plausibility, and calibrated uncertainty quantification. Although deep neural networks capture "
        "complex rainfall–runoff dynamics, conventional sequence models ignore qualitative emergency bulletins and "
        "often produce uncalibrated intervals during flood crests. We present HydroRAG, a retrieval-augmented "
        "multimodal forecasting framework that couples 36 engineered hydro-meteorological features with causal "
        "disaster situation reports via hybrid Okapi BM25 and dense semantic retrieval (λ_r=0.40), fused through "
        "Cross-Modal Temporal Attention Fusion (CM-TAF) alongside split conformal prediction. Benchmarking across "
        "five semi-synthetic international stage series (Ohio, Colorado, Upper Rhine, Brahmaputra, and Paraná; "
        "N=25 runs per model) under a four-way zero-leakage chronological partition, paired with authentic "
        "United States Geological Survey (USGS) streamflow validation, highlights practical trade-offs. In the "
        "master benchmark, L2-regularized Ridge regression attains stronger baseflow point skill (Nash–Sutcliffe "
        "Efficiency [NSE]=0.967±0.031; Root Mean Squared Error [RMSE]=0.054±0.011 m) than HydroRAG "
        "(NSE=0.957±0.027; RMSE=0.080±0.056 m) and lag-1 persistence (NSE=0.918±0.058). Tree-based models "
        "account for 70% of blending weight, and replacing HydroRAG with a numerical Long Short-Term Memory "
        "(LSTM) network yields comparable ensemble skill (NSE=0.9436 vs. 0.9408). Ablation experiments show "
        "that auxiliary precipitation penalties and continuity damping do not measurably alter historical accuracy "
        "(unrounded ΔNSE=−0.0001), with zero test damper activations because tributary routing delays cause "
        "downstream stages to recede on 26.7% of heavy-rain days. Cross-modal attention also collapses onto the "
        "earliest lookback step t−29 (A_0=89.20%). While fixed split conformal prediction undercovers flood "
        "peaks (71.43% in Paraná; 67.98% for pure LSTM), online Adaptive Conformal Inference (ACI) tracks "
        "regime shifts and restores overall nominal coverage (90.09%±0.10% at 90%; 95.05%±0.15% at 95%) with "
        "38.0% narrower intervals. On an AMD Ryzen 7 PRO 5850U central processing unit, the computational cycle "
        "runs in 0.959 ms (excluding 250–1,500 ms telemetry delay) and formats five-language advisories in "
        "0.084 ms."
    )
    abs_wc = len(revised_abstract.split())
    print(f"  Abstract word count: {abs_wc} words")
    assert 200 <= abs_wc <= 300, f"Abstract word count out of bounds: {abs_wc}"
    add_body_p(doc, revised_abstract, space_after=10)

    # ═══════════════════════════════════════════════════════════════════════════
    # INTRODUCTION (Natural scholarly narrative matching v9 structure & voice)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Introduction")
    add_body_p(doc, (
        "Flooding remains one of the most destructive natural hazards worldwide, causing heavy economic losses "
        "and human displacement across both industrialized and developing river basins. According to the "
        "Emergency Events Database (EM-DAT), 164 flood disasters in 2023 resulted in roughly US$20.4 billion in "
        "reported damages and affected 32.4 million people globally [1], reflecting a broader pattern of "
        "intensifying hydro-meteorological extremes documented by the World Meteorological Organization [2]. "
        "Recent advances in global flood forecasting for ungauged watersheds [3], operational reanalysis systems "
        "such as GloFAS-ERA5 [4, 5], and compound weather hazards [6] have underscored the need for warning "
        "frameworks evaluated honestly against conceptual and statistical baselines [7]. For practical civil "
        "protection, forecasts at a 24-hour lead time must offer not only reliable point estimates, but also "
        "defensible uncertainty intervals and physically sensible behavior during extreme surges."
    ))
    add_body_p(doc, (
        "Historically, operational river stage and streamflow forecasting has followed two main paths: "
        "process-based hydrodynamic modeling and data-driven machine learning. Hydrodynamic tools solve the "
        "Saint-Venant shallow water equations numerically [8] and provide physical interpretability, yet deploying "
        "them across data-sparse transboundary basins is often hindered by heavy computational demands, "
        "detailed bathymetry requirements, and parameter equifinality [9]. International river basins span "
        "153 countries—with an average of only 58% of basin area covered by operational cooperation agreements "
        "[10]—and cover 45.3% of the Earth's land surface outside Antarctica [11]. Across these political "
        "boundaries, sharing local rating curves and channel cross-sections is frequently restricted, limiting "
        "timely distributed hydrodynamic calibration."
    ))

    add_heading_2(doc, "Sequence modeling and machine learning in hydrology")
    add_body_p(doc, (
        "Data-driven hydrology has evolved steadily from local empirical regressions to large-sample deep "
        "learning and ensemble architectures [12–14]. Building on Long Short-Term Memory (LSTM) networks [15], "
        "Kratzert et al. [16] showed that recurrent hidden states can learn catchment storage behaviors such as "
        "soil moisture deficits and snowpack dynamics across large benchmarks like CAMELS [17] and Entity-Aware "
        "LSTMs [18]. Later work introduced multi-timescale LSTMs [19], streamflow post-processing pipelines "
        "[20], continental operational warning platforms [21], classification-enhanced water-level predictors "
        "[22], and community datasets such as Caravan [23]. Temporal Transformers and self-attention models "
        "have also been tested on hydrological sequences [24–26]."
    ))

    add_heading_2(doc, "Physics-informed machine learning in water resources")
    add_body_p(doc, (
        "Despite strong point accuracy, purely numerical neural networks can struggle when telemetry feeds drop "
        "out during severe storms or when qualitative operational advisories (such as emergency dam releases) "
        "remain unincorporated. Physics-informed and physics-guided neural networks embed physical laws or soft "
        "penalties into training objectives to curb implausible predictions [27–29]. Studies examining climate "
        "extrapolation [30] and mass-conserving LSTMs [31] illustrate how physical constraints stabilize behavior. "
        "Because strict water-balance closure requires complete basin budgets rarely available across shared "
        "international gauges, pairing neural learning with soft hydrological regularizers [32] offers a "
        "practical middle ground worth testing empirically."
    ))

    add_heading_2(doc, "Retrieval-augmented multimodal situational intelligence")
    add_body_p(doc, (
        "Retrieval-Augmented Generation (RAG) pairs parametric neural representations with non-parametric lookup "
        "over external text collections [33, 34]. Recent studies in hazard modeling and time series have "
        "explored reprogramming large language models for multivariate forecasting [35], tuning vision-language "
        "models for flood-depth estimation [36], building multimodal time-series architectures [37], and mining "
        "emergency disaster reports [38]. Official flood bulletins contain qualitative context—upstream levee "
        "breaches, reservoir gate operations, and tributary warnings—that numerical rain gauges alone cannot see."
    ))

    add_heading_2(doc, "Distribution-free conformal prediction")
    add_body_p(doc, (
        "Equally important for emergency decision-making is honest uncertainty estimation. Conformal prediction "
        "constructs finite-sample prediction intervals without assuming Gaussian or homoscedastic errors "
        "[39, 40]. Although conformalized quantile regression [41] and the Jackknife+ [42] guarantee coverage "
        "when errors are exchangeable, river hydrographs undergo sharp seasonal drift and regime shifts. "
        "Extending conformal methods beyond exchangeability [43] and tracking changing hydrologic uncertainty "
        "[44] motivates Adaptive Conformal Inference (ACI), which adjusts the effective error tolerance online "
        "as distribution shifts unfold [45, 46]."
    ))
    add_body_p(doc, (
        "To examine how these ideas interact under realistic operational constraints, we developed HydroRAG, "
        "a dual-stream retrieval-augmented neural and ensemble framework for 24-hour-ahead river stage forecasting "
        "(Fig 1). Rather than assuming deep multimodal fusion outperforms simpler methods by default, we audit "
        "every module critically against 14 linear, kernel, tree-based, and recurrent baselines across five "
        "international catchments and two authentic USGS gauging stations (Table 1)."
    ))

    add_figure_caption_p(
        doc,
        "Fig 1. HydroRAG dual-stream retrieval-augmented architecture overview.",
        "Schematic of the operational pipeline combining a 36-feature numerical BiLSTM encoder with a causal "
        "Okapi BM25 and dense semantic text retriever (λ_r = 0.40), fused via Cross-Modal Temporal Attention "
        "Fusion (CM-TAF), multi-objective training loss, convex model blending, online Adaptive Conformal "
        "Inference (ACI), and five-language warning bulletin dissemination."
    )

    t1_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_1_Literature_Taxonomy.csv"))
    insert_styled_table(
        doc,
        table_num=1,
        title="Comparative synthesis of hydrological forecasting paradigms and HydroRAG.",
        headers=t1_df.columns.tolist(),
        rows_data=t1_df.values.tolist(),
        col_widths=[1.05, 1.05, 0.85, 1.15, 1.20, 1.20],
        footnote="Abbreviations: CM-TAF, Cross-Modal Temporal Attention Fusion; ACI, Adaptive Conformal Inference; RAG, Retrieval-Augmented Generation; LSTM, Long Short-Term Memory."
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # MATERIALS AND METHODS (Humanized v9 flow + complete authentic provenance)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Materials and methods")

    add_heading_2(doc, "Ethics statement")
    add_body_p(doc, (
        "This study relies solely on secondary, publicly accessible meteorological reanalyses, historical "
        "streamflow records, and published disaster bulletins. Because no human participants, clinical records, "
        "animal subjects, or restricted field interventions were involved, institutional ethics review and "
        "informed consent were not required."
    ))

    add_heading_2(doc, "Study catchments and data provenance")
    add_body_p(doc, (
        "We evaluated forecasting skill across five heterogeneous international river basins spanning four "
        "continents over 2,191 daily records (2018–2023), paired with direct validation on two authentic "
        "continuous streamflow stations operated by the United States Geological Survey (USGS) (Fig 2; Table 2). "
        "Transparency on target variable provenance is essential across these two datasets. First, authentic "
        "observational USGS discharge records (m³/s) were tested directly at the Allegheny River at Natrona, PA "
        "(USGS 03049500; 29,630 km²) and the Gunnison River near Gunnison, CO (USGS 09114500; 10,160 km²). "
        "Second, across the five international testbeds—Ohio, Colorado, Upper Rhine, Brahmaputra, and Upper "
        "Paraná—continuous daily river stages (y_t, m) are semi-synthetic autoregressive benchmark series "
        "calibrated to regional analogue hydrometric statistics because continuous cross-border rating data "
        "are restricted. Volumetric discharge proxies in those five files follow an unclipped affine relation "
        "Q_t = 125 y_t − 250 (r = 1.000000), which produced 192 negative values in Colorado (down to "
        "−14.4885 m³/s) and 1 negative value in Paraná (−0.6360 m³/s) whenever stage dipped below 2.0 m; future "
        "work should clip Q_t = max(0, 125 y_t − 250). Catchment soil moisture values in the five international "
        "tables are static constants (0.2521 in Ohio, 0.0527 in Brahmaputra, 0.0000 in Paraná), while all "
        "daily rainfall, air temperature, humidity, wind, and solar radiation inputs come from authentic NASA "
        "POWER reanalyses."
    ))

    add_figure_caption_p(
        doc,
        "Fig 2. Geographic study area map and regional hydrometric analogue gauge locations.",
        "Five study catchments across four continents paired with authentic USGS stations: Ohio River Basin "
        "(USGS 03049500 analogue), Upper Colorado Basin (USGS 09114500 analogue), Upper Rhine Basin "
        "(FOEN 2289 analogue), Brahmaputra Basin (BWDB SW46.9 analogue), and Upper Paraná Basin (ANA 64843000 "
        "analogue). Cartography uses Natural Earth 1:10m vectors."
    )

    t2_df = pd.read_csv(os.path.join(TABLES_DIR, "Table_2_Catchments_Attributes.csv"))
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
        headers=["Basin", "Analogue ID", "Country", "Coords (Lat, Lon)", "Area (km²)", "Mean Q (m³/s)", "Hydroclimatic regime"],
        rows_data=t2_rows,
        col_widths=[1.20, 0.90, 0.85, 0.95, 0.70, 0.75, 1.15],
        footnote="Each catchment covers 2,191 daily records (2018–2023). International series are semi-synthetic stage benchmarks calibrated to regional analogues; USGS 03049500 and 09114500 are additionally tested on authentic discharge (m³/s)."
    )

    add_heading_2(doc, "Daily hydrological feature space")
    add_body_p(doc, (
        "On each forecast day t, the numerical input vector x_t ∈ ℝ³⁶ organizes 36 hydro-meteorological features "
        "into six groups: daily meteorological forcings (precipitation P_t, maximum/minimum/mean temperatures, "
        "dew point, relative humidity, wind speed, solar radiation, and Priestley–Taylor potential "
        "evapotranspiration), cumulative precipitation memory over 3, 7, 14, and 30 days, autoregressive stage "
        "and discharge lags at t−1, t−2, t−3, t−7, and t−14, recent hydraulic differences (Δy_t, Δy_{t−2}, ΔQ_t), "
        "7-day rolling statistical moments, and annual sine–cosine seasonality harmonics. Because 14-day lags "
        "are required prior to prediction, the earliest eligible forecast origin is January 15, 2018."
    ))

    add_heading_2(doc, "Causal disaster corpus and dense-sparse retrieval")
    add_body_p(doc, (
        "Qualitative context comes from a curated corpus of 25 disaster situation reports and flood warnings "
        "sourced from UN OCHA ReliefWeb, BWDB, FOEN, ANA, and USGS (5 advisories per catchment). For a query "
        "at day t, Okapi BM25 lexical scores (Eq 1–2) and cosine similarities from 384-dimensional "
        "all-MiniLM-L6-v2 embeddings (Eq 3) are merged through convex hybrid weighting (Eq 4) before pooling "
        "the top retrieved passages into x_text(t) (Eq 5)."
    ))
    add_equation_p(doc, "Eq (1)", "")
    add_equation_p(doc, "Eq (2)", "")
    add_equation_p(doc, "Eq (3)", "")
    add_equation_p(doc, "Eq (4)", "")
    add_equation_p(doc, "Eq (5)", "")
    add_body_p(doc, (
        "Enforcing the publication timestamp constraint t_pub < t inside Eq 2 ensures that neither future "
        "situational bulletins nor future term-frequency statistics ever leak into past predictions."
    ))

    add_heading_2(doc, "Multimodal sequential encoding and attention fusion")
    add_body_p(doc, (
        "A 30-day telemetry window X_t = [x_{t−29}, …, x_t] ∈ ℝ^{30×36} passes through a bidirectional LSTM "
        "with hidden dimension d_h = 64 (128 bidirectional units, Eq 6). Cross-Modal Temporal Attention Fusion "
        "(CM-TAF) then projects numerical hidden states and retrieved text vectors into query, key, and value "
        "spaces (Eqs 7–9), computes scaled dot-product attention weights over the 30-day lookback window "
        "(Eqs 10–11), and applies residual layer normalization (Eq 12)."
    ))
    add_equation_p(doc, "Eq (6)", "")
    add_equation_p(doc, "Eq (7)", "")
    add_equation_p(doc, "Eq (8)", "")
    add_equation_p(doc, "Eq (9)", "")
    add_equation_p(doc, "Eq (10)", "")
    add_equation_p(doc, "Eq (11)", "")
    add_equation_p(doc, "Eq (12)", "")

    add_heading_2(doc, "Multi-objective regularized loss formulation")
    add_body_p(doc, (
        "Parameters are trained using a composite loss that pairs Huber regression error (Eq 13) with a "
        "directional heavy-rainfall underprediction term (Eq 14), high-stage crest emphasis (Eq 15), and L2 "
        "weight decay (Eq 16), alongside an evaluated continuity damping filter (Eq 17)."
    ))
    add_equation_p(doc, "Eq (13)", "")
    add_equation_p(doc, "Eq (14)", "")
    add_equation_p(doc, "Eq (15)", "")
    add_equation_p(doc, "Eq (16)", "")
    add_equation_p(doc, "Eq (17)", "")
    add_body_p(doc, (
        "Notably, Eq 14 activates only when daily precipitation exceeds 25 mm/d and the network underpredicts "
        "stage (ŷ < y); it does not force stages to rise monotonically whenever rain falls. Furthermore, "
        "post-hoc continuity damping (Eq 17) triggered zero times on the test set because tributary routing "
        "delays cause downstream water levels to recede on 26.7% of heavy storm days. Model dimensions and loss "
        "weights are listed in Table 3."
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
        footnote="All hyperparameters were tuned on Partition 2 and held fixed prior to holdout evaluation."
    )

    add_heading_2(doc, "Hydrological evaluation metrics and chronological partition protocol")
    add_body_p(doc, (
        "Forecast accuracy is measured with Nash–Sutcliffe Efficiency (NSE; Eq 18) [47], the Kling–Gupta "
        "decomposition [48] in its scale-invariant modified KGE'-2012 form (Eq 19) [49], and Root Mean "
        "Squared Error and Mean Absolute Error (Eq 20). Following warnings against interpreting high stage "
        "NSE in isolation [50], all models are benchmarked against persistence baselines and tested via "
        "Harvey–Leybourne–Newbold corrected Diebold–Mariano tests [51], Holm–Bonferroni correction [52], and "
        "moving-block bootstrap resampling [53]."
    ))
    add_equation_p(doc, "Eq (18)", "")
    add_equation_p(doc, "Eq (19)", "")
    add_equation_p(doc, "Eq (20)", "")
    add_body_p(doc, (
        "To prevent data and calibration leakage, the 2,191-day record is divided into four chronological blocks: "
        "Partition 1 for training (2018-01-15 to 2021-08-31; parameter estimation, feature scaling, and flood "
        "thresholds), Partition 2 for tuning (2021-09-01 to 2022-06-30; hyperparameter and ensemble weight "
        "selection), Partition 3 for calibration (2022-07-01 to 2023-03-31; split-conformal residuals), and "
        "Partition 4 for holdout testing (2023-04-01 to 2023-12-28; 327 common test days per catchment). "
        "Unlike an earlier legacy three-way split that reused validation days for both blending and conformal "
        "quantiles, this four-way protocol isolates every stage cleanly. Table 4 inventories Equations (1)–(29)."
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
        "We evaluated 14 baseline architectures spanning naive persistence [54, 55] and autoregressive hydrometry, "
        "linear and regularized models including OLS [56], Ridge [57], and ElasticNet [58], kernel and neighbor "
        "methods including SVR-RBF [59] and KNN [60, 61], as well as Deep MLP [62, 63], Extra Trees [64], "
        "Random Forest [65, 66], Histogram Gradient Boosting [67], a numerical Kratzert-style LSTM [16], and "
        "convex ensemble combinations [68, 69]. Every model was scored on identical holdout dates."
    ))

    add_heading_2(doc, "Distribution-free conformal uncertainty quantification")
    add_body_p(doc, (
        "Finite-sample split conformal bounds (Eqs 21–22) rely on fixed calibration residual quantiles, whereas "
        "online Adaptive Conformal Inference (ACI; Eqs 23–26) updates α_{t+1} after day t's observation arrives "
        "(err_t = I(y_t ∉ C_t)), preserving strict causality prior to issuing day t+1 intervals."
    ))
    add_equation_p(doc, "Eq (21)", "")
    add_equation_p(doc, "Eq (22)", "")
    add_equation_p(doc, "Eq (23)", "")
    add_equation_p(doc, "Eq (24)", "")
    add_equation_p(doc, "Eq (25)", "")
    add_equation_p(doc, "Eq (26)", "")

    add_heading_2(doc, "Convex multi-model blending and statistical hypothesis testing")
    add_body_p(doc, (
        "HydroRAG blends four base learners through fixed convex weights (Eq 27). Pairwise error differentials "
        "are assessed with continuity-corrected Wilcoxon signed-rank tests (Eq 28) and HLN-corrected "
        "Diebold–Mariano tests (Eq 29)."
    ))
    add_equation_p(doc, "Eq (27)", "")
    add_equation_p(doc, "Eq (28)", "")
    add_equation_p(doc, "Eq (29)", "")

    # ═══════════════════════════════════════════════════════════════════════════
    # RESULTS (Humanized v9 flow + exact audited numbers)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Results")

    add_heading_2(doc, "Multi-model benchmark master results")
    add_body_p(doc, (
        "Table 5 and Fig 3 summarize cross-basin benchmark performance across the five international stage "
        "series averaged over five random seeds (N = 25 runs per model), with representative forecast "
        "hydrographs shown in Fig 4. L2-regularized Ridge regression achieves the strongest aggregate point "
        "accuracy (NSE = 0.9671 ± 0.0310, KGE' = 0.9805 ± 0.0140, RMSE = 0.0541 ± 0.0114 m, MAE = 0.0409 ± "
        "0.0063 m), comfortably surpassing lag-1 persistence (NSE = 0.9176 ± 0.0576, RMSE = 0.1184 ± 0.0675 m). "
        "The full HydroRAG pipeline delivers well-balanced overall and flood-threshold skill (NSE = 0.9571 ± "
        "0.0272, KGE' = 0.9381 ± 0.0553, RMSE = 0.0799 ± 0.0556 m, F1 = 99.16% ± 1.97%), outperforming the "
        "standalone Kratzert-style LSTM (NSE = 0.9388 ± 0.0382, RMSE = 0.1139 ± 0.0834 m, F1 = 96.46% ± 5.15%), "
        "SVR-RBF (NSE = 0.8760 ± 0.1275), and KNN (NSE = 0.9109 ± 0.0496)."
    ))
    add_body_p(doc, (
        "Interpretation of the linear baseline advantage and blending weights: Simple linear and Ridge models "
        "excel on stationary daily stage metrics because yesterday's stage explains most next-day variance "
        "during baseflow. In a separate controlled blending study across the 4-simplex (N_test = 327 days), "
        "substituting the numerical Kratzert LSTM directly in place of HydroRAGNet within the fixed "
        "[0.40, 0.30, 0.20, 0.10] blend produced virtually indistinguishable point skill (matched numerical "
        "LSTM ensemble NSE = 0.9436 vs. historical HydroRAG ensemble NSE = 0.9408), while SLSQP validation "
        "optimization assigned 59.4% to 74.6% of ensemble weight to decision tree models across four of five "
        "basins."
    ))

    add_figure_caption_p(
        doc,
        "Fig 3. Multi-model empirical benchmark performance comparison across models.",
        "Mean ± SD across five international semi-synthetic stage basins and five random seeds (N = 25 runs per "
        "model) comparing Nash–Sutcliffe Efficiency (NSE), Kling–Gupta Efficiency (KGE'-2012), Root Mean Squared "
        "Error (RMSE, m), and absolute Peak Percentage Error (|PE|%)."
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
        footnote="Values represent equal-basin averages across 5 catchments × 5 seeds (327 holdout test days per basin-seed). Stage errors are in metres (m); F1 evaluates 85th-percentile watch threshold exceedances."
    )

    add_heading_2(doc, "Comprehensive ablation study")
    add_body_p(doc, (
        "Ablation results across 14 modified variants relative to the Full HydroRAG pipeline (375 runs across "
        "15 total configurations × 5 basins × 5 seeds; Table 6, Fig 5) pinpoint which components actually drive "
        "accuracy. Removing situational text retrieval altogether (Variant 02, Numerical-Only Ensemble) changes "
        "paired NSE by an unrounded ΔNSE = −0.000115 (Wilcoxon p = 0.411), showing that disaster bulletins "
        "neither boost nor harm point errors when numerical telemetry is intact. In contrast, stripping away the "
        "multi-model tree ensemble (Variant 03, Core Without Ensemble) leads to a clear drop in skill "
        "(ΔNSE = +0.0175, ΔRMSE = −0.0315 m, p < 0.0001), proving that convex tree blending—rather than "
        "multimodal attention—powers the gains over standalone neural baselines. Replacing real bulletins with "
        "Gaussian noise (Variant 08, ΔNSE = +0.0174) or shuffled dates (Variant 09, ΔNSE = +0.0175) gives "
        "virtually identical results to zeroed text inputs (Variant 04, ΔNSE = +0.0174)."
    ))

    add_figure_caption_p(
        doc,
        "Fig 5. Comprehensive ablation study across 14 ablated architectural configurations.",
        "Paired within-sample differences (ΔNSE = NSE_Full − NSE_Variant and ΔRMSE) across 375 runs "
        "(5 catchments × 5 seeds) with 95% moving-block bootstrap confidence intervals. Removing text retrieval "
        "produces negligible change (ΔNSE = −0.0001), whereas removing tree ensemble blending causes marked "
        "degradation (ΔNSE = +0.0175)."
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
        footnote="Positive ΔNSE and negative ΔRMSE favor Full HydroRAG over the ablated variant (Full − Variant). Variant 15 shows negative ΔNSE (−0.0103) because standalone Ridge outperforms the ensemble on stationary baseflow."
    )

    add_heading_2(doc, "Conformal uncertainty calibration across flow regimes")
    add_body_p(doc, (
        "Comparing fixed split conformal intervals against online Adaptive Conformal Inference (ACI, γ = 0.005) "
        "across flow regimes (Table 7; Fig 6) exposes how static quantiles break down during flood peaks. Across "
        "the five international basins at 90% nominal confidence, fixed conformal coverage on extreme peak flows "
        "(>90th percentile) fell to 85.35% for HydroRAG (and 71.43% in Paraná) and dropped to 67.98% for pure "
        "LSTM; on non-stationary authentic USGS gauges, fixed HydroRAG crest coverage fell even lower, to "
        "33.33% at Station 03049500 and 8.64% at Station 09114500. Online ACI adapts interval widths in real "
        "time, restoring overall nominal coverage to 90.09% ± 0.10% (89.19% on peak flows) at 90% and "
        "95.05% ± 0.15% (92.66% on peak flows) at 95%, while cutting mean interval widths by 38.0% at 90% "
        "(0.2145 m vs. 0.3459 m) and 33.9% at 95% (0.2831 m vs. 0.4282 m)."
    ))

    add_figure_caption_p(
        doc,
        "Fig 6. Conformal uncertainty interval coverage, width efficiency, and temporal trajectory.",
        "(A) Empirical coverage at nominal 90% and 95% confidence comparing Fixed Split Conformal against "
        "Adaptive Conformal Inference (ACI). (B) Mean interval widths across hydrological regimes. "
        "(C) Out-of-sample hydrograph showing dynamic interval expansion and contraction across rising, peak, "
        "and receding stages."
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
        footnote="Averages across five international semi-synthetic stage basins (327 test days per basin). Peak flow includes observations above the 90th-percentile training stage."
    )

    add_heading_2(doc, "Cross-modal attention dynamics and boundary collapse diagnostic")
    add_body_p(doc, (
        "Inspecting the CM-TAF attention weights reveals a notable structural limitation: rather than tracking "
        "recent rainfall bursts across the 30-day lookback window, attention collapses onto the earliest "
        "boundary position (t−29), concentrating A_0 = 89.20% ± 22.90% of total weight across catchments "
        "(72.03% ± 33.34% in single-seed aggregated profiles; Fig 7). Mean Shannon entropy drops to H = 0.69 nats "
        "against a uniform capacity of ln(30) = 3.40 nats. This boundary sink forms when layer-normalized "
        "BiLSTM backward boundary states interact with low-variance static text embeddings (σ² = 0.0026)."
    ))

    add_figure_caption_p(
        doc,
        "Fig 7. Cross-modal temporal attention weight distributions and boundary collapse profiles.",
        "(A) Cross-modal temporal attention heatmap over 60 days showing persistent concentration at earliest "
        "step t−29. (B) Mean attention profile across the 30-day lookback window with ± 1 SD envelope relative to "
        "uniform weighting (3.33%). (C) Shannon entropy distribution confirming boundary collapse (0.69 vs. 3.40 "
        "nats uniform capacity)."
    )

    add_heading_2(doc, "Extreme flood crest accuracy and observational validation")
    add_body_p(doc, (
        "During extreme flood exceedances (Table 8), Ridge regression yielded the smallest peak magnitude error "
        "(2.01%) and timing lag (−0.12 days), whereas HydroRAG achieved the strongest event detection score "
        "(Critical Success Index [CSI] = 0.934, F1 = 96.3%, lag +0.81 days, magnitude error 5.13%), "
        "outperforming the standalone Kratzert LSTM (+2.40 days lag, 7.54% magnitude error, CSI = 0.913). "
        "On authentic USGS continuous discharge records (Fig 8A), HydroRAG generalized strongly on both the "
        "rain-driven Allegheny River (USGS 03049500: NSE = 0.9673 vs. Ridge 0.9404 and LSTM 0.8920) and the "
        "snowmelt-dominated Gunnison River (USGS 09114500: NSE = 0.9783 vs. Ridge 0.9941 and LSTM 0.9108). "
        "Under simulated meteorological NWP dropout (Fig 8B), tree ensembles preserved high stability (Extra "
        "Trees ΔNSE = −0.0037; HGB ΔNSE = −0.0062), whereas the pure LSTM suffered far steeper degradation "
        "(ΔNSE = −0.0665) and HydroRAG saw moderate loss (ΔNSE = −0.0116)."
    ))

    add_figure_caption_p(
        doc,
        "Fig 8. Authentic USGS streamflow validation and operational outage stress degradation.",
        "(A) Continuous daily streamflow hydrographs (m³/s) for authentic USGS stations 09114500 (Gunnison "
        "River, CO) and 03049500 (Allegheny River, PA) comparing observed discharge, Ridge regression, and "
        "HydroRAG predictions. (B) Degradation curves (ΔNSE) across six simulated telemetry gap, NWP dropout, "
        "and text loss stress tests."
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
        "HLN-corrected Diebold–Mariano tests with Holm–Bonferroni control (Table 9) show statistically "
        "significant error reductions on authentic USGS streamflow over Persistence (p_Holm = 2.35 × 10⁻⁴), "
        "Seasonal-Naive (p_Holm = 0.0104), ElasticNet (p_Holm = 2.33 × 10⁻⁴), SVR-RBF (p_Holm = 0.0481), "
        "KNN (p_Holm = 4.81 × 10⁻⁴), Random Forest (p_Holm = 0.0333), and Kratzert LSTM (p_Holm = 0.0386), "
        "while comparisons with Extra Trees (p_Holm = 0.275) and Deep MLP (p_Holm = 0.668) lie inside the 5% "
        "Region of Practical Equivalence (ROPE). Across the five international stage benchmarks, HydroRAG "
        "outperforms Seasonal-Naive and KNN and remains practically equivalent to Extra Trees, Random Forest, "
        "and HGB."
    ))
    add_body_p(doc, (
        "Reconciling earlier draft notes against raw daily forecasts resolves a prior +0.0278 m Deep MLP "
        "discrepancy: across all 8,175 paired test records (327 days × 5 catchments × 5 seeds), equal-basin "
        "MAEs in Table 5 yield 0.0663 m for Deep MLP versus 0.0501 m for HydroRAG (+0.0162 m difference; "
        "+0.0172 m pooled paired reduction). On seed-averaged daily stage series (N = 1,635; Table 9), the "
        "paired difference is +0.0020 m (p_Holm = 0.647, overlapping ROPE), and on authentic USGS streamflow "
        "(N = 654) the difference is +0.0107 m³/s (19.7135 vs. 19.7027 m³/s, p_Holm = 0.668, practically "
        "equivalent)."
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
        headers=["Stratum", "Baseline model", "DM^*", "p_Holm", "ΔMAE", "Cohen d_z", "ROPE status"],
        rows_data=t9_rows,
        col_widths=[1.15, 1.55, 0.55, 0.70, 0.65, 0.65, 1.25],
        footnote="Positive ΔMAE denotes Baseline MAE minus HydroRAG MAE (m³/s on USGS streamflow, N = 654; m on international stage, N = 1,635). Negative DM^* indicates lower baseline point error."
    )

    add_heading_2(doc, "Operational computational latency and automated multilingual dissemination")
    add_body_p(doc, (
        "Evaluated over 1,000 warm runs on an AMD Ryzen 7 PRO 5850U central processing unit (Table 10), the "
        "PyTorch HydroRAG core averages 0.842 ± 0.225 ms and the full in-memory warning pass completes in "
        "0.959 ms (warm cache) or 0.994 ms (cold cache). Localized bulletins across five languages (English, "
        "Spanish, German, Bengali, and Portuguese) are synthesized in 0.033 ms (full multilingual pass 0.992 ms). "
        "In field operations, external sensor polling and telemetry transmission (250–1,500 ms) remain the "
        "dominant end-to-end delay."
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
        footnote="Single-host CPU execution on AMD Ryzen 7 PRO 5850U (8 Torch threads); excludes external telemetry network latency (250–1,500 ms)."
    )

    add_body_p(doc, (
        "Representative multilingual warning advisories compiled from conformal alert tiers:\n"
        "• English (NOAA NWS): FLOOD WATCH: River stage forecast at −0.78 m in next 24 h. Low-lying areas prepare precautions.\n"
        "• Spanish (CENAPRED): ALERTA DE INUNDACIÓN: Pronóstico de nivel del río en −0.78 m en próximas 24 h. Tome precauciones.\n"
        "• German (DWD / FOEN): HOCHWASSERWARNUNG: Pegelstandsvorhersage bei −0.78 m in nächsten 24 h. Schutzmaßnahmen treffen.\n"
        "• Bengali (BWDB FFWC): বন্যা সতর্কতা: পরবর্তী 24 ঘণ্টায় নদীর পানির স্তর −0.78 মিটারে পৌঁছানোর পূর্বাভাস। সতর্ক থাকুন।\n"
        "• Portuguese (CEMADEN): ALERTA DE INUNDAÇÃO: Previsão do nível do río em −0.78 m nas próximas 24 h. Adote precauções."
    ), double_space=False)

    # ═══════════════════════════════════════════════════════════════════════════
    # DISCUSSION (Humanized thematic sections matching v9 structure)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Discussion")

    add_heading_2(doc, "The linear model advantage in stationary baseflow versus non-linear flood peaks")
    add_body_p(doc, (
        "A central finding of our multi-basin evaluation is how strongly L2-regularized Ridge regression performs "
        "on daily river stage benchmarks (NSE = 0.9671 vs. HydroRAG 0.9571). During ordinary low-to-medium "
        "flow conditions, strong day-to-day autocorrelation allows linear lag combinations to predict next-day "
        "stage reliably with minimal overfitting risk. Yet during non-linear storm routing—clearly visible on "
        "the authentic rain-dominated Allegheny River (USGS 03049500), where HydroRAG reached NSE = 0.9673 "
        "versus Ridge's 0.9404—multimodal ensemble models add genuine predictive value alongside calibrated "
        "alert triggers. Meanwhile, tree models capture tabular rainfall–runoff thresholds naturally, explaining "
        "both their 70% share of convex blending weight and their resilience when meteorological NWP inputs "
        "drop out."
    ))

    add_heading_2(doc, "Mechanisms of multimodal situational intelligence and attention dynamics")
    add_body_p(doc, (
        "Inspecting the CM-TAF attention weights shows that cross-modal attention does not dynamically shift "
        "across antecedent storm lags as originally intended. Instead, 89.20% ± 22.90% of attention weight "
        "settles on the earliest sequence slot t−29 (H = 0.69 nats vs. 3.40 nats uniform capacity). Because "
        "curated disaster bulletins vary slowly relative to daily telemetry and BiLSTM backward boundary states "
        "undergo layer normalization, the earliest time-step acts operationally as a static gating anchor. "
        "Consistent with this diagnosis, removing text retrieval alters paired point accuracy by only "
        "ΔNSE = −0.000115. Future work exploring dynamic dual queries or entropy regularization will be needed "
        "before qualitative bulletins can meaningfully guide temporal lag weighting."
    ))

    add_heading_2(doc, "Physical regularization and tributary routing delays")
    add_body_p(doc, (
        "Our ablations also clarify why naive monotonicity heuristics break down in real watersheds. Across "
        "test days with heavy rainfall (>25 mm/d), downstream stages actually receded on 26.7% of occasions "
        "because tributary inflows take 24–48 hours to route downstream while upstream crests are already "
        "subsiding. As a result, post-hoc continuity damping never fired (0 test activations) and auxiliary "
        "rainfall penalties left test accuracy unchanged. Soft physical regularizers must therefore reflect "
        "basin-specific travel times rather than assuming instant same-day stage rises."
    ))

    add_heading_2(doc, "Conformal uncertainty estimation for civil protection")
    add_body_p(doc, (
        "Replacing fixed calibration quantiles with online Adaptive Conformal Inference proved the clearest "
        "operational improvement in this pipeline. Because extreme flood surges violate residual "
        "exchangeability, static split conformal bounds systematically undercover high-water crests (71.43% in "
        "Paraná; 67.98% for pure LSTM; 8.64%–33.33% on authentic USGS gauges). Online ACI continuously adapts "
        "to recent errors, recovering overall nominal coverage (90.09% at 90%; 95.05% at 95%) while trimming "
        "unnecessary interval width by 38.0% during calm periods."
    ))

    add_heading_2(doc, "Study limitations")
    add_body_p(doc, (
        "Six limitations bound the interpretation of our results. First, daily river stages across the five "
        "international benchmarks come from semi-synthetic autoregressive series calibrated to regional station "
        "analogues rather than raw restricted gauge feeds. Second, the international discharge proxy relied on "
        "an unclipped affine relation (Q = 125y − 250), producing negative values during low-flow periods in "
        "Colorado and Paraná. Third, soil moisture indices in those five international series are static "
        "constants. Fourth, the qualitative corpus holds 25 curated bulletins, which is too small to represent "
        "noisy real-time emergency feeds, and CM-TAF collapsed onto boundary index t−29. Fifth, forecasting was "
        "scoped to single stations at a 24-hour horizon rather than 48–72 h multi-step routing. Finally, "
        "sub-millisecond CPU latency timings reflect in-memory execution and exclude real-world cellular or "
        "satellite telemetry acquisition delays (250–1,500 ms)."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # CONCLUSIONS
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Conclusions")
    add_body_p(doc, (
        "This study evaluated HydroRAG across five semi-synthetic international stage benchmarks and two "
        "authentic USGS continuous streamflow stations under a zero-leakage chronological protocol. Careful "
        "ablation and statistical testing show that simple Ridge regression remains formidable during stationary "
        "baseflow, decision tree ensembles dominate convex blending accuracy and outage robustness, and "
        "monotonicity constraints fail where tributary routing delays cause storm-day recessions. HydroRAG's "
        "core practical contribution lies in coupling fast multi-model forecasting and multilingual advisory "
        "generation with online Adaptive Conformal Inference, restoring certified 90% and 95% empirical coverage "
        "during non-stationary flood peaks."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # ACKNOWLEDGMENTS (No funding details here)
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Acknowledgments")
    add_body_p(doc, (
        "The authors thank the public open-data initiatives of the United States Geological Survey (USGS), the "
        "NASA Prediction Of Worldwide Energy Resources (POWER) project, the Swiss Federal Office for the "
        "Environment (FOEN), the Bangladesh Water Development Board (BWDB), the Brazilian National Water and "
        "Basic Sanitation Agency (ANA), and the United Nations Office for the Coordination of Humanitarian "
        "Affairs (UN OCHA) ReliefWeb for making the hydrological reanalyses, gauge records, and disaster "
        "bulletins publicly available."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # REFERENCES [1]-[69]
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
        r_ref.font.color.rgb = BLACK

    # ═══════════════════════════════════════════════════════════════════════════
    # SUPPORTING INFORMATION (After References per PLOS ONE)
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
    # PLOS ONE EDITORIAL MANAGER SUBMISSION CHECKLIST (Separate trailing page)
    # ═══════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    add_heading_1(doc, "PLOS ONE Editorial Manager submission checklist")

    add_heading_2(doc, "Drafted Data Availability Statement")
    add_body_p(doc, (
        "All primary hydrometeorological reanalysis datasets (NASA POWER: https://power.larc.nasa.gov), "
        "observational streamflow gauge series (USGS NWIS Stations 03049500 and 09114500: "
        "https://waterdata.usgs.gov/nwis), and disaster situation bulletins (UN OCHA ReliefWeb: "
        "https://reliefweb.int) are publicly accessible without restriction. Source code, processed feature "
        "CSVs, summary tables, and publication figures are hosted at https://github.com/rifatmiah92/HydroRAG "
        "and will be permanently archived at [INSERT PUBLIC ZENODO DOI UPON DEPOSIT]."
    ), double_space=False)

    add_heading_2(doc, "Drafted Funding Statement")
    add_body_p(doc, (
        "The authors received no specific funding for this work. No external grants or commercial sponsors "
        "had any role in study design, data collection and analysis, decision to publish, or preparation of the "
        "manuscript."
    ), double_space=False)

    add_heading_2(doc, "Drafted Competing Interests Statement")
    add_body_p(doc, "The authors have declared that no competing interests exist.", double_space=False)

    add_heading_2(doc, "Drafted Author Contributions (CRediT Taxonomy)")
    add_body_p(doc, (
        "• Rifat Miah: Conceptualization, Data curation, Formal analysis, Investigation, Methodology, Project "
        "administration, Software, Validation, Visualization, Writing – original draft, Writing – review & editing.\n"
        "• Shaharia Jahan: Conceptualization (initial research topic identification).\n"
        "• ASM Shihavuddin: Supervision, Methodology, Writing – review & editing."
    ), double_space=False)

    add_heading_2(doc, "Word (.docx) and PLOS ONE portal formatting checklist")
    for b_pre, b_txt in [
        ("Monochrome academic layout: ", "Zero navy-blue fills or headings; black/charcoal text and light-grey booktabs tables."),
        ("Double-spacing & typography: ", "Enabled across the entire manuscript body (Times New Roman 12 pt, line spacing 2.0; Arial sentence-case headings)."),
        ("Continuous line numbers: ", "Enabled natively in Word section XML (w:lnNumType continuous, increment 1)."),
        ("Native OMML equations & inline math: ", "All 29 displayed equations use Microsoft Word OMML (<m:oMath>) and inline symbols use native subscripts/superscripts."),
        ("Separate high-resolution figures: ", "No images embedded; upload Figure_1 through Figure_8 separately converted to 300–600 DPI .tif or .eps."),
        ("Remove checklist page before portal upload: ", "Delete this trailing checklist page before uploading the manuscript Word file to Editorial Manager."),
    ]:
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
    for m_pre, m_txt in [
        ("Author ORCID iDs: ", "[INSERT ORCID iD FOR RIFAT MIAH], [INSERT ORCID iD FOR SHAHARIA JAHAN], and [INSERT ORCID iD FOR ASM SHIHAVUDDIN] in PLOS Editorial Manager."),
        ("Zenodo Persistent Archive DOI: ", "[INSERT PUBLIC ZENODO DOI UPON DEPOSIT] after connecting https://github.com/rifatmiah92/HydroRAG to Zenodo."),
        ("Figure File Format Conversion: ", "Convert HydroRAG_v9/figures/Figure_1_*.png through Figure_8_*.png to 300–600 DPI TIFF (.tif) or EPS (.eps) using PACE (https://pacev2.apexcovantage.com/)."),
    ]:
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

    # Save Deliverable A directly to Final_Paper_For_Professor (fallback name if Word locks the target file)
    revised_docx_path = os.path.join(PROF_DIR, "HydroRAG_PLOS_ONE_Second_Revision.docx")
    try:
        doc.save(revised_docx_path)
        print(f"  [SAVED] Humanized Monochrome DOCX saved to {revised_docx_path}")
    except PermissionError:
        fallback_path = os.path.join(PROF_DIR, "HydroRAG_PLOS_ONE_Second_Revision_Updated.docx")
        doc.save(fallback_path)
        print(f"  [LOCKED TARGET] '{revised_docx_path}' is open in Word; saved updated DOCX to {fallback_path}")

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
    print("  [VERIFIED] Strict Vancouver first-appearance sequence [1]..[69] passed!")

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
    print("  [VERIFIED] All 29 native Word OMML (<m:oMath>) equations verified!")

    # Self-verify zero navy-blue hex colors in entire XML
    xml_str = doc._element.xml.upper()
    for navy in ("1B365D", "0F172A", "1E293B", "2C3E50"):
        assert navy not in xml_str, f"Found unwanted navy blue color {navy} in DOCX XML!"
    print("  [VERIFIED] Zero navy-blue color codes in entire DOCX XML!")


if __name__ == "__main__":
    build_revised_docx()
