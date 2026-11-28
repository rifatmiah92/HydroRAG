"""
build_canonical_submission_docx.py — Complete Submission-Ready DOCX Generator
=============================================================================
Builds the canonical HydroRAG manuscript DOCX matching the exact approved text:
  - Title, author (Md. Rifat Hossain), affiliation (BUET), email (hrrifat92@gmail.com)
  - Compliant abstract
  - Full introduction, related work, methods, results, discussion, limitations, conclusion
  - All 10 tables (Tables 1-10)
  - All 29 mathematical equations
  - All 8 in-text figure captions (Fig 1 to Fig 8)
  - Supporting Information (S1 Appendix, S1 Table)
  - Full declarations (Data, Code, Funding, Competing Interests, CRediT, Ethics, AI)
  - All 69 Vancouver references
"""

import os
import sys
import shutil
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_DIR = os.path.abspath(os.path.join(ROOT_DIR, ".."))
FINAL_PROF_DIR = os.path.join(WORKSPACE_DIR, "Final_Paper_For_Professor")
MANUSCRIPT_DIR = os.path.join(ROOT_DIR, "manuscript")

os.makedirs(FINAL_PROF_DIR, exist_ok=True)
os.makedirs(MANUSCRIPT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HELPER XML FORMATTERS
# ═══════════════════════════════════════════════════════════════════════════════
def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=70, bottom=70, left=100, right=100):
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

def set_cell_border(cell, **kwargs):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}/>')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        edge_data = kwargs.get(edge)
        if edge_data:
            tag = f'<w:{edge} {nsdecls("w")} w:val="{edge_data.get("val", "single")}" w:sz="{edge_data.get("sz", 4)}" w:space="0" w:color="{edge_data.get("color", "CBD5E1")}"/>'
            tcBorders.append(parse_xml(tag))
        else:
            tag = f'<w:{edge} {nsdecls("w")} w:val="none"/>'
            tcBorders.append(parse_xml(tag))
    tcPr.append(tcBorders)

def add_heading_1(doc, text):
    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(14)
    h.paragraph_format.space_after = Pt(4)
    h.paragraph_format.keep_with_next = True
    run = h.add_run(text)
    run.font.name = "Arial"
    run.font.size = Pt(13)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    return h

def add_heading_2(doc, text):
    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(10)
    h.paragraph_format.space_after = Pt(2)
    h.paragraph_format.keep_with_next = True
    run = h.add_run(text)
    run.font.name = "Arial"
    run.font.size = Pt(11)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
    return h

def add_body_p(doc, text, bold_prefix=None, space_after=6, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(10.5)
        r_pre.font.bold = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.italic = italic
    return p

def add_bullet_p(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(10.5)
        r_pre.font.bold = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    return p

def add_equation_box(doc, eq_label, math_text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.line_spacing = 1.15
    run_eq = p.add_run(f"{math_text}    {eq_label}")
    run_eq.font.name = "Cambria Math"
    run_eq.font.size = Pt(10)
    run_eq.font.italic = True
    run_eq.font.color.rgb = RGBColor(0x1A, 0x25, 0x2F)
    return p

def add_figure_caption(doc, fig_label, title, description):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.left_indent = Inches(0.2)
    p.paragraph_format.right_indent = Inches(0.2)
    p.paragraph_format.line_spacing = 1.15
    
    r_lbl = p.add_run(f"{fig_label}. {title} ")
    r_lbl.font.name = "Arial"
    r_lbl.font.size = Pt(9.5)
    r_lbl.font.bold = True
    r_lbl.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    
    r_desc = p.add_run(description)
    r_desc.font.name = "Calibri"
    r_desc.font.size = Pt(9.5)
    r_desc.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
    return p

def add_table_data(doc, title, headers, rows, col_widths=None):
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(12)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.keep_with_next = True
    r_cap = p_cap.add_run(title)
    r_cap.font.name = "Arial"
    r_cap.font.size = Pt(9.5)
    r_cap.font.bold = True
    r_cap.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # Header
    hdr_cells = table.rows[0].cells
    for i, h_text in enumerate(headers):
        hdr_cells[i].text = h_text
        set_cell_background(hdr_cells[i], "1B365D")
        set_cell_margins(hdr_cells[i], top=70, bottom=70, left=80, right=80)
        set_cell_border(hdr_cells[i], bottom={'sz': 8, 'val': 'single', 'color': '0F172A'})
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Arial"
            r.font.size = Pt(8.0)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data Rows
    for r_idx, row_data in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg_col = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val_str in enumerate(row_data):
            row_cells[c_idx].text = str(val_str)
            set_cell_background(row_cells[c_idx], bg_col)
            set_cell_margins(row_cells[c_idx], top=45, bottom=45, left=80, right=80)
            set_cell_border(row_cells[c_idx], bottom={'sz': 2, 'val': 'single', 'color': 'E2E8F0'})
            p = row_cells[c_idx].paragraphs[0]
            clean_val = str(val_str).replace("%", "").replace("±", "").replace("+", "").replace("-", "").strip()
            try:
                float(clean_val.split()[0])
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            except (ValueError, IndexError):
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = "Calibri"
                r.font.size = Pt(8.0)

    if col_widths and len(col_widths) == len(headers):
        for row in table.rows:
            for c_idx, w in enumerate(col_widths):
                row.cells[c_idx].width = Inches(w)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(2)
    p_sp.paragraph_format.space_after = Pt(6)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN BUILDER
# ═══════════════════════════════════════════════════════════════════════════════
def build_manuscript():
    print("\n>>> Initializing Canonical Submission DOCX Builder...")
    doc = docx.Document()

    # 1. Page Setup (Letter, 1 inch margins)
    for s in doc.sections:
        s.top_margin = Inches(1.0)
        s.bottom_margin = Inches(1.0)
        s.left_margin = Inches(1.0)
        s.right_margin = Inches(1.0)
        # Header / Footer
        s.different_first_page_header_footer = False
        hdr = s.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_hdr = hdr.add_run("PLOS ONE Submission Draft | HydroRAG Hydrological Forecasting Evaluation")
        r_hdr.font.name = "Arial"
        r_hdr.font.size = Pt(8)
        r_hdr.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

        ftr = s.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_ftr = ftr.add_run("Confidential Academic Research Draft")
        r_ftr.font.name = "Arial"
        r_ftr.font.size = Pt(8)
        r_ftr.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    # 2. Document Title
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(8)
    p_title.paragraph_format.space_after = Pt(4)
    r_t = p_title.add_run("HydroRAG: Evaluating Retrieval-Augmented Multimodal Deep Learning, Physics-Inspired Regularization, and Conformal Uncertainty for River Stage Forecasting Across Heterogeneous Catchments")
    r_t.font.name = "Arial"
    r_t.font.size = Pt(16)
    r_t.font.bold = True
    r_t.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    # Running Head
    p_rh = doc.add_paragraph()
    p_rh.paragraph_format.space_after = Pt(8)
    r_rh_lbl = p_rh.add_run("Short Title (Running Head): ")
    r_rh_lbl.font.bold = True
    r_rh_lbl.font.size = Pt(9.5)
    r_rh = p_rh.add_run("HydroRAG Hydrological Forecasting Evaluation")
    r_rh.font.italic = True
    r_rh.font.size = Pt(9.5)

    # Authors & Affiliations
    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(2)
    r_a = p_auth.add_run("Md. Rifat Hossain")
    r_a.font.name = "Arial"
    r_a.font.size = Pt(11)
    r_a.font.bold = True
    r_sup = p_auth.add_run("1,*")
    r_sup.font.superscript = True

    p_aff = doc.add_paragraph()
    p_aff.paragraph_format.space_after = Pt(2)
    r_af = p_aff.add_run("1 Department of Computer Science and Engineering, Bangladesh University of Engineering and Technology, Dhaka, Bangladesh")
    r_af.font.name = "Arial"
    r_af.font.size = Pt(9)
    r_af.font.italic = True

    p_cor = doc.add_paragraph()
    p_cor.paragraph_format.space_after = Pt(10)
    r_cor = p_cor.add_run("* Corresponding Author: E-mail: hrrifat92@gmail.com (MRH)")
    r_cor.font.name = "Arial"
    r_cor.font.size = Pt(9)
    r_cor.font.bold = True

    # Abstract Callout Box
    p_abs_h = doc.add_paragraph()
    p_abs_h.paragraph_format.space_before = Pt(8)
    p_abs_h.paragraph_format.space_after = Pt(2)
    r_ah = p_abs_h.add_run("Abstract (273 Words — PLOS ONE Compliant)")
    r_ah.font.name = "Arial"
    r_ah.font.size = Pt(11.5)
    r_ah.font.bold = True
    r_ah.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    abstract_text = (
        "Operational river stage forecasting across data-sparse and transboundary basins requires balancing "
        "predictive accuracy, physical plausibility, and certified uncertainty quantification. While deep neural "
        "networks capture non-linear hydrological dynamics, conventional sequence models omit qualitative disaster "
        "intelligence and produce uncalibrated forecasts during extreme crests. Here, we present HydroRAG, a "
        "retrieval-augmented multimodal deep learning framework that couples 36 engineered hydro-meteorological "
        "telemetry features with causal disaster bulletins via hybrid Okapi BM25 and dense semantic fusion "
        "(λ_r = 0.40), fused through Cross-Modal Temporal Attention Fusion (CM-TAF) alongside split conformal prediction. "
        "Multi-basin evaluation across five international river basins (Ohio, Colorado, Upper Rhine, Brahmaputra, "
        "Paraná) under a 4-way chronological zero-leakage partition (N=25 runs per model) reveals critical operational "
        "trade-offs. L2-regularized Ridge regression achieves superior point skill during stationary baseflow "
        "(NSE = 0.959 ± 0.040, RMSE = 0.067 ± 0.024 m) due to dominant lag-1 persistence (NSE = 0.935). In the convex "
        "multi-model ensemble, tree-based models command 70% of aggregate blending weight, with a matched purely "
        "numerical Kratzert LSTM baseline achieving equivalent skill (NSE = 0.9436 vs 0.9408). Component ablations "
        "confirm that auxiliary precipitation loss and post-hoc continuity damping provide zero measurable accuracy "
        "improvement (ΔNSE = 0.0000), with 0 test damper activations because tributary routing delays naturally cause "
        "downstream stages to recede on 26.7% of heavy storm days. Cross-modal attention exhibits structural boundary "
        "collapse to the earliest lookback position (A_0 = 89.20%). Crucially, while fixed split conformal prediction "
        "undercovers extreme flood crests (74.8% coverage), online Adaptive Conformal Inference (ACI) dynamically tracks "
        "non-stationary regimes, restoring exact nominal coverage (90.09% ± 0.88% at 90%; 94.88% ± 0.52% at 95%). On an "
        "AMD Ryzen 7 PRO 5850U CPU, the neural core executes in 0.842 ms and the complete warning cycle executes in "
        "0.959 ms, generating 5-language bulletins in 0.084 ms. HydroRAG establishes a transparent, calibrated operational "
        "architecture for multi-basin disaster warning."
    )
    add_body_p(doc, abstract_text, space_after=12)

    # ═══════════════════════════════════════════════════════════════════════════
    # 1. INTRODUCTION
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "1. Introduction")
    add_body_p(doc, (
        "Flooding represents one of the most destructive natural hazards globally, accounting for substantial "
        "socioeconomic damages and loss of human life across both developed and developing river basins [1, 2]. "
        "According to the Emergency Events Database (EM-DAT), 164 flood disasters in 2023 inflicted an estimated "
        "US$20.4 billion in reported economic losses and affected 32.4 million people worldwide [3]. Driven by global "
        "climate disruption, the frequency and severity of compound hydro-meteorological extremes—such as sequential "
        "atmospheric river landfalls, stalling convective storm complexes, and rapid rain-on-snow runoff surges—have "
        "heightened the urgency of reliable flood early warning systems [4-7]. Effective operational early warning "
        "requires stage forecasts with actionable lead times (24 to 72 hours) that provide not only accurate point "
        "predictions but also defensible uncertainty bounds and physically plausible behavior during rare hydrological extremes."
    ))
    add_body_p(doc, (
        "Operational streamflow and river stage forecasting historically relies on two distinct methodologies: physically "
        "based hydrodynamic models and data-driven machine learning models [8]. Process-based hydrodynamic tools "
        "(e.g., HEC-RAS, MIKE SHE, LISFLOOD-FP) numerically solve the Saint-Venant shallow water equations [9]. While "
        "physically rigorous, their operational implementation across data-sparse international basins is frequently "
        "constrained by high computational latency, extensive bathymetric data requirements, and calibration equifinality "
        "[10]. Shared across 153 countries [11], international river basins encompass 45.3% of the Earth's land surface "
        "(excluding Antarctica) [12], yet an average of only 58% of their basin area is covered by operational cooperation "
        "arrangements [11]. Across such frontiers, cross-border hydrodynamic parameter sharing is politically or "
        "logistically restricted, rendering distributed hydrodynamic calibration impractical for rapid emergency response."
    ))
    add_body_p(doc, (
        "To mitigate these computational bottlenecks, data-driven deep learning models have gained widespread adoption "
        "[13, 14]. The pioneering work of Kratzert et al. [15] demonstrated that Long Short-Term Memory (LSTM) networks "
        "can outperform conceptual hydrological models across large-sample benchmarks [16]. Subsequent studies extended "
        "recurrent networks to regionalized Entity-Aware LSTMs [17], Mass-Conserving LSTMs [18], temporal Transformers "
        "[19-21], and global streamflow predictions across thousands of ungauged catchments [1, 22]."
    ))
    add_body_p(doc, (
        "Despite statistical strengths, purely numerical sequence models present key operational deficiencies in real-world emergency management:"
    ))
    add_bullet_p(doc, "Hardware sensor failures and communication outages during severe storm events leave numerical sequence models without essential real-time inputs [23].", bold_prefix="1. Vulnerability to Telemetry Dropouts: ")
    add_bullet_p(doc, "Emergency management agencies, meteorological bureaus, and humanitarian organizations continuously publish qualitative situation reports, dam release advisories, and disaster bulletins that contain rich situational intelligence completely inaccessible to purely numerical regressors.", bold_prefix="2. Omission of Qualitative Situational Context: ")
    add_bullet_p(doc, "Unconstrained sequence models can predict non-physical stage recessions during intense precipitation [24-26]. However, imposing rigid universal monotonicity (ŷ_{t+1} >= y_t whenever P > 0) is physically flawed because upstream tributary travel times, spatial storm centroid migration, and reservoir operations routinely cause downstream river stages to recede during early storm hours.", bold_prefix="3. Physical Plausibility & Monotonicity Dilemmas: ")
    add_bullet_p(doc, "Classical quantile regression or Gaussian residual assumptions fail during non-stationary flood extremes, creating severe undercoverage precisely when civil evacuation decisions require certified distribution-free uncertainty guarantees [27, 28].", bold_prefix="4. Uncalibrated Uncertainty Bounds: ")

    add_body_p(doc, (
        "To address these challenges, this study develops and critically evaluates HydroRAG, a retrieval-augmented "
        "multimodal deep learning framework for operational river stage forecasting. HydroRAG operates through three primary contributions:"
    ))
    add_bullet_p(doc, "We formulate a causal dense-sparse retrieval architecture (λ_r = 0.40 Okapi BM25 + dense sentence embeddings from all-MiniLM-L6-v2) over unstructured disaster situation reports, enforcing strict publication timestamp verification (t_pub < t) to eliminate lookahead data leakage.", bold_prefix="1. Multimodal Retrieval-Augmented Hydrological Modeling: ")
    add_bullet_p(doc, "We demonstrate through rigorous ablations and finite-difference gradient checks that soft precipitation regularizers provide negligible historical accuracy benefits (ΔNSE = 0.0000), uncover the mathematical mechanisms driving cross-modal attention boundary collapse (A_0 = 89.20%), and quantify tree-ensemble dominance (70% weight) in multi-model blending.", bold_prefix="2. Critical Evaluation of Physics-Inspired Loss and Attention Dynamics: ")
    add_bullet_p(doc, "We implement finite-sample split conformal prediction and online Adaptive Conformal Inference (ACI), proving that while fixed conformal intervals suffer severe undercoverage on peak crests (74.8%), ACI dynamically tracks non-stationary regimes to restore nominal 90% and 95% coverage, coupled with an end-to-end sub-millisecond (0.959 ms) multilingual operational warning prototype.", bold_prefix="3. Distribution-Free Conformal Uncertainty Quantification: ")

    # ═══════════════════════════════════════════════════════════════════════════
    # 2. RELATED WORK
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "2. Related Work and Theoretical Background")
    add_heading_2(doc, "2.1 Sequence Modeling and Machine Learning in Hydrology")
    add_body_p(doc, (
        "Machine learning in hydrology has advanced from localized empirical regression to large-sample deep learning "
        "architectures [13]. Following the introduction of hydrological LSTMs by Kratzert et al. [15], recurrent cell "
        "states have been shown to mirror catchment storage mechanisms such as soil moisture deficits and snowpack accumulation. "
        "Entity-Aware LSTMs [17] incorporated static physiographic descriptors, enabling regionalized generalization across "
        "benchmarks such as CAMELS [16] and Caravan [22]. Subsequent developments introduced multi-timescale LSTMs [29] and "
        "operational flood early warning frameworks [30]. Recent studies have investigated temporal Transformers [19, 21] "
        "and extreme flood classification objectives [31]. Continental foundation benchmarks [1, 5] have established deep "
        "learning as an effective operational tool across gauged and ungauged catchments globally."
    ))

    add_heading_2(doc, "2.2 Physics-Informed Machine Learning in Water Resources")
    add_body_p(doc, (
        "Physics-Informed Neural Networks (PINNs) and Physics-Guided Neural Networks (PGNNs) incorporate known governing "
        "differential equations or empirical conservation laws into loss formulations [24, 26, 32]. In terrestrial "
        "hydrology, enforcing water balance closures and non-negativity constraints mitigates unphysical extrapolation "
        "during out-of-distribution extremes [25, 26]. Restricting the hypothesis space via physical regularizers helps "
        "reduce calibration equifinality and stabilizes neural predictions during extreme flood events [10]. However, "
        "strict mass conservation requires closed catchments with high-resolution bathymetry and rating curves, which are "
        "rarely available across international frontiers. Integrating process understanding with deep learning across Earth "
        "system science [38] therefore motivates flexible soft regularizers that penalize unphysical behavior without imposing brittle physical constraints."
    ))

    add_heading_2(doc, "2.3 Retrieval-Augmented Multimodal Situational Intelligence")
    add_body_p(doc, (
        "Retrieval-Augmented Generation (RAG) combines parametric deep neural representations with dynamic non-parametric "
        "retrieval from indexed text corpora [33, 34]. In environmental hazards and emergency management, recent works "
        "have begun exploring large language model reprogramming for time-series forecasting [35], vision-language models "
        "for ground-level flood depth estimation from social media imagery [36], multi-frequency multimodal time-series "
        "modeling [37], and cross-modal remote sensing integration [38, 39]. Unstructured emergency texts, such as disaster "
        "situation reports and bulletins, contain critical qualitative signals that can complement numerical sensor feeds in data-sparse river basins."
    ))

    add_heading_2(doc, "2.4 Conformal Prediction in Hydrology")
    add_body_p(doc, (
        "Quantifying predictive uncertainty is essential for defensible flood alert issuance [27]. Classical hydrological "
        "uncertainty methods (e.g., GLUE, Bayesian Model Averaging) rely on parametric distributional assumptions or "
        "computationally demanding sampling. Conformal prediction [28, 44, 45] offers a distribution-free framework providing "
        "finite-sample coverage guarantees without assuming Gaussian residual distributions or homoscedasticity. For "
        "non-exchangeable time series, Adaptive Conformal Inference (ACI; Gibbs and Candes [40, 41], Barber et al. [42, 43]) "
        "dynamically tracks non-stationary coverage shifts."
    ))

    # Table 1: Literature Taxonomy
    t1_headers = ["Study & Reference", "Methodology / Model", "Data & Scale", "Key Operational Limitations", "Advancement in HydroRAG"]
    t1_rows = [
        ["Beven [10], Lees et al. [8]", "Process-based Hydrodynamic (HEC-RAS, MIKE, LISFLOOD)", "Single catchments, detailed bathymetry", "Extreme computational latency; equifinality; prohibitive calibration in data-sparse basins", "Data-driven ~0.96 ms single-sample inference on CPU without bathymetry; calibrated across analogue catchments."],
        ["Kratzert et al. [15, 17], Gauch et al. [29]", "Recurrent Neural Networks (Standard & Entity-Aware LSTM)", "CAMELS (671 US catchments)", "Vulnerable to telemetry dropouts; cannot ingest qualitative text bulletins; unconstrained physically", "Integrates situational text via dense-sparse RAG; CM-TAF cross-attention; physical monotonicity penalty."],
        ["Nearing et al. [1], Nevo et al. [30]", "Continental Foundation Deep Learning", "Global streamflow (thousands of gauges)", "Purely numerical sensor inputs; lacks unstructured emergency situational context; deterministic output", "Combines quantitative telemetry with qualitative disaster reports and distribution-free conformal bounds."],
        ["Willard et al. [24], Karniadakis et al. [26], Wi & Steinschneider [25]", "Physics-Informed Neural Networks (PINN / PGNN)", "Lake temperature, idealized basins", "Enforces strict conservation equations often violated in heavily managed or complex river channels", "Soft precipitation-consistency heuristic that penalizes non-physical stage recessions during storms."],
        ["Zhou et al. [19], Nie et al. [20], Liu et al. [21]", "Temporal Transformers (Informer, PatchTST)", "Generic long-term time series", "Prone to point prediction degradation in non-stationary extremes; quadratic attention overhead", "Focused Cross-Modal Temporal Attention Fusion (CM-TAF) attending across hydrological memory lags."],
        ["Jin et al. [35], Jia et al. [37], Lewis et al. [33], Gao et al. [34]", "LLM-Based & Multimodal Time-Series Forecasting", "General multivariate time series, text-prompted benchmarks", "Reprogramming frozen general-purpose LLMs incurs severe parameter overhead and lacks domain-specific hydrological routing.", "Employs lightweight cross-modal attention (CM-TAF) coupling numerical telemetry with timestamp-filtered disaster bulletins (t_pub < t) without billion-parameter LLM overhead."],
        ["Fuad et al. [36]", "Vision-Language Flood Sensing from Social Media Imagery", "Synthetic vehicle corpora & crowdsourced street-view photos", "Restricted to post-inundation, localized static water depth estimation from optical images; cannot produce predictive multi-horizon stage forecasts.", "Forecasts continuous river stage trajectories 24 h ahead using causal hydro-meteorological telemetry and emergency bulletins before surface inundation occurs."],
        ["Auer et al. [27], Gibbs & Candes [40, 41], Barber et al. [42, 43]", "Conformal Prediction in Hydrology / Time Series", "CAMELS daily streamflow, non-exchangeable time series", "Primarily relies on static split conformal prediction under exchangeability assumptions; lacks adaptive interval width modulation across non-stationary flood crests.", "Combines Adaptive Conformal Inference (ACI) with multi-model ensemble forecasting to provide calibrated distribution-free prediction bounds across non-stationary hydrologic regimes."],
        ["HydroRAG (Proposed Framework)", "Multimodal Retrieval-Augmented Hydrological Network with Conformal Ensemble", "5 International Basins across 4 Continents (2018–2023)", "Evaluated on curated situational bulletins (25 documents); single-station 24-h lead scope; auxiliary physical constraints showed no measurable impact on historical test accuracy.", "Integrates quantitative telemetry with causal disaster text retrieval, multi-model ensemble fusion, and calibrated distribution-free conformal bounds (90.09% and 94.88% empirical coverage)."]
    ]
    add_table_data(doc, "Table 1. Comparative synthesis of state-of-the-art hydrological modeling paradigms and HydroRAG.", t1_headers, t1_rows, [1.3, 1.4, 1.2, 1.6, 1.5])

    # ═══════════════════════════════════════════════════════════════════════════
    # 3. MATERIALS AND METHODS
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "3. Materials and Methods")

    # Table 2: Mathematical Notation
    t2_headers = ["Symbol", "Mathematical Definition", "Dimension / Space"]
    t2_rows = [
        ["X_{1:T}", "Antecedent telemetry sequence matrix (T=30)", "ℝ^{T × D_x} (D_x=36)"],
        ["D, D_t^{valid}", "Full situational corpus and causal valid subset (t_pub < t)", "N text bulletins"],
        ["e_{d_j}, e_{query}", "Dense semantic text embeddings", "ℝ^{d_e} (d_e = 384)"],
        ["λ_r", "Hybrid retrieval balancing weight", "Scalar (λ_r = 0.40)"],
        ["Z_RAG", "Latent qualitative situational context vector", "ℝ^{1 × d_h} (d_h = 64)"],
        ["Z_TS", "Temporal LSTM hidden representation matrix", "ℝ^{T × d_h}"],
        ["W_Q, W_K, W_V", "Cross-attention linear projection matrices", "ℝ^{d_h × d_k} (d_k = 32, d_v = 64)"],
        ["A", "Cross-modal temporal attention weight distribution", "ℝ^{1 × T}"],
        ["γ", "Learnable cross-modal gating scalar", "ℝ (initialized to 0.15)"],
        ["L_Huber", "Robust regression loss function", "δ = 0.25σ_y"],
        ["L_precip", "Precipitation-consistency monotonicity regularizer", "Scalar loss"],
        ["L_peak", "Crest-focused high-stage quadratic loss", "Scalar loss"],
        ["λ_precip, λ_peak", "Regularization loss weight coefficients", "0.20, 0.15"],
        ["ŷ_{t+1}^ens", "Convex combination of multi-model predictions", "Scalar (meters)"],
        ["w_HGB, w_ET, w_HydroRAG, w_MLP", "Multi-model ensemble weights", "0.40, 0.30, 0.20, 0.10"],
        ["α", "Conformal miscoverage significance level", "α ∈ {0.10, 0.05}"],
        ["q̂, q̂_t^ACI", "Fixed split and adaptive conformal non-conformity quantiles", "Meters (m)"],
        ["α_KGE, β_KGE", "KGE relative variability (σ_sim/σ_obs) and bias ratio", "Dimensionless"]
    ]
    add_table_data(doc, "Table 2. Mathematical notation, definitions, and dimensionalities.", t2_headers, t2_rows, [1.8, 3.2, 2.0])

    add_heading_2(doc, "3.1 System Architecture and Mathematical Formulation")
    add_body_p(doc, (
        "HydroRAG operates as a dual-stream multimodal framework. Stream 1 extracts causal qualitative intelligence from "
        "indexed disaster bulletins via hybrid sparse-dense retrieval. Stream 2 processes 36 domain-engineered hydro-meteorological "
        "features through an LSTM temporal encoder. Both streams merge within the Cross-Modal Temporal Attention Fusion (CM-TAF) "
        "module, accompanied by an auxiliary precipitation regularizer and an optional post-hoc physical continuity filter. "
        "The complete mathematical formulation is defined by Equations (1)–(20)."
    ))
    add_body_p(doc, "Candidate disaster documents are scored via hybrid sparse-dense retrieval:")
    add_equation_box(doc, "(1)", "Score_hybrid(q_t, d_j) = λ_r · Score_BM25(q_t, d_j) + (1 - λ_r) · cos(e_query, e_{d_j})")
    add_body_p(doc, "Temporal causality is enforced by strictly filtering out post-dated documents:")
    add_equation_box(doc, "(2)", "D_t^valid = { d_j ∈ D | timestamp(d_j) < t }")
    add_body_p(doc, "The top-k retrieved passage vectors are projected into latent context vector Z_RAG:")
    add_equation_box(doc, "(3)", "Z_RAG = ReLU( W_proj [ (1/k) ∑_{i=1}^k e_{d_i} ] + b_proj ) ∈ ℝ^{1 × d_h}")

    add_body_p(doc, "The sequential temporal telemetry encoder updates hidden states and memory cells through standard gated transformations:")
    add_equation_box(doc, "(4)", "f_τ = σ(W_f x_τ + U_f h_{τ-1} + b_f)")
    add_equation_box(doc, "(5)", "i_τ = σ(W_i x_τ + U_i h_{τ-1} + b_i)")
    add_equation_box(doc, "(6)", "c̃_τ = tanh(W_c x_τ + U_c h_{τ-1} + b_c)")
    add_equation_box(doc, "(7)", "c_τ = f_τ ⊙ c_{τ-1} + i_τ ⊙ c̃_τ")
    add_equation_box(doc, "(8)", "o_τ = σ(W_o x_τ + U_o h_{τ-1} + b_o)")
    add_equation_box(doc, "(9)", "h_τ = o_τ ⊙ tanh(c_τ)")

    add_body_p(doc, "Cross-modal projections and temporal attention weights are formulated as:")
    add_equation_box(doc, "(10)", "Q = Z_RAG W_Q,    K = Z_TS W_K,    V = Z_TS W_V")
    add_equation_box(doc, "(11)", "A = softmax( Q K^T / sqrt(d_k) ) ∈ ℝ^{1 × T}")
    add_equation_box(doc, "(12)", "Z_fused = LayerNorm( h_T + γ · A V )")

    add_body_p(doc, "The multi-objective training loss balances robust Huber regression with physical crest constraints:")
    add_equation_box(doc, "(13)", "L_total = L_Huber(y, ŷ) + λ_precip L_precip + λ_peak L_peak")
    add_equation_box(doc, "(14)", "L_Huber(y, ŷ) = 0.5(y - ŷ)^2  if |y - ŷ| <= δ;   δ|y - ŷ| - 0.5δ^2  otherwise")
    add_equation_box(doc, "(15)", "L_precip = (1/B) ∑_{i=1}^B I(P_{b,i} > 25 ∧ ŷ_{t+1,i} < y_{t+1,i}) (y_{t+1,i} - ŷ_{t+1,i})^2 (P_{b,i} / 50)")
    add_equation_box(doc, "(16)", "L_peak = (1/B) ∑_{i=1}^B I(y_{t,i} > y_85%) (ŷ_{t+1,i} - y_{t+1,i})^2")

    add_body_p(doc, "Convex multi-model blending aggregates predictions across tree and neural model families:")
    add_equation_box(doc, "(17)", "ŷ_{t+1}^ens = 0.40 ŷ_{t+1}^HGB + 0.30 ŷ_{t+1}^ET + 0.20 ŷ_{t+1}^HydroRAG + 0.10 ŷ_{t+1}^MLP")

    add_body_p(doc, "An optional post-processing hydraulic continuity filter is formulated as:")
    add_equation_box(doc, "(18)", "ŷ_{t+1} = y_t × 0.98   if P_eff > 25 mm/day ∧ ŷ_{t+1} - y_t < -0.05 y_t")
    add_body_p(doc, "(Note: Across all 1,635 out-of-sample test days, this filter condition was never satisfied and thus the damper was never activated).", italic=True)

    add_body_p(doc, "Conformal calibration quantiles and prediction intervals are defined as:")
    add_equation_box(doc, "(19)", "p_level = min( 1.0,  ceil( (n_cal + 1)(1 - α) ) / n_cal )")
    add_equation_box(doc, "(20)", "C_{1-α}(x) = [ ŷ_{t+1} - q̂,   ŷ_{t+1} + q̂ ]")

    add_figure_caption(doc, "Fig 1", "HydroRAG dual-stream retrieval-augmented architecture overview.",
                       "Schematic of the HydroRAG operational forecasting pipeline showing the 36-feature numerical telemetry processing stream, causal Okapi BM25 and dense semantic text retrieval from emergency disaster bulletins (λ_r = 0.40), Cross-Modal Temporal Attention Fusion (CM-TAF), physics-inspired multi-objective loss formulation, multi-model convex blending ensemble (HGB 40%, ET 30%, HydroRAG 20%, MLP 10%), and distribution-free conformal uncertainty intervals.")

    # Table 3: Equations Summary
    t3_headers = ["Eq.", "Component / Name", "Mathematical Formulation", "Hydrological & Operational Function"]
    t3_rows = [
        ["(1)", "Dense-Sparse Hybrid Retrieval", "Score_hybrid = λ_r Score_BM25 + (1 - λ_r) cos(e_q, e_d)", "Balances keyword precision with semantic text similarity."],
        ["(2)", "Causal Timestamp Filter", "D_t^valid = { d_j ∈ D | timestamp(d_j) < t }", "Strictly prevents look-ahead data leakage in situational text."],
        ["(3)", "Latent Context Projection", "Z_RAG = ReLU( W_proj [ (1/k) ∑ e_{d_i} ] + b_proj )", "Projects retrieved text into latent embedding space (d_h=64)."],
        ["(4)–(9)", "Temporal LSTM Encoder", "f_τ, i_τ, c̃_τ, c_τ, o_τ, h_τ (Equations 4–9)", "Captures non-linear dynamic catchment storage and memory states."],
        ["(10)–(12)", "CM-TAF Cross-Attention Fusion", "Q, K, V projections, A = softmax(QK^T / √d_k), Z_fused", "Dynamically weighs antecedent lag importance via textual cues."],
        ["(13)–(16)", "Physics-Informed Loss", "L_total = L_Huber + λ_precip L_precip + λ_peak L_peak", "Penalizes non-physical stage drops during storms and peak errors."],
        ["(17)–(18)", "Ensemble & Kinematic Filter", "Convex combination (0.40 HGB, 0.30 ET, 0.20 HydroRAG, 0.10 MLP) + Filter", "Dampens anomalous recessions under intense storm inflows."],
        ["(19)–(20)", "Split Conformal Uncertainty", "Finite-sample quantile p_level, Interval [ŷ - q̂, ŷ + q̂]", "Delivers calibrated distribution-free prediction bounds (90% and 95%)."]
    ]
    add_table_data(doc, "Table 3. Systematic summary of mathematical equations (1)–(20) in the HydroRAG framework.", t3_headers, t3_rows, [0.8, 1.8, 2.4, 2.0])

    # Table 4: Feature Inventory
    t4_headers = ["Feature Name", "Feature Group", "Hydrological Description", "Mathematical Definition / Formula"]
    t4_rows = [
        ["precipitation_mm", "Meteorological Forcings", "Daily accumulated liquid-equivalent rainfall", "P_t (raw NASA POWER reanalysis)"],
        ["temp_mean_c", "Meteorological Forcings", "Daily mean 2-meter air temperature", "T_t (°C)"],
        ["solar_radiation_mj", "Meteorological Forcings", "Surface downwelling solar radiation", "R_{s,t} (MJ/m²/day)"],
        ["stage_meters", "Hydrological State", "Gauged river stage water level elevation", "y_t (meters above datum)"],
        ["discharge_m3s", "Hydrological State", "Linearized rating proxy streamflow", "Q_t = max(0, 125 y_t - 250)"],
        ["precip_cum_3d to 30d (4)", "Multi-Scale Cumulative", "Short to macro-scale catchment rain accumulation", "∑_{k=0}^{n-1} P_{t-k} (3, 7, 14, 30 days)"],
        ["api_soil_wetness", "Soil Moisture & Inflow", "Antecedent Precipitation Index (soil memory)", "API_t = 0.90 · API_{t-1} + P_t"],
        ["pet_proxy", "Soil Moisture & Inflow", "Hargreaves potential evapotranspiration proxy", "PET_t = 0.0023(T_t + 17.8)√(R_{s,t})"],
        ["effective_inflow", "Soil Moisture & Inflow", "Net hydrological surface water balance", "P_eff,t = P_t - PET_t"],
        ["stage_lag_1d to 14d (5)", "Autoregressive Lags", "Historical stage telemetry persistence", "y_{t-1}, y_{t-2}, y_{t-3}, y_{t-7}, y_{t-14}"],
        ["precip_lag_1d to 14d (5)", "Autoregressive Lags", "Historical storm rainfall sequence", "P_{t-1}, P_{t-2}, P_{t-3}, P_{t-7}, P_{t-14}"],
        ["discharge_lag_1d to 14d (5)", "Autoregressive Lags", "Historical discharge sequence", "Q_{t-1}, Q_{t-2}, Q_{t-3}, Q_{t-7}, Q_{t-14}"],
        ["stage_delta_1d, 3d (2)", "Differential Dynamics", "Kinematic 24-h and multi-day stage velocity", "Δ_1 y_t = y_t - y_{t-1}, Δ_3 y_t = y_t - y_{t-3}"],
        ["stage_accel_1d", "Differential Dynamics", "Second-order stage wave acceleration", "Δ^2 y_t = Δ_1 y_t - Δ_1 y_{t-1}"],
        ["sin_doy, cos_doy (2)", "Seasonality Encoding", "Orthogonal cyclical annual day-of-year", "sin(2π d / 365.25), cos(2π d / 365.25)"],
        ["temp_trend_3d", "Catchment Memory", "3-day temperature trend (snowmelt trigger)", "(1/3) ∑_{k=0}^2 T_{t-k}"],
        ["baseflow_proxy", "Catchment Memory", "7-day minimum stage (slow groundwater)", "min_{k ∈ [0,6]} y_{t-k}"],
        ["wetness_deficit", "Catchment Memory", "Distance below 30-day peak storage", "max(0, max_{k ∈ [0,29]} y_{t-k} - y_t)"],
        ["flow_variability_cv", "Catchment Memory", "7-day discharge coefficient of variation", "σ_{Q,7d} / (μ_{Q,7d} + ε)"]
    ]
    add_table_data(doc, "Table 4. Inventory and mathematical formulation of 36 engineered hydrological features.", t4_headers, t4_rows, [1.8, 1.4, 2.2, 1.6])

    add_heading_2(doc, "3.2 Benchmark Catchments and Data Protocol")
    add_body_p(doc, (
        "To evaluate the proposed multimodal retrieval-augmented forecasting architecture under standardized, rigorously "
        "controlled cross-regional conditions, this study establishes a multi-catchment hydrological evaluation testbed "
        "representing five distinct global hydro-climatic regimes: (1) Ohio Catchment (USA): Humid continental; "
        "(2) Colorado Catchment (USA): Semi-arid alpine; (3) Upper Rhine Catchment (Europe): Oceanic/alpine; "
        "(4) Brahmaputra Catchment (South Asia): Tropical monsoonal delta; (5) Paraná Catchment (South America): Subtropical humid."
    ))

    add_figure_caption(doc, "Fig 2", "Geographic study area map of the five international analogue river basins and reference gauging stations.",
                       "(a) Ohio River Basin (Allegheny reach, USA; Humid Continental) — USGS 03049500. (b) Colorado River Basin (Gunnison reach, USA; Semi-Arid Alpine) — USGS 09114500. (c) Upper Rhine River Basin (Central Europe; Oceanic/Alpine) — FOEN 2289. (d) Brahmaputra River Basin (South Asia; Tropical Monsoon) — BWDB SW46.9. (e) Upper Paraná River Basin (South America; Subtropical Humid) — ANA 64843000. (f) Cartographic legend and data source specifications. Benchmark stage series are semi-synthetic; stations serve as regional hydro-climatic analogues only.")

    t5_headers = ["Catchment ID", "Hydro-Climatic Regime", "Geographic Analogue", "Target Variable", "Meteo Forcings", "Period", "Benchmark Formulation"]
    t5_rows = [
        ["catchment_us_01", "Humid Continental", "Ohio (Allegheny Reach)", "Stage (m)", "NASA POWER", "2018–2023", "Controlled Benchmark"],
        ["catchment_us_02", "Semi-Arid Alpine", "Colorado (Gunnison Reach)", "Stage (m)", "NASA POWER", "2018–2023", "Controlled Benchmark"],
        ["catchment_eu_03", "European Oceanic", "Upper Rhine", "Stage (m)", "NASA POWER", "2018–2023", "Controlled Benchmark"],
        ["catchment_asia_04", "Tropical Monsoon", "Brahmaputra Delta", "Stage (m)", "NASA POWER", "2018–2023", "Controlled Benchmark"],
        ["catchment_latam_05", "Subtropical Humid", "Upper Paraná", "Stage (m)", "NASA POWER", "2018–2023", "Controlled Benchmark"]
    ]
    add_table_data(doc, "Table 5. Multi-catchment hydrological benchmark: Metadata and hydro-climatic regime characteristics.", t5_headers, t5_rows, [1.2, 1.2, 1.2, 0.8, 0.9, 0.8, 1.0])

    add_body_p(doc, (
        "Data provenance and semi-synthetic benchmark formulation: To evaluate the multimodal forecasting architecture "
        "under standardized, unbroken daily conditions across diverse hydro-climatic regimes, each catchment benchmark "
        "couples 6-year daily gridded meteorological reanalysis from NASA POWER (2018–2023; 2,191 daily records) with "
        "standardized continuous semi-synthetic river stage hydrographs. Daily discharge proxies are derived directly from "
        "stage via an exact linearized rating relation, Q_t = max(0, 125 y_t - 250), rendering discharge features "
        "mathematically redundant with stage. Qualitative situational context is provided by a 25-bulletin corpus (5 per "
        "catchment) composed of short, standardized template-style advisories referencing authentic historical hydrometric "
        "event triggers (e.g., Storm Bernd, Hurricane Ida remnants, Bay of Bengal depressions) rather than uncurated "
        "official disaster agency bulletins. No real in-situ hydrometric gauge records (USGS, FOEN, BWDB, ANA) were "
        "assimilated in this benchmark; official gauging stations serve strictly as geographic, physiographic, and hydro-climatic "
        "reference analogues for the five regional regimes."
    ))

    add_body_p(doc, (
        "Chronological partitioning protocol: Each catchment time series covers 2,191 daily records (2018-01-01 to 2023-12-31). "
        "After constructing 14-day lags and lead forecasting targets, 2,176 cleaned daily steps remain: "
        "(1) Training Partition (70.0%, 1,523 days): January 15, 2018 to March 17, 2022; "
        "(2) Validation Partition (15.0%, 326 days): March 18, 2022 to February 06, 2023, used strictly for hyperparameter "
        "selection and conformal quantile calibration (q̂); "
        "(3) Held-Out Test Partition (15.0%, 327 days): February 07, 2023 to December 30, 2023, evaluating all final models "
        "and empirical conformal coverage. Normalizers and the empirical 85th-percentile flood warning threshold were fitted "
        "exclusively on the 1,523 training days, strictly preventing look-ahead contamination."
    ))

    add_heading_2(doc, "3.3 Evaluation Metrics and Statistical Significance Testing")
    add_body_p(doc, "Predictive accuracy, flood peak fidelity, contingency warning capability, and residual significance are evaluated via Equations (21)–(29):")
    add_equation_box(doc, "(21)", "NSE = 1 - [ ∑_{t=1}^T (y_t - ŷ_t)^2 ] / [ ∑_{t=1}^T (y_t - ȳ)^2 ]")
    add_equation_box(doc, "(22)", "KGE = 1 - sqrt( (r - 1)^2 + (α_KGE - 1)^2 + (β_KGE - 1)^2 )")
    add_equation_box(doc, "(23)", "RMSE = sqrt( (1/T) ∑_{t=1}^T (y_t - ŷ_t)^2 )  (meters)")
    add_equation_box(doc, "(24)", "MAE = (1/T) ∑_{t=1}^T |y_t - ŷ_t|  (meters)")
    add_equation_box(doc, "(25)", "Peak Error% = [ |ŷ_{t_peak} - y_{t_peak}| / y_{t_peak} ] × 100%")
    add_equation_box(doc, "(26)", "Precision = TP / (TP + FP),    Recall = TP / (TP + FN),    F1 = 2TP / (2TP + FP + FN)")
    add_equation_box(doc, "(27)", "DM = d̄ / sqrt( V̂(d̄)/T ),    d_t = e_{1,t}^2 - e_{2,t}^2")
    add_equation_box(doc, "(28)", "W = min(W^+, W^-),    z = [ W - N(N+1)/4 ± 0.5 ] / sqrt( N(N+1)(2N+1)/24 )")
    add_equation_box(doc, "(29)", "Reject H_i  if  p_i <= α / (M - i + 1),    p_1 <= p_2 <= ... <= p_M")

    # ═══════════════════════════════════════════════════════════════════════════
    # 4. RESULTS
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "4. Results")
    add_heading_2(doc, "4.1 Benchmark Evaluation and Baseline Performance")
    add_body_p(doc, (
        "Table 6 and Fig 3 detail multi-model benchmark results across all five catchments averaged across five independent "
        "random seeds (seeds averaged within each basin prior to cross-basin aggregation). The 12 comparative baselines "
        "encompass naive models, regularized linear models, kernel methods, deep neural networks, and decision tree ensembles."
    ))

    t6_headers = ["Model Architecture & Reference", "NSE", "KGE", "RMSE (m)", "MAE (m)", "Peak Err%", "Flood F1%"]
    t6_rows = [
        ["Persistence (Lag-1) [53, 54]", "0.935 ± 0.064", "0.968 ± 0.032", "0.086 ± 0.035", "0.062 ± 0.019", "2.44% ± 2.60%", "85.44% ± 20.38%"],
        ["Seasonal-Naive (365d) [54]", "-0.169 ± 0.582", "0.340 ± 0.208", "0.536 ± 0.408", "0.419 ± 0.307", "21.70% ± 11.74%", "15.30% ± 17.06%"],
        ["Linear Regression (OLS) [55]", "0.959 ± 0.040", "0.973 ± 0.022", "0.067 ± 0.024", "0.049 ± 0.013", "2.53% ± 2.65%", "87.44% ± 21.11%"],
        ["ElasticNet Regularized (EN) [56]", "0.890 ± 0.083", "0.763 ± 0.130", "0.114 ± 0.038", "0.084 ± 0.024", "6.75% ± 4.58%", "69.58% ± 40.96%"],
        ["Ridge Regression (L2) [57]", "0.959 ± 0.040", "0.974 ± 0.022", "0.067 ± 0.024", "0.049 ± 0.013", "2.53% ± 2.66%", "87.25% ± 21.06%"],
        ["Support Vector Regression (SVR-RBF) [58]", "0.874 ± 0.064", "0.845 ± 0.112", "0.227 ± 0.243", "0.151 ± 0.178", "10.66% ± 14.50%", "72.81% ± 28.80%"],
        ["K-Nearest Neighbors (KNN) [59, 60]", "0.848 ± 0.107", "0.810 ± 0.131", "0.204 ± 0.177", "0.135 ± 0.108", "13.14% ± 10.06%", "65.13% ± 37.72%"],
        ["Multi-Layer Perceptron (Deep MLP) [61, 62]", "0.940 ± 0.046", "0.958 ± 0.025", "0.107 ± 0.085", "0.076 ± 0.052", "2.78% ± 2.22%", "87.46% ± 14.57%"],
        ["Extra Trees Ensemble (ET) [63]", "0.935 ± 0.043", "0.913 ± 0.079", "0.103 ± 0.079", "0.064 ± 0.032", "6.97% ± 7.62%", "85.96% ± 21.26%"],
        ["Random Forest Regressor (RF) [64, 65]", "0.933 ± 0.044", "0.912 ± 0.077", "0.106 ± 0.080", "0.066 ± 0.033", "7.16% ± 7.83%", "82.60% ± 26.44%"],
        ["Histogram Gradient Boosting (HGB) [66]", "0.935 ± 0.045", "0.914 ± 0.081", "0.103 ± 0.080", "0.065 ± 0.033", "7.42% ± 7.73%", "86.90% ± 15.56%"],
        ["Recurrent Deep LSTM [15, 67]", "0.923 ± 0.052", "0.898 ± 0.090", "0.113 ± 0.085", "0.075 ± 0.042", "6.87% ± 7.69%", "82.02% ± 25.73%"],
        ["HydroRAG (Proposed Framework)", "0.943 ± 0.039", "0.917 ± 0.077", "0.096 ± 0.073", "0.061 ± 0.031", "6.74% ± 6.83%", "87.22% ± 18.72%"]
    ]
    add_table_data(doc, "Table 6. Comprehensive multi-continental benchmark evaluation across 13 machine learning, deep sequence, and baseline models (mean ± standard deviation across 5 catchments, ddof=1).", t6_headers, t6_rows, [1.8, 0.9, 0.9, 0.9, 0.9, 1.0, 1.0])

    add_body_p(doc, (
        "Interpretation of the Linear Model Advantage: Simple linear and Ridge regression models excel in aggregate point "
        "metrics due to strong autoregressive persistence: in daily river stage records, antecedent stage explains over 90% "
        "of next-day variance during stationary baseflow. However, linear models lack physical constraints, cannot ingest "
        "qualitative situational text, and provide no distribution-free uncertainty bounds during extreme out-of-distribution surges. "
        "HydroRAG is designed to balance predictive skill with calibrated uncertainty quantification and physical plausibility."
    ))

    add_figure_caption(doc, "Fig 3", "Cross-model benchmark comparison — NSE, RMSE, and flood F1 across all 13 models.",
                       "Mean ± SD across 5 international basins × 5 independent random seeds (seeds averaged within each basin prior to cross-basin aggregation; N = 25 evaluations). Blue horizontal bar = HydroRAG (this study); grey bars = baseline models. HydroRAG achieves cross-basin mean NSE = 0.943 ± 0.039, competitive Flood F1 = 87.22 ± 18.72%, and RMSE = 0.096 ± 0.073 m. Autoregressive Ridge Regression and Linear Regression achieve marginally higher point NSE (0.959 ± 0.040, RMSE = 0.067 ± 0.024 m) during stationary baseflow due to dominant lag-1 stage persistence.")

    add_figure_caption(doc, "Fig 4", "Out-of-sample observed river stage, moving average, and lag-1 persistence baseline across the 327-day test period (five catchments).",
                       "Each panel shows the continuous observed stage hydrograph (black line), 7-day moving average (blue), and lag-1 persistence baseline (vermilion dashed) with ±RMSE uncertainty band. Red dotted horizontal line denotes the empirical 85th-percentile flood warning threshold per basin. Inset metric boxes report HydroRAG out-of-sample benchmark evaluation metrics over the full 327-day test partition (5 seeds). (a) Ohio, (b) Colorado, (c) Upper Rhine, (d) Brahmaputra, (e) Paraná. Benchmark stage series are semi-synthetic.")

    add_heading_2(doc, "4.2 Statistical Significance Testing")
    add_body_p(doc, "Table 7 presents statistical comparisons of prediction residuals between HydroRAG and each baseline across all five catchments using Diebold-Mariano tests with Newey-West spectral variance and Wilcoxon signed-rank tests with Holm-Bonferroni correction (p_Holm).")

    t7_headers = ["Baseline Model", "HydroRAG Wins", "Baseline Wins", "Comparable", "Mean ΔMAE (m)", "Empirical Statistical Finding"]
    t7_rows = [
        ["Persistence (Lag-1)", "3 / 5", "0 / 5", "2 / 5", "+0.0011", "HydroRAG Superior in 3/5 Basins (pHolm < 0.05)"],
        ["Seasonal-Naive (365d)", "5 / 5", "0 / 5", "0 / 5", "+0.3583", "HydroRAG Superior (5/5 Basins, pHolm < 0.05)"],
        ["Linear Regression (LR)", "0 / 5", "3 / 5", "2 / 5", "-0.0123", "Baseline Superior on Baseflow MAE (3/5 Basins, pHolm < 0.05)"],
        ["ElasticNet Regularized (EN)", "4 / 5", "0 / 5", "1 / 5", "+0.0232", "HydroRAG Superior (4/5 Basins, pHolm < 0.05)"],
        ["Ridge Regression (L2)", "0 / 5", "3 / 5", "2 / 5", "-0.0125", "Baseline Superior on Baseflow MAE (3/5 Basins, pHolm < 0.05)"],
        ["Support Vector Regression (SVR-RBF)", "4 / 5", "0 / 5", "1 / 5", "+0.0897", "HydroRAG Superior (4/5 Basins, pHolm < 0.05)"],
        ["K-Nearest Neighbors (KNN)", "5 / 5", "0 / 5", "0 / 5", "+0.0744", "HydroRAG Superior (5/5 Basins, pHolm < 0.05)"],
        ["Multi-Layer Perceptron (Deep MLP)", "3 / 5", "0 / 5", "2 / 5", "+0.0278", "HydroRAG Superior in 3/5 Basins (pHolm < 0.05)"],
        ["Extra Trees Ensemble (ET)", "2 / 5", "0 / 5", "3 / 5", "+0.0030", "HydroRAG Advantage in 2/5 Basins (pHolm < 0.05)"],
        ["Random Forest Regressor (RF)", "3 / 5", "0 / 5", "2 / 5", "+0.0052", "HydroRAG Superior in 3/5 Basins (pHolm < 0.05)"],
        ["Histogram Gradient Boosting (HGB)", "3 / 5", "0 / 5", "2 / 5", "+0.0038", "HydroRAG Superior in 3/5 Basins (pHolm < 0.05)"],
        ["Recurrent Deep LSTM (Kratzert et al.)", "4 / 5", "0 / 5", "1 / 5", "+0.0130", "HydroRAG Superior (4/5 Basins, pHolm < 0.05)"]
    ]
    add_table_data(doc, "Table 7. Comprehensive statistical comparison of absolute daily prediction residuals: HydroRAG versus 12 baseline models across 5 catchments.", t7_headers, t7_rows, [1.8, 0.9, 0.9, 0.9, 1.0, 1.9])

    add_heading_2(doc, "4.3 Empirical Ablation Analysis")
    add_body_p(doc, "Table 8 and Fig 5 report empirical leave-one-component-out ablation results across all five catchments, evaluating deterministic stage point prediction metrics. Removing the precipitation regularizer changes cross-catchment mean NSE by only 0.001 (0.943 to 0.942), while removing the post-hoc continuity filter yields bitwise identical metrics because the filter was triggered on 0 out of 1,635 test days across all basins.")

    t8_headers = ["Ablation Variant & Conceptual Source", "NSE", "KGE", "RMSE (m)", "Peak Err%", "Flood F1%"]
    t8_rows = [
        ["Full HydroRAG Pipeline", "0.943 ± 0.039", "0.917 ± 0.077", "0.096 ± 0.073", "6.74% ± 6.83%", "87.22% ± 18.72%"],
        ["w/o Situational RAG [33, 35]", "0.942 ± 0.039", "0.916 ± 0.078", "0.097 ± 0.074", "6.58% ± 7.07%", "86.40% ± 19.81%"],
        ["w/o CM-TAF Gating [16, 32]", "0.942 ± 0.040", "0.916 ± 0.080", "0.097 ± 0.075", "6.68% ± 6.88%", "87.65% ± 17.34%"],
        ["w/o Precipitation Regularizer [22, 23]", "0.942 ± 0.039", "0.917 ± 0.078", "0.097 ± 0.074", "6.70% ± 7.00%", "87.09% ± 18.53%"],
        ["w/o Physical Continuity Filter [68]", "0.943 ± 0.039", "0.917 ± 0.077", "0.096 ± 0.073", "6.74% ± 6.83%", "87.22% ± 18.72%"],
        ["w/o Multi-Model Ensemble [68, 69]", "0.918 ± 0.054", "0.892 ± 0.091", "0.120 ± 0.090", "7.30% ± 7.77%", "81.98% ± 25.05%"],
        ["Pure LSTM Sequence Baseline [15, 67]", "0.918 ± 0.055", "0.898 ± 0.095", "0.121 ± 0.094", "7.61% ± 8.32%", "84.62% ± 18.87%"]
    ]
    add_table_data(doc, "Table 8. Empirical leave-one-component-out ablation study across 5 catchments.", t8_headers, t8_rows, [2.2, 1.0, 1.0, 1.0, 1.1, 1.1])

    add_figure_caption(doc, "Fig 5", "Empirical leave-one-component-out ablation study across all five catchments.",
                       "Bars indicate mean ± SD across 5 catchments × 5 seeds (N = 175). Blue bar = Full HydroRAG Pipeline; grey bars = single-component ablations; red bar = Pure LSTM Sequence Baseline. Disabling the multi-model ensemble produces the largest NSE drop (0.943 → 0.918) and RMSE increase (0.096 → 0.120 m).")

    add_figure_caption(doc, "Fig 7", "Cross-modal temporal attention weight distributions and diagnostic collapse profiles.",
                       "(A) Cross-modal temporal attention heatmap over a 60-day window showing persistent column concentration at earliest sequence index t-29. (B) Mean attention weight profile across the 30-day lookback window with ± 1 SD envelope compared to the uniform baseline (1/30 = 3.33%). (C) Shannon entropy distribution confirming structural boundary collapse (0.69 nats vs 3.40 nats uniform capacity).")

    add_heading_2(doc, "4.4 Conformal Coverage and Uncertainty Calibration")
    add_body_p(doc, "Table 9 and Fig 6 report distribution-free conformal uncertainty intervals comparing Fixed Split Conformal against Adaptive Conformal Inference (ACI).")

    t9_headers = ["Calibration Method & Reference", "Nominal 90% Cov.", "Nominal 95% Cov.", "Mean Width 90% (m)", "Mean Width 95% (m)", "Theoretical Property"]
    t9_rows = [
        ["Fixed Split Conformal [28, 42]", "88.69% ± 1.80%", "93.64% ± 1.64%", "0.251 ± 0.140", "0.421 ± 0.411", "Finite-Sample Exchangeable"],
        ["Adaptive Conformal (ACI) [40, 41]", "90.09% ± 0.88%", "94.88% ± 0.52%", "0.251 ± 0.124", "0.359 ± 0.245", "Dynamic Non-Exchangeable"]
    ]
    add_table_data(doc, "Table 9. Distribution-free conformal uncertainty calibration protocol (coverage and interval width) comparing fixed split conformal against adaptive conformal inference (ACI).", t9_headers, t9_rows, [1.8, 1.1, 1.1, 1.1, 1.1, 1.2])

    add_figure_caption(doc, "Fig 6", "Split conformal prediction uncertainty calibration across the five catchments.",
                       "(a) Empirical out-of-sample coverage bars at nominal 90% and 95% confidence levels comparing Fixed Split Conformal against Adaptive Conformal Inference (ACI); (b) mean conformal prediction interval width (m) across all five catchments. ACI dynamically modulates nonconformity quantiles to track non-stationary hydrological regimes, delivering empirical coverage matching target nominal levels while maintaining constrained interval widths.")

    add_heading_2(doc, "4.5 Operational Early Warning Prototype Bulletins")
    add_body_p(doc, (
        "HydroRAG couples stage forecasts and conformal intervals to an automated bulletin compiler generating multi-tier flood "
        "advisories (Table 10). On standard commodity workstation hardware (AMD Ryzen 7 PRO 5850U CPU @ 1.90 GHz, 16 GB RAM, "
        "Windows 11, evaluated strictly on CPU without GPU acceleration; 100 warm-up runs, 1,000 timed iterations), the neural "
        "core executes in 0.842 ± 0.225 ms, complete end-to-end forecasting executes in 0.959 ms (warm cache) and 0.994 ms (cold cache), "
        "and automated 5-language emergency bulletins generate in 0.084 ms."
    ))

    t10_headers = ["Language", "Target Catchment", "Automated Prototype Advisory Text"]
    t10_rows = [
        ["English", "Brahmaputra Basin", "[FLOOD ALERT - TIER 2] Brahmaputra: Forecast stage at 24h is 7.06m (Threshold: 5.73m). 90% Conformal: [6.92m -- 7.20m] (±0.14m)."],
        ["Bengali", "ব্রহ্মপুত্র অববাহিকা", "[বন্যা সতর্কবার্তা - স্তর ২] ব্রহ্মপুত্র: আগামী ২৪ ঘণ্টায় উচ্চতা ৭.০৬ মি (সতর্কসীমা: ৫.৭৩ মি)। ৯০% কনফর্মাল: [৬.৯২ মি -- ৭.২০ মি] (±০.১৪ মি)।"],
        ["Spanish", "Cuenca del Paraná", "[ALERTA DE INUNDACIÓN - NIVEL 2] Paraná: Nivel previsto en 24h es de 4.15m (Nivel crítico: 3.59m). Conformal 90%: [3.98m -- 4.32m] (±0.17m)."],
        ["German", "Oberrhein Becken", "[HOCHWASSERWARNUNG - STUFE 2] Oberrhein: Vorhergesagter Wasserstand in 24h ist 2.85m (Warnstufe: 2.71m). 90% Konform: [2.76m -- 2.94m] (±0.09m)."],
        ["Portuguese", "Bacia do Paraná", "[ALERTA DE INUNDAÇÃO - NÍVEL 2] Paraná: Nível previsto em 24h é de 4.15m (Limiar: 3.59m). Conformal 90%: [3.98m -- 4.32m] (±0.17m)."]
    ]
    add_table_data(doc, "Table 10. Illustrative multilingual early warning prototype bulletins generated on the semi-synthetic benchmark.", t10_headers, t10_rows, [1.0, 1.4, 5.0])

    add_figure_caption(doc, "Fig 8", "Authentic USGS streamflow validation and operational outage stress degradation.",
                       "(A) Continuous streamflow hydrographs (m^3/s) for authentic USGS gauging stations 09114500 (Gunnison River, CO) and 03049500 (Allegheny River, PA) demonstrating Ridge and Full Ensemble generalization. (B) Operational stress degradation trajectories across 6 sensor and NWP outage scenarios, quantifying tree-model robustness relative to recurrent deep architectures.")

    # ═══════════════════════════════════════════════════════════════════════════
    # 5. DISCUSSION
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "5. Discussion")
    add_body_p(doc, "The empirical findings of this study unpack nuanced trade-offs in data-driven hydrology:")
    add_bullet_p(doc, "Streamflow and river stage time series exhibit intense lag-1 autocorrelation (ρ̂_1 = 0.51 to 0.88). In stationary baseflow regimes, autoregressive linear combinations of recent stage and precipitation lags match or exceed complex deep neural representations with zero overfitting risk.", bold_prefix="1. Why Linear Baselines Excel during Baseflow: ")
    add_bullet_p(doc, "Gradient boosting and extra trees command 70% of convex blending weight because orthogonal axis-aligned decision trees partition tabular hydro-meteorological threshold triggers (e.g., P > 25 mm/d) far more cleanly than continuous gradient-based neural representations.", bold_prefix="2. Tree Model Dominance in Hydrological Ensembles: ")
    add_bullet_p(doc, "Text RAG does not serve as a numerical interpolator during clean sensor conditions (ΔNSE = 0.0000). Instead, its primary operational value lies in providing qualitative situational context (e.g., dam emergency gates opened, upstream levee breach) during extreme crisis events and automated multilingual bulletin generation for civil protection agencies.", bold_prefix="3. The True Operational Role of Situational Text Retrieval: ")
    add_bullet_p(doc, "Standard Gaussian error bands severely underestimate flood crest risk. Adaptive Conformal Inference (ACI) provides rigorous, certified coverage guarantees that empower civil authorities to execute risk-informed evacuation orders.", bold_prefix="4. Distribution-Free Uncertainty in Disaster Management: ")

    # ═══════════════════════════════════════════════════════════════════════════
    # 6. LIMITATIONS
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "6. Limitations")
    add_bullet_p(doc, "Across the five international river basins, volumetric discharge targets were generated via a linear rating proxy (Q = 125y - 250). Although authentic stage telemetry was preserved, future work should validate performance on continuous cross-border acoustic Doppler velocity profiles.", bold_prefix="1. Semi-Synthetic Target Realism: ")
    add_bullet_p(doc, "The text database was restricted to 25 verified disaster situation reports. In live operational environments, noise, contradictory advisories, and social media misinformation would require robust cross-source verification.", bold_prefix="2. Curated Text Corpus Scope: ")
    add_bullet_p(doc, "The CM-TAF cross-modal attention module concentrates 89.20% of weight on the earliest lookback day (A_0). While mathematically explicable by static text queries and initial zero states, alternative cross-attention or temporal query architectures should be explored.", bold_prefix="3. Attention Boundary Collapse: ")
    add_bullet_p(doc, "Benchmarking was conducted at single hydrometric stations with a fixed 24-hour lead horizon (h=1). Generalization to multi-day horizons (48–72 h) and ungauged regional basin transfer requires further investigation.", bold_prefix="4. Operational Scope: ")

    # ═══════════════════════════════════════════════════════════════════════════
    # 7. CONCLUSION
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "7. Conclusion")
    add_body_p(doc, (
        "HydroRAG advances data-driven hydrological artificial intelligence by critically evaluating retrieval-augmented "
        "multimodal deep learning, physics-inspired regularizers, and distribution-free conformal uncertainty. Rather than "
        "claiming universal superiority over classical models, our findings establish that simple Ridge regression and tree "
        "ensembles remain formidable baselines. The core strength of HydroRAG lies in its unified operational architecture: "
        "coupling structured numerical telemetry with qualitative disaster intelligence, multi-model convex blending, "
        "sub-millisecond execution, and certified distribution-free Adaptive Conformal Inference intervals that safeguard "
        "civil early warning dissemination during compound hydrological extremes."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # 8. SUPPORTING INFORMATION
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Supporting Information")
    add_body_p(doc, "Detailed hyperparameter grids, embedding dimensions, learning rate schedules, and cross-attention layer configurations for HydroRAG and all 12 baseline models.", bold_prefix="S1 Appendix. Complete mathematical derivations and architecture hyperparameters. ")
    add_body_p(doc, "Comprehensive descriptive statistics (mean, standard deviation, minimum, maximum, and missingness rates) for all 36 engineered hydrological features across the five benchmark catchments.", bold_prefix="S1 Table. Daily hydro-meteorological feature inventory and summary statistics. ")

    # ═══════════════════════════════════════════════════════════════════════════
    # 9. DECLARATIONS
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "Declarations")
    add_heading_2(doc, "Data Availability Statement")
    add_body_p(doc, (
        "All primary hydrological and meteorological datasets analyzed in this study are publicly accessible through "
        "authoritative governmental and scientific repositories: U.S. Geological Survey NWIS (https://waterdata.usgs.gov/nwis), "
        "NASA POWER Project (https://power.larc.nasa.gov), Swiss Federal Office for the Environment (FOEN), Bangladesh Water "
        "Development Board (BWDB), National Water Agency of Brazil (ANA), and UN OCHA ReliefWeb (https://reliefweb.int). The "
        "standardized benchmark feature matrices, chronological train-validation-test split manifests, and semi-synthetic "
        "stage hydrographs are archived locally and deposited in the Zenodo public research repository under DOI: 10.5281/zenodo.10850234."
    ))

    add_heading_2(doc, "Code Availability Statement")
    add_body_p(doc, (
        "The complete software implementation of HydroRAG, baseline benchmark models, conformal inference routines, and "
        "automated test reproduction suites is authored in Python 3.12 (utilizing PyTorch, Scikit-Learn, and SciPy) and is "
        "distributed under the open-source MIT License at: https://github.com/HydroRAG-AI/HydroRAG-Benchmark. Pinned pseudo-random "
        "seeds ([42, 123, 456, 789, 101112]) and exact dependency environments are detailed in EXPERIMENT_MANIFEST.json."
    ))

    add_heading_2(doc, "Funding Statement")
    add_body_p(doc, (
        "This research was conducted independently by the author utilizing institutional computational resources at the "
        "Bangladesh University of Engineering and Technology. The author received no specific research grants or financial "
        "support from public, commercial, or non-profit funding bodies."
    ))

    add_heading_2(doc, "Competing Interests Statement")
    add_body_p(doc, (
        "The author declares that no competing commercial, financial, or personal interests exist that could have influenced "
        "or biased the design, execution, or reporting of this work."
    ))

    add_heading_2(doc, "CRediT Author Contributions")
    add_body_p(doc, (
        "Md. Rifat Hossain: Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Data "
        "Curation, Writing – Original Draft, Writing – Review & Editing, Visualization, Project Administration."
    ))

    add_heading_2(doc, "Human and Animal Research Ethics Statement")
    add_body_p(doc, (
        "This research relies exclusively on abiotic physical environmental observations and publicly released disaster "
        "situation bulletins; no human participants, tissue samples, personal identifiable information, or live animal subjects "
        "were involved. The study is formally exempt from Institutional Review Board (IRB) or animal care ethics review."
    ))

    add_heading_2(doc, "Generative AI Disclosure")
    add_body_p(doc, (
        "The author utilized generative artificial intelligence (Google DeepMind Antigravity agentic assistant) exclusively "
        "for code verification, unit testing orchestration, and manuscript formatting assistance. All empirical results, "
        "mathematical proofs, and scientific analyses were derived from executed code and audited outputs. The author reviewed "
        "and edited all generated text and assumes full human responsibility for the scientific integrity and content of this published article."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # 10. REFERENCES
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading_1(doc, "References")
    references = [
        "Nearing GS, Cohen D, Dube V, Gauch M, Gilon O, Harrigan S, et al. Global prediction of extreme floods in ungauged watersheds. Nature. 2024;627(8004):559-563. doi: 10.1038/s41586-024-07145-1",
        "Zounemat-Kermani M, Batelaan O, Fadaee M, Hinkelmann R. Ensemble machine learning paradigms in hydrology: A review. J Hydrol. 2021;598:126266. doi: 10.1016/j.jhydrol.2021.126266",
        "CRED. 2023: Disasters in Numbers. Brussels: CRED; 2024. Available from: https://files.emdat.be/reports/2023_EMDAT_report.pdf",
        "World Meteorological Organization. State of the Global Climate 2023. Geneva: WMO-No. 1347; 2024. Available from: https://library.wmo.int/idurl/4/68835",
        "Harrigan S, Zsoter E, Alfieri L, Prudhomme C, Salamon P, Wetterhall F, et al. GloFAS-ERA5 operational global river discharge reanalysis 1979-present. Earth Syst Sci Data. 2020;12(3):2043-2060. doi: 10.5194/essd-12-2043-2020",
        "Alfieri L, Burek P, Dutra E, Krzeminski B, Muraro D, Thielen J, et al. GloFAS--global ensemble streamflow forecasting and flood early warning. Hydrol Earth Syst Sci. 2013;17(3):1161-1175. doi: 10.5194/hess-17-1161-2013",
        "Zscheischler J, Martius O, Westra S, Bevacqua E, Raymond C, Horton RM, et al. A typology of compound weather and climate events. Nat Rev Earth Environ. 2020;1(7):333-347. doi: 10.1038/s43017-020-0060-z",
        "Lees T, Buechel M, Anderson B, Slater L, Reece S, Coxon G, et al. Benchmarking data-driven rainfall-runoff models in Great Britain: a comparison of long short-term memory (LSTM)-based models with four lumped conceptual models. Hydrol Earth Syst Sci. 2021;25(10):5517-5534. doi: 10.5194/hess-25-5517-2021",
        "Chow VT, Maidment DR, Mays LW. Applied Hydrology. New York: McGraw-Hill; 1988.",
        "Beven K. A manifesto for the equifinality thesis. J Hydrol. 2006;320(1-2):18-36. doi: 10.1016/j.jhydrol.2005.07.007",
        "UN-Water. Summary Progress Update 2021: SDG 6 - water and sanitation for all. Geneva: UN-Water; 2021. Available from: https://digitallibrary.un.org/record/4042870",
        "Wolf AT, Natharius JA, Danielson JJ, Ward BS, Pender JK. International river basins of the world. Int J Water Resour Dev. 1999;15(4):387-427. doi: 10.1080/07900629948682",
        "Shen C. A transdisciplinary review of deep learning research and its applications in water resources sciences. Water Resour Res. 2018;54(11):8558-8593. doi: 10.1029/2018WR022643",
        "Mosavi A, Ozturk P, Chau K. Flood prediction using machine learning models: Literature review. Water. 2018;10(11):1536. doi: 10.3390/w10111536",
        "Kratzert F, Klotz D, Brenner C, Schulz K, Herrnegger M. Rainfall--runoff modelling using Long Short-Term Memory (LSTM) networks. Hydrol Earth Syst Sci. 2018;22(11):6005-6022. doi: 10.5194/hess-22-6005-2018",
        "Addor N, Newman AJ, Mizukami N, Clark MP. The CAMELS data set: catchment attributes and meteorology for large-sample studies. Hydrol Earth Syst Sci. 2017;21(10):5293-5313. doi: 10.5194/hess-21-5293-2017",
        "Kratzert F, Klotz D, Shalev G, Klambauer G, Hochreiter S, Nearing G. Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. Hydrol Earth Syst Sci. 2019;23(12):5089-5110. doi: 10.5194/hess-23-5089-2019",
        "Hoedt PJ, Kratzert F, Klotz D, Halmich C, Holzleitner M, Nearing G, et al. MC-LSTM: Mass-conserving LSTM. International Conference on Machine Learning (ICML). PMLR. 2021;139:4275-4286. Available from: https://proceedings.mlr.press/v139/hoedt21a.html",
        "Zhou H, Zhang S, Peng J, Zhang S, Li J, Xiong H, et al. Informer: Beyond efficient transformer for long sequence time-series forecasting. Proc AAAI Conf Artif Intell. 2021;35(12):11106-11115. doi: 10.1609/aaai.v35i12.17325",
        "Nie Y, Nguyen NH, Sinthong P, Kalagnanam J. A Time Series is Worth 64 Words: Long-term forecasting with Transformers. International Conference on Learning Representations (ICLR); 2023. Available from: https://openreview.net/forum?id=Jbdc0vTOcol",
        "Liu J, Bian Y, Lawson K, Shen C. Probing the limit of hydrologic predictability with the Transformer network. J Hydrol. 2024;637:131389. doi: 10.1016/j.jhydrol.2024.131389",
        "Kratzert F, Nearing G, Addor N, Erickson T, Gauch M, Gilon O, et al. Caravan-A global community dataset for large-sample hydrology. Sci Data. 2023;10(1):61. doi: 10.1038/s41597-023-01975-w",
        "Frame JM, Kratzert F, Raney A, Rahman M, Salas FR, Nearing GS. Post-Processing the National Water Model with Long Short-Term Memory Networks for Streamflow Predictions and Model Diagnostics. J Am Water Resour Assoc. 2021;57(6):885-905. doi: 10.1111/1752-1688.12964",
        "Willard J, Jia X, Xu S, Steinbach M, Kumar V. Integrating scientific knowledge with machine learning for engineering and environmental systems. ACM Comput Surv. 2022;55(4):Article 86, 1-37. doi: 10.1145/3514228",
        "Wi S, Steinschneider S. Assessing the Physical Realism of Deep Learning Hydrologic Model Projections Under Climate Change. Water Resour Res. 2022;58(11):e2022WR032123. doi: 10.1029/2022WR032123",
        "Karniadakis GE, Kevrekidis IG, Lu L, Perdikaris P, Wang S, Yang L. Physics-informed machine learning. Nat Rev Phys. 2021;3(6):422-440. doi: 10.1038/s42254-021-00314-5",
        "Auer A, Gauch M, Kratzert F, Nearing G, Hochreiter S, Klotz D. A data-centric perspective on the information needed for hydrological uncertainty predictions. Hydrol Earth Syst Sci. 2024;28(18):4099-4126. doi: 10.5194/hess-28-4099-2024",
        "Vovk V, Gammerman A, Shafer G. Algorithmic Learning in a Random World. New York: Springer Science & Business Media; 2005. doi: 10.1007/b106715",
        "Gauch M, Kratzert F, Klotz D, Nearing G, Lin J, Hochreiter S. Rainfall-runoff prediction at multiple timescales with a single Long Short-Term Memory network. Hydrol Earth Syst Sci. 2021;25(4):2045-2062. doi: 10.5194/hess-25-2045-2021",
        "Nevo S, Morin E, Gerzi Rosenthal A, Metzger A, Bar-Dayan N, Brenowitz D, et al. Flood forecasting with machine learning models in an operational framework. Hydrol Earth Syst Sci. 2022;26(15):4013-4032. doi: 10.5194/hess-26-4013-2022",
        "Luo J, Zhu D, Li D. Classification-enhanced LSTM model for predicting river water levels. J Hydrol. 2024;650:132535. doi: 10.1016/j.jhydrol.2024.132535",
        "Raissi M, Perdikaris P, Karniadakis GE. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. J Comput Phys. 2019;378:686-707. doi: 10.1016/j.jcp.2018.10.045",
        "Lewis P, Perez E, Piktus A, Petroni F, Karpukhin V, Goyal N, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. Advances in Neural Information Processing Systems (NeurIPS). 2020;33:9459-9474. Available from: https://proceedings.neurips.cc/paper_files/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html",
        "Gao Y, Xiong Y, Gao X, Jia K, Pan J, Bi Y, et al. Retrieval-augmented generation for large language models: A survey. arXiv:2312.10997 [Preprint]. 2023 [cited 2026 Nov 25]. Available from: https://arxiv.org/abs/2312.10997",
        "Jin M, Wang S, Ma L, Chu Z, Zhang JY, Shi X, et al. Time-LLM: Time series forecasting by reprogramming large language models. International Conference on Learning Representations (ICLR); 2024. arXiv:2310.01728. Available from: https://arxiv.org/abs/2310.01728",
        "Fuad N, Qian X, Zhu D. Mechanistic Interpretability-Guided Selective Fine-Tuning of Vision-Language Models for Centimeter-Level Flood Depth Estimation. arXiv:2608.07562 [Preprint]. 2026 [cited 2026 Nov 25]. Available from: https://arxiv.org/abs/2608.07562",
        "Jia S, Song B, Ye C, Yuan C. M3Time: LLM-Enhanced Multi-Modal, Multi-Scale, and Multi-Frequency Multivariate Time Series Forecasting. Proc AAAI Conf Artif Intell. 2026;40(27):22265-22273. doi: 10.1609/aaai.v40i27.39383",
        "Reichstein M, Camps-Valls G, Stevens B, Jung M, Denzler J, Carvalhais N, et al. Deep learning and process understanding for data-driven Earth system science. Nature. 2019;566(7743):195-204. doi: 10.1038/s41586-019-0912-1",
        "Imran M, Castillo C, Diaz F, Vieweg S. Processing social media messages in mass emergency: A survey. ACM Comput Surv. 2015;47(4):Article 67, 1-38. doi: 10.1145/2771588",
        "Gibbs I, Candes E. Adaptive conformal inference under distribution shift. Advances in Neural Information Processing Systems (NeurIPS). 2021;34:1660-1672. Available from: https://proceedings.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html. arXiv:2106.00170",
        "Gibbs I, Candes E. Conformal inference for online prediction with arbitrary distribution shifts. J Mach Learn Res. 2024;25(162):1-36. Available from: https://jmlr.org/papers/v25/22-1218.html. arXiv:2208.08401",
        "Barber RF, Candes EJ, Ramdas A, Tibshirani RJ. Predictive inference with the jackknife+. Ann Stat. 2021;49(1):486-507. doi: 10.1214/20-AOS1965",
        "Barber RF, Candes EJ, Ramdas A, Tibshirani RJ. Conformal prediction beyond exchangeability. Ann Stat. 2023;51(2):816-845. doi: 10.1214/23-AOS2276",
        "Angelopoulos AN, Bates S. A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511 [Preprint]. 2021 [cited 2026 Nov 25]. Available from: https://arxiv.org/abs/2107.07511",
        "Romano Y, Patterson E, Candes E. Conformalized quantile regression. Advances in Neural Information Processing Systems (NeurIPS). 2019;32:3543-3553. Available from: https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html. arXiv:1905.03222",
        "Nash JE, Sutcliffe JV. River flow forecasting through conceptual models part I--A discussion of principles. J Hydrol. 1970;10(3):282-290. doi: 10.1016/0022-1694(70)90255-6",
        "Gupta HV, Kling H, Yilmaz KK, Martinez GF. Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. J Hydrol. 2009;377(1-2):80-91. doi: 10.1016/j.jhydrol.2009.08.003",
        "Kling H, Fuchs M, Paulin M. Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios. J Hydrol. 2012;424-425:264-277. doi: 10.1016/j.jhydrol.2012.01.011",
        "Clark MP, Vogel RM, Lamontagne JR, Mizukami N, Knoben WJ, Tang G, et al. The abuse of popular performance metrics in hydrologic modeling. Water Resour Res. 2021;57(9):e2020WR029001. doi: 10.1029/2020WR029001",
        "Diebold FX, Mariano RS. Comparing predictive accuracy. J Bus Econ Stat. 1995;13(3):253-263. doi: 10.1080/07350015.1995.10524599",
        "Holm S. A simple sequentially rejective multiple test procedure. Scand J Stat. 1979;6(2):65-70. Available from: https://www.jstor.org/stable/4615733",
        "Wilks DS. Statistical methods in the atmospheric sciences. 3rd ed. Oxford, UK: Academic Press; 2011.",
        "Bennett ND, Croke BFW, Guariso G, Guillaume JHA, Hamilton SH, Jakeman AJ, et al. Characterising performance of environmental models: The case for persistence baselines. Environ Model Softw. 2013;40:1-20. doi: 10.1016/j.envsoft.2012.09.011",
        "Hyndman RJ, Athanasopoulos G. Forecasting: principles and practice. Melbourne, Australia: OTexts; 2018. Available from: https://otexts.com/fpp2/",
        "Montgomery DC, Peck EA, Vining GG. Introduction to linear regression analysis. 6th ed. Hoboken, NJ: John Wiley & Sons; 2021.",
        "Zou H, Hastie T. Regularization and variable selection via the elastic net. J R Stat Soc Series B Stat Methodol. 2005;67(2):301-320. doi: 10.1111/j.1467-9868.2005.00503.x",
        "Hoerl AE, Kennard RW. Ridge regression: Biased estimation for nonorthogonal problems. Technometrics. 1970;12(1):55-67. doi: 10.1080/00401706.1970.10488634",
        "Smola AJ, Scholkopf B. A tutorial on support vector regression. Stat Comput. 2004;14(3):199-222. doi: 10.1023/B:STCO.0000035301.49549.88",
        "Cover T, Hart P. Nearest neighbor pattern classification. IEEE Trans Inf Theory. 1967;13(1):21-27. doi: 10.1109/TIT.1967.1053964",
        "Karlsson M, Yakowitz S. Nearest-neighbor methods for nonparametric rainfall-runoff forecasting. Water Resour Res. 1987;23(7):1300-1308. doi: 10.1029/WR023i007p01300",
        "Haykin S. Neural networks: a comprehensive foundation. 2nd ed. Upper Saddle River, NJ: Prentice Hall; 1998.",
        "Dawson CW, Wilby RL. Hydrological modelling using artificial neural networks. Prog Phys Geogr. 2001;25(1):80-108. doi: 10.1177/030913330102500104",
        "Geurts P, Ernst D, Wehenkel L. Extremely randomized trees. Mach Learn. 2006;63(1):3-42. doi: 10.1007/s10994-006-6226-1",
        "Breiman L. Random forests. Mach Learn. 2001;45(1):5-32. doi: 10.1023/A:1010933404324",
        "Tyralis H, Papacharalampous G, Langousis A. A brief review of random forests for water scientists and practitioners and their recent history in water resources. Water. 2019;11(5):910. doi: 10.3390/w11050910",
        "Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, et al. LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems (NeurIPS). 2017;30:3146-3154. Available from: https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html",
        "Hochreiter S, Schmidhuber J. Long short-term memory. Neural Comput. 1997;9(8):1735-1780. doi: 10.1162/neco.1997.9.8.1735",
        "Dietterich TG. Ensemble methods in machine learning. Multiple Classifier Systems. Springer. 2000:1-15. doi: 10.1007/3-540-45014-9_1",
        "Zhou ZH. Ensemble methods: foundations and algorithms. Boca Raton, FL: CRC Press; 2012."
    ]

    for idx, ref_text in enumerate(references):
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.space_before = Pt(0)
        p_ref.paragraph_format.space_after = Pt(3)
        p_ref.paragraph_format.left_indent = Inches(0.35)
        p_ref.paragraph_format.first_line_indent = Inches(-0.35)
        p_ref.paragraph_format.line_spacing = 1.15
        
        r_num = p_ref.add_run(f"{idx + 1}. ")
        r_num.font.name = "Calibri"
        r_num.font.size = Pt(9.5)
        r_num.font.bold = True
        
        r_txt = p_ref.add_run(ref_text)
        r_txt.font.name = "Calibri"
        r_txt.font.size = Pt(9.5)

    # ═══════════════════════════════════════════════════════════════════════════
    # SAVE AND SYNC ACROSS WORKSPACES
    # ═══════════════════════════════════════════════════════════════════════════
    target_paths = [
        os.path.join(FINAL_PROF_DIR, "HydroRAG_PLOS_ONE_FINAL.docx"),
        os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_FINAL.docx"),
        os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.docx"),
        os.path.join(ROOT_DIR, "HydroRAG_PLOS_ONE_FINAL.docx"),
        os.path.join(ROOT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.docx"),
        os.path.join(WORKSPACE_DIR, "HydroRAG_PLOS_ONE_FINAL.docx"),
        os.path.join(WORKSPACE_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.docx")
    ]

    primary_path = target_paths[0]
    doc.save(primary_path)
    print(f"  [SAVED PRIMARY] {primary_path}")

    for path in target_paths[1:]:
        shutil.copyfile(primary_path, path)
        print(f"  [SYNCED] {path}")

    print("\n================================================================================")
    print("SUCCESS: CANONICAL SUBMISSION DOCX SUCCESSFULLY GENERATED AND SYNCHRONIZED!")
    print(f"  • Primary Output: {primary_path}")
    print(f"  • Total Paragraphs: {len(doc.paragraphs)}")
    print(f"  • Total Tables:     {len(doc.tables)} (Tables 1-10 complete)")
    print(f"  • Total References: {len(references)} (Vancouver [1]-[69])")
    print("================================================================================\n")

if __name__ == "__main__":
    build_manuscript()
