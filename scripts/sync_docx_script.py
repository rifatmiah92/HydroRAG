"""
Synchronize build_manuscript_v9_docx_and_pdf.py with exact 1-to-69 Vancouver references.
"""

import re
from reference_data import REFERENCES_DATA

with open('HydroRAG_v9/scripts/build_manuscript_v9_docx_and_pdf.py', 'r', encoding='utf-8') as f:
    text = f.read()

# Build the verified references_list python strings
ref_strings = []
for r in REFERENCES_DATA:
    authors = r["authors"]
    title = r["title"]
    journal = r["journal_or_publisher"]
    year = r["year"]
    vol = r["volume"]
    issue = r["issue"]
    pages = r["pages_or_artnum"]
    doi = r["doi"]
    url = r["url"]
    t = r["type"]

    if t == "Journal Article":
        vol_issue = f"{vol}"
        if issue:
            vol_issue += f"({issue})"
        pages_str = f":{pages}" if pages else ""
        s = f"{authors}. {title}. {journal}. {year};{vol_issue}{pages_str}."
        if doi:
            s += f" doi: {doi}"
        elif url:
            s += f" Available from: {url}"
    elif t == "Book":
        s = f"{authors}. {title}. {r['address']}: {journal}; {year}."
        if doi:
            s += f" doi: {doi}"
        elif url:
            s += f" Available from: {url}"
    elif t == "Conference Paper":
        if pages and pages != "Conference Paper":
            s = f"{authors}. {title}. In: {journal}. {year}. p. {pages}."
        else:
            s = f"{authors}. {title}. In: {journal}; {year}."
        if doi:
            s += f" doi: {doi}"
        elif url:
            s += f" Available from: {url}"
    elif t == "Report":
        s = f"{authors}. {title}. {r['address']}: {journal}; {year}."
        if url:
            s += f" Available from: {url}"
    else:  # Preprint
        s = f"{authors}. {title}. {journal} [Preprint]. {year}."
        if doi:
            s += f" doi: {doi}"
        if url:
            s += f" Available from: {url}"

    # Escape quotes
    clean_s = s.replace('"', '\\"')
    ref_strings.append(f'        "{clean_s}"')

new_refs_code = "    references_list = [\n" + ",\n".join(ref_strings) + "\n    ]"

# Replace references_list in script
text = re.sub(r'    references_list = \[.*?\]\s+for idx', lambda m: new_refs_code + "\n    for idx", text, flags=re.DOTALL)

# Update Section 1 Introduction paragraphs
old_intro = r'    add_heading_1\(doc, "1\. Introduction"\).*?    # ═══════════════════════════════════════════════════════════════════════════\s+    # SECTION 2: RELATED WORK'
new_intro = '''    add_heading_1(doc, "1. Introduction")
    add_body_p(doc, (
        "Flooding represents one of the most destructive natural hazards globally, accounting for immense socioeconomic "
        "damages and loss of human life across both developed and developing river basins [1]. According to the "
        "Emergency Events Database (EM-DAT), 164 flood disasters in 2023 inflicted an estimated US$20.4 billion in "
        "reported economic losses and affected 32.4 million people worldwide [2]. Driven by global climate disruption, "
        "the frequency and severity of compound hydro-meteorological extremes---such as sequential atmospheric river "
        "landfalls, stalling convective storm complexes, and rapid rain-on-snow runoff surges---have heightened the "
        "urgency of reliable flood early warning systems, as underscored by continental AI benchmarking studies [3] "
        "and operational hydrodynamic reanalyses such as GloFAS-ERA5 [4-6]. Effective operational early warning requires "
        "stage forecasts with actionable lead times (24 to 72 hours) that provide not only accurate point predictions "
        "but also defensible uncertainty bounds and physically plausible behavior during rare hydrological extremes."
    ))
    add_body_p(doc, (
        "Operational streamflow and river stage forecasting historically relies on two distinct methodologies: physically "
        "based hydrodynamic models and data-driven machine learning models [7]. Process-based hydrodynamic tools "
        "(e.g., HEC-RAS, MIKE SHE, LISFLOOD-FP) numerically solve the Saint-Venant shallow water equations [8]. While "
        "physically rigorous, their operational implementation across data-sparse international basins is frequently "
        "constrained by high computational latency, extensive bathymetric data requirements, and calibration equifinality "
        "[9]. Shared across 153 countries [10], international river basins encompass 45.3% of the Earth's land surface "
        "(excluding Antarctica) [11], yet an average of only 58% of their basin area is covered by operational cooperation "
        "arrangements [10]. Across such frontiers, cross-border hydrodynamic parameter sharing is politically or "
        "logistically restricted, rendering distributed hydrodynamic calibration impractical for rapid emergency response."
    ))
    add_body_p(doc, (
        "To mitigate these computational bottlenecks, data-driven deep learning models and ensemble machine learning "
        "paradigms have gained widespread adoption across water resources sciences [12-14]. By extracting non-linear "
        "mapping functions directly from continuous telemetry and atmospheric reanalyses, empirical sequence models "
        "circumvent complex cross-border bathymetric calibration."
    ))
    add_body_p(doc, (
        "Despite statistical strengths, purely numerical sequence models present key operational deficiencies in "
        "real-world emergency management: (1) Vulnerability to numerical sensor communication blackouts during severe "
        "flood storms; (2) Complete omission of unstructured qualitative situational intelligence produced by emergency "
        "agencies; (3) Physical plausibility concerns where unconstrained sequence regressors can produce non-physical "
        "stage recessions during intense rainfall; and (4) Lack of calibrated, distribution-free uncertainty intervals "
        "for risk-sensitive civil evacuation decisions."
    ))
    add_body_p(doc, (
        "To address these challenges, this study develops HydroRAG, a retrieval-augmented multimodal deep learning "
        "framework for operational river stage forecasting. HydroRAG operates through three primary contributions: "
        "(1) Multimodal Retrieval-Augmented Hydrological Modeling: Coupling structured numerical telemetry with a causal "
        "dense-sparse situational text retriever (40% Okapi BM25 + 60% dense MiniLM sentence embeddings), enforcing strict "
        "publication timestamp filtering (t_pub < t) to prevent lookahead data leakage; "
        "(2) Cross-Modal Temporal Attention Fusion (CM-TAF) & Critical Regularization Audit: Rigorously evaluating "
        "cross-modal attention dynamics across a 30-day lookback horizon alongside hydrology-inspired loss penalties; and "
        "(3) Multi-Continental Benchmark & Certified Conformal Uncertainty Quantification: Benchmarking HydroRAG against 14 "
        "competitive baselines across five international river basins and two authentic continuous USGS gauges, coupled with "
        "finite-sample split conformal calibration and online Adaptive Conformal Inference (ACI)."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 2: RELATED WORK'''

text = re.sub(old_intro, lambda m: new_intro, text, flags=re.DOTALL)

# Update Section 2 Related Work paragraphs
old_rw = r'    add_heading_1\(doc, "2\. Related Work and Theoretical Background"\).*?    # ═══════════════════════════════════════════════════════════════════════════\s+    # SECTION 3: MATERIALS AND METHODS'
new_rw = '''    add_heading_1(doc, "2. Related Work and Theoretical Background")
    add_heading_2(doc, "2.1 Sequence Modeling and Machine Learning in Hydrology")
    add_body_p(doc, (
        "Data-driven hydrological modeling has evolved from localized empirical regression to large-sample deep "
        "learning architectures [12-14]. Following foundational recurrent neural networks [15] and their adaptation "
        "for catchment rainfall-runoff dynamics [16], recurrent hidden states have been shown to internalize dynamic "
        "physical storage mechanisms such as soil moisture deficits and snowpack accumulation across CAMELS [17] and "
        "Entity-Aware LSTMs [18]. Subsequent studies introduced multi-timescale LSTMs [19], operational streamflow "
        "post-processing [20], continental foundation systems (e.g., Google Flood Hub [21]), classification-enhanced river "
        "stage architectures [22], and global community datasets such as Caravan [23]. In parallel, temporal Transformers "
        "and long-sequence self-attention models have been explored for hydrological and multivariate time series [24-26]."
    ))

    add_heading_2(doc, "2.2 Physics-Informed Machine Learning in Water Resources")
    add_body_p(doc, (
        "Physics-Informed Neural Networks (PINNs) and Physics-Guided Neural Networks (PGNNs) inject governing differential "
        "equations or empirical conservation laws into optimization objectives [27-29]. In terrestrial hydrology, "
        "evaluating the physical realism of deep learning states under climate change [30] and enforcing mass conservation "
        "closures (e.g., MC-LSTM [31]) stabilize out-of-distribution extrapolation. However, strict mass conservation "
        "requires closed catchments with high-resolution bathymetry and rating curves, which are rarely available across "
        "international frontiers. Integrating process understanding with deep learning across Earth system science [32] "
        "therefore motivates flexible soft regularizers that penalize unphysical behavior without imposing brittle physical constraints."
    ))

    add_heading_2(doc, "2.3 Retrieval-Augmented Multimodal Situational Intelligence")
    add_body_p(doc, (
        "Retrieval-Augmented Generation (RAG) integrates parametric neural representations with non-parametric retrieval "
        "from external text corpora [33, 34]. In environmental hazard mitigation and time-series forecasting, recent works "
        "have investigated large language model reprogramming for multivariate time series [35], mechanistic "
        "interpretability-guided fine-tuning of vision-language models for flood depth estimation [36], multimodal time-series "
        "forecasting [37], and natural language processing of disaster communication and emergency situation reports [38]. "
        "In river stage forecasting, official disaster situation reports published by humanitarian and hydrologic agencies "
        "contain critical qualitative context regarding dam emergency operations, localized levee breaches, and tributary "
        "flash floods that are not captured in point telemetry."
    ))

    add_heading_2(doc, "2.4 Conformal Prediction and Uncertainty Quantification in Hydrology")
    add_body_p(doc, (
        "Distribution-free uncertainty quantification via conformal prediction guarantees finite-sample coverage without "
        "requiring Gaussian or restrictive parametric error assumptions [39, 40]. While conformalized quantile regression "
        "[41] and the Jackknife+ [42] provide rigorous finite-sample prediction intervals under exchangeability, hydrological "
        "time series exhibit severe non-stationarity and seasonal drift, requiring conformal prediction beyond exchangeability "
        "[43]. From a data-centric perspective, quantifying hydrological uncertainty requires models that adapt dynamically "
        "to shifting information content [44]. Adaptive Conformal Inference (ACI) [45, 46] addresses non-stationary "
        "distribution shifts by dynamically updating effective non-coverage levels online in response to empirical errors, "
        "providing certified dynamic coverage during extreme flood surges. "
        "A systematic synthesis of these hydrological modeling paradigms alongside HydroRAG is presented in Table 1."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 3: MATERIALS AND METHODS'''

text = re.sub(old_rw, lambda m: new_rw, text, flags=re.DOTALL)

# Update Section 3: Evaluation Metrics and Statistical Significance and Baselines
old_sec3 = r'    add_heading_2\(doc, "3\.4 Hydrological Evaluation Metrics"\).*?    # ═══════════════════════════════════════════════════════════════════════════\s+    # SECTION 4: RESULTS'
new_sec3 = '''    add_heading_2(doc, "3.4 Hydrological Evaluation Metrics")
    add_body_p(doc, (
        "Model performance is evaluated across five standard hydrologic criteria: Nash-Sutcliffe Efficiency (NSE) [47], "
        "the original Kling-Gupta Efficiency (KGE-2009) [48], Modified Kling-Gupta Efficiency (KGE'-2012) [49], Root Mean "
        "Squared Error (RMSE), Mean Absolute Error (MAE), and Peak Magnitude Percentage Error (|PE|%). Crucially, in "
        "accordance with critical hydrologic modeling principles [50], high NSE values on river stage must not be conflated "
        "with genuine predictive skill without rigorous benchmarking against persistence."
    ))

    add_heading_2(doc, "3.5 Statistical Significance Testing Protocol")
    add_body_p(doc, (
        "To evaluate forecast accuracy differences under serial residual persistence, we employ serial-correlation-robust "
        "statistical tests: (1) Diebold-Mariano pairwise predictive accuracy tests [51] incorporating Harvey-Leybourne-Newbold "
        "small-sample factors and Newey-West HAC spectral density estimators; (2) Holm-Bonferroni step-down corrections [52] "
        "controlling Family-Wise Error Rate (FWER) across comparison families; and (3) Moving-Block Bootstrap empirical resampling "
        "(B=2,000, b=7 days) alongside atmospheric contingency verification metrics (POD, FAR, CSI) [53]."
    ))

    add_heading_2(doc, "3.6 Baseline Benchmark Model Suite")
    add_body_p(doc, (
        "To ensure rigorous model comparison without unsubstantiated superiority claims, HydroRAG is benchmarked against "
        "14 competitive architectures spanning four distinct modeling paradigms: (1) Naive lag-1 persistence and seasonal "
        "persistence benchmarks [54, 55]; (2) Ordinary Least Squares (OLS) [56], L2-regularized Ridge regression [57], and "
        "Elastic Net [58]; (3) Support Vector Regression (SVR-RBF) [59] and k-Nearest Neighbors (k-NN) [60, 61]; and (4) "
        "Multi-Layer Perceptrons (MLP) [62, 63], Extremely Randomized Trees (Extra Trees) [64], Random Forests [65, 66], "
        "Histogram-based Gradient Boosting (HGB / LightGBM) [67], single-basin Kratzert-style LSTM adaptation [16], and "
        "multi-model convex blending theory [68, 69]. Complete mathematical specifications of all Equations (1)-(29) are "
        "summarized in Table 4."
    ))

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 4: RESULTS'''

text = re.sub(old_sec3, lambda m: new_sec3, text, flags=re.DOTALL)

with open('HydroRAG_v9/scripts/build_manuscript_v9_docx_and_pdf.py', 'w', encoding='utf-8') as f:
    f.write(text)

print("Successfully synchronized build_manuscript_v9_docx_and_pdf.py with references [1]-[69]!")
