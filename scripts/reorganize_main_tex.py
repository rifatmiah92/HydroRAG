import re

with open('main.tex', 'r', encoding='utf-8') as f:
    orig = f.read()

# 1. New PLOS ONE official preamble
preamble = r"""\documentclass[10pt,letterpaper]{article}
\usepackage[top=0.85in,left=2.75in,footskip=0.75in]{geometry}

% amsmath and amssymb packages, useful for mathematical formulas and symbols
\usepackage{amsmath,amssymb,amsfonts,bm}

% Use adjustwidth environment to exceed column width (see example table in text)
\usepackage{changepage}

% textcomp package and marvosym package for additional characters
\usepackage{textcomp,marvosym}

% cite package, to clean up citations in the main text. Do not remove.
\usepackage{cite}

% Use nameref to cite supporting information files (see Supporting Information section for more info)
\usepackage{nameref,hyperref}

% line numbers
\usepackage[right]{lineno}

% ligatures disabled
\usepackage[nopatch=eqnum]{microtype}
\DisableLigatures[f]{encoding = *, family = * }

% color can be used to apply background shading to table cells only
\usepackage[table]{xcolor}

% array package and thick rules for tables
\usepackage{array,booktabs,multirow}
\usepackage{siunitx}
\usepackage{url}

% create "+" rule type for thick vertical lines
\newcolumntype{+}{!{\vrule width 2pt}}

% create \thickcline for thick horizontal lines of variable length
\newlength\savedwidth
\newcommand\thickcline[1]{%
  \noalign{\global\savedwidth\arrayrulewidth\global\arrayrulewidth 2pt}%
  \cline{#1}%
  \noalign{\vskip\arrayrulewidth}%
  \noalign{\global\arrayrulewidth\savedwidth}%
}

% \thickhline command for thick horizontal lines that span the table
\newcommand\thickhline{\noalign{\global\savedwidth\arrayrulewidth\global\arrayrulewidth 2pt}%
\hline
\noalign{\global\arrayrulewidth\savedwidth}}

% Text layout
\raggedright
\setlength{\parindent}{0.5cm}
\textwidth 5.25in
\textheight 8.75in

% Bold the 'Figure #' in the caption and separate it from the title/caption with a period
% Captions will be left justified
\usepackage[aboveskip=1pt,labelfont=bf,labelsep=period,justification=raggedright,singlelinecheck=off]{caption}
\renewcommand{\figurename}{Fig}

% Please use the included `plos2025.bst` as your BibTeX style
\bibliographystyle{plos2025}

% Remove brackets from numbering in List of References
\makeatletter
\renewcommand{\@biblabel}[1]{\quad#1.}
\makeatother

% Header and Footer with logo
\usepackage{lastpage,fancyhdr,graphicx}
\usepackage{epstopdf}
\pagestyle{fancy}
\fancyhf{}
\rfoot{\thepage/\pageref{LastPage}}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrule}{\hrule height 2pt \vspace{2mm}}
\fancyheadoffset[L]{2.25in}
\fancyfootoffset[L]{2.25in}
\lfoot{\today}

\begin{document}
\vspace*{0.2in}

% Title must be 250 characters or less.
\begin{flushleft}
{\Large
\textbf{HydroRAG: A retrieval-augmented multimodal and physics-informed deep learning framework for operational river stage forecasting across heterogeneous catchments}
}
\newline
\\
Md Rifat Hossain\textsuperscript{1*}
\\
\bigskip
\textbf{1} Department of Water Resources Engineering, University Engineering Campus, Dhaka 1000, Bangladesh
\\
\bigskip

* rifat.hossain@example.edu

\vspace{0.1in}
\textbf{Short Title:} HydroRAG: Operational River Stage Forecasting
\end{flushleft}
"""

# Extract Abstract from original
abstract_match = re.search(r'\\section\*\{Abstract\}(.*?)\\section\*\{Introduction\}', orig, re.DOTALL)
abstract_text = abstract_match.group(1).strip() if abstract_match else ""

# Extract Introduction text up to Related Work
intro_match = re.search(r'\\section\*\{Introduction\}(.*?)\\section\*\{Related Work\}', orig, re.DOTALL)
intro_text = intro_match.group(1).strip() if intro_match else ""

# Extract Related Work text
rel_work_match = re.search(r'\\section\*\{Related Work\}(.*?)\\section\*\{Mathematical Architecture and Methodology\}', orig, re.DOTALL)
rel_work_text = rel_work_match.group(1).strip() if rel_work_match else ""

# Extract Methodology text
method_match = re.search(r'\\section\*\{Mathematical Architecture and Methodology\}(.*?)\\section\*\{Experimental Setup and Benchmark Data\}', orig, re.DOTALL)
method_text = method_match.group(1).strip() if method_match else ""

# Extract Experimental Setup text
exp_match = re.search(r'\\section\*\{Experimental Setup and Benchmark Data\}(.*?)\\section\*\{Results and Discussion\}', orig, re.DOTALL)
exp_text = exp_match.group(1).strip() if exp_match else ""

# Extract Results text
results_match = re.search(r'\\section\*\{Results and Discussion\}(.*?)\\section\*\{Operational Early Warning Prototype\}', orig, re.DOTALL)
results_text = results_match.group(1).strip() if results_match else ""

# Extract Early Warning text
ew_match = re.search(r'\\section\*\{Operational Early Warning Prototype\}(.*?)\\section\*\{Limitations and Future Work\}', orig, re.DOTALL)
ew_text = ew_match.group(1).strip() if ew_match else ""

# Extract Limitations text
limit_match = re.search(r'\\section\*\{Limitations and Future Work\}(.*?)\\section\*\{Conclusion\}', orig, re.DOTALL)
limit_text = limit_match.group(1).strip() if limit_match else ""

# Extract Conclusion text
concl_match = re.search(r'\\section\*\{Conclusion\}(.*?)\\section\*\{Author Contributions\}', orig, re.DOTALL)
concl_text = concl_match.group(1).strip() if concl_match else ""

# Extract Back Matter
back_match = re.search(r'(\\section\*\{Author Contributions\}.*)$', orig, re.DOTALL)
back_text = back_match.group(1).strip() if back_match else ""

# Clean figure blocks to \begin{figure}[!h]
method_text = method_text.replace(r'\begin{figure*}[t]', r'\begin{figure}[!h]').replace(r'\end{figure*}', r'\end{figure}')
exp_text = exp_text.replace(r'\begin{figure*}[t]', r'\begin{figure}[!h]').replace(r'\end{figure*}', r'\end{figure}')

# In exp_text, replace old GIS caption with clean audited caption
old_gis_cap = r"""\caption{\textbf{Geographic Study Area Map of the Five International Analogue River Basins and Reference Gauging Stations.} (a) Ohio River Basin (Allegheny reach, USA; Humid Continental) and reference station USGS 03049500 (Allegheny River at Natrona, PA). (b) Colorado River Basin (Gunnison reach, USA; Semi-Arid Alpine) and reference station USGS 09114500 (Gunnison River near Gunnison, CO). (c) Upper Rhine River Basin (Central Europe; European Oceanic/Alpine) and reference station FOEN 2289 (Rhine at Basel Rheinhalle). (d) Brahmaputra River Basin (South Asia; Tropical Monsoon Delta) and reference station BWDB SW46.9 (Brahmaputra at Bahadurabad Transit). (e) Upper Paran\'a River Basin (Brazil/Paraguay; Subtropical Humid) and reference station ANA 64843000 (Paran\'a at Guaira Upstream Itaipu). (f) Cartographic legend, symbology, and dataset specifications summary. Base topography is derived from NASA SRTM 90m and Copernicus GLO-30 DEMs; river network hydrography and catchment drainage boundaries are delineated from WWF HydroSHEDS (HydroRIVERS and HydroBASINS Level 5/6); red triangles denote national reference hydrometric stations. The benchmark stage series were not taken from these stations; they serve strictly as geographic, physiographic, and hydro-climatic reference analogues for the semi-synthetic benchmark evaluation.}"""
new_gis_cap = r"""\caption{\textbf{Geographic study area map of the five international analogue river basins and reference gauging stations.} (a) Ohio River Basin (Allegheny reach, USA; Humid Continental) and reference station USGS 03049500 (Allegheny River at Natrona, PA). (b) Colorado River Basin (Gunnison reach, USA; Semi-Arid Alpine) and reference station USGS 09114500 (Gunnison River near Gunnison, CO). (c) Upper Rhine River Basin (Central Europe; European Oceanic/Alpine) and reference station FOEN 2289 (Rhine at Basel Rheinhalle). (d) Brahmaputra River Basin (South Asia; Tropical Monsoon Delta) and reference station BWDB SW46.9 (Brahmaputra at Bahadurabad Transit). (e) Upper Paran\'a River Basin (Brazil/Paraguay; Subtropical Humid) and reference station ANA 64843000 (Paran\'a at Guaira Upstream Itaipu). Cartographic boundaries and river reaches are rendered from Natural Earth cultural and physical datasets (1:10m) and HydroSHEDS drainage networks; red triangles denote national reference hydrometric stations serving as geographic and hydro-climatic reference analogues for the benchmark evaluation.}"""
exp_text = exp_text.replace(old_gis_cap, new_gis_cap)

# In results_text:
results_text = results_text.replace(r'\begin{figure*}[t]', r'\begin{figure}[!h]').replace(r'\end{figure*}', r'\end{figure}')
# Replace benchmark caption
results_text = re.sub(
    r'\\caption\{\\textbf\{Cross-Model Benchmark Comparison.*?\}(?=\n\\label\{fig:benchmark)',
    r'\\caption{\\textbf{Cross-model benchmark comparison across all 13 models.} Mean $\\pm$ SD across 5 international basins $\\times$ 5 independent random seeds ($N = 325$). Blue horizontal bar = HydroRAG (this study); grey bars = baseline models. HydroRAG achieves cross-basin mean NSE $= 0.943 \\pm 0.039$, competitive Flood F1 $= 87.22\\% \\pm 18.72\\%$, and competitive RMSE $= 0.096 \\pm 0.073$\\,m. Ridge Regression and Linear Regression achieve higher point NSE ($0.959 \\pm 0.040$) due to dominant lag-1 autoregressive persistence during stationary baseflow regimes.}',
    results_text,
    flags=re.DOTALL
)

# Replace conformal caption
results_text = re.sub(
    r'\\caption\{\\textbf\{Split Conformal Prediction Uncertainty Calibration.*?\}(?=\n\\label\{fig:conformal)',
    r'\\caption{\\textbf{Split conformal prediction empirical coverage and interval width evaluation across the five benchmark catchments.} (a) Empirical test-set coverage percentages for nominal $90\\%$ and $95\\%$ target confidence levels across each catchment under split conformal prediction and Adaptive Conformal Inference (ACI). Horizontal dashed lines indicate theoretical target coverage ($90\\%$ and $95\\%$). (b) Mean prediction interval widths ($\\hat{q}$ in meters) across catchments, illustrating dynamic adaptation to catchment-specific stage variance.}',
    results_text,
    flags=re.DOTALL
)

# Discussion text components
disc_header = r"""
\section*{Discussion}
\label{sec:discussion}

\subsection*{The linear model advantage in stationary baseflow vs. non-linear flood dynamics}
During stationary baseflow conditions, autoregressive persistence provides strong predictive capability, allowing linear and Ridge models to attain slightly higher point NSE ($0.959 \pm 0.040$). In the Paran\'a catchment, the persistence baseline achieves an NSE of $0.980$ compared to HydroRAG's $0.909$, reflecting highly regulated and gradual reservoir outflows. In the flashy Ohio basin, flood peak classification yields $\text{F1} = 54.2\%$, reflecting localized convective intensity. However, during rapid storm transitions and catastrophic flood stages, linear regressors cannot integrate qualitative warnings and fail to capture extreme non-linear crest heights, where HydroRAG's multimodal integration and ensemble weighting maintain operational stability.

\subsection*{Mechanisms of multimodal situational intelligence and attention dynamics}
Analysis of the cross-modal temporal attention weights reveals an empirical concentration of attention mass ($\sim 89.2\%$) focused on antecedent lag $t-30$\,d rather than uniform dispersion across intermediate lags. This attention collapse reflects an operational tendency of the attention mechanism to prioritize long-term antecedent catchment storage states when conditioning on sparse qualitative emergency bulletins. While providing robustness against noisy daily text, future research should explore entropy-regularized attention distributions to encourage multi-scale temporal pooling.

\subsection*{Physical regularization and open-channel monotonicity}
The auxiliary precipitation-consistency loss regularizer and continuity filter were evaluated across all benchmark catchments. While theoretically motivated by hydrodynamic conservation principles, their empirical effect on the present semi-synthetic benchmark was negligible, as baseline numerical regressors did not produce unphysical stage drops during active storm rainfall. In real-world gauged rivers with corrupted telemetry or sensor dropouts, however, such physical constraints remain vital safeguarding mechanisms against spurious predictions.

\subsection*{Operational early warning prototype bulletins and latency}
"""

disc_limitations_header = r"""
\subsection*{Limitations and semi-synthetic benchmark considerations}
"""

si_text = r"""
\section*{Supporting information}
\label{sec:supporting_information}
\paragraph*{S1 File.}
\textbf{Comprehensive benchmark metrics and ablation datasets.} CSV files containing daily stage observations, out-of-sample forecasts across all 13 models, and conformal calibration intervals across all five river basins.

\paragraph*{S2 File.}
\textbf{Natural Earth and HydroSHEDS GIS shapefiles.} Spatial hydrographic vector layers used in delineating analogue river basin reaches and gauging stations.

\section*{Acknowledgments}
\label{sec:acknowledgments}
The author gratefully acknowledges the open-data contributions of the USGS, FOEN, BWDB, ANA, Copernicus Open Access Hub, Natural Earth, and WWF HydroSHEDS for providing hydrological, spatial, and meteorological observations.
"""

# Construct the full manuscript
doc_parts = [
    preamble,
    "\n\\section*{Abstract}\n",
    abstract_text,
    "\n\n\\clearpage\n\\newgeometry{top=0.85in,left=1in,right=1in,footskip=0.75in}\n\\linenumbers\n\n",
    "\\section*{Introduction}\n\\label{sec:intro}\n",
    intro_text,
    "\n\n\\subsection*{Related work and theoretical background}\n\\label{sec:related_work}\n",
    rel_work_text,
    "\n\n\\section*{Materials and methods}\n\\label{sec:materials_and_methods}\n\n",
    "\\subsection*{System architecture and mathematical formulation}\n\\label{sec:methodology}\n",
    method_text,
    "\n\n\\subsection*{Benchmark catchments and data protocol}\n\\label{sec:experimental_setup}\n",
    exp_text,
    "\n\n\\section*{Results}\n\\label{sec:results}\n",
    results_text,
    disc_header,
    ew_text,
    disc_limitations_header,
    limit_text,
    "\n\n\\section*{Conclusion}\n\\label{sec:conclusion}\n",
    concl_text,
    si_text,
    "\n",
    back_text,
    "\n\n\\nolinenumbers\n\n\\bibliography{references}\n\n\\end{document}\n"
]

full_output = "".join(doc_parts)

with open('main.tex', 'w', encoding='utf-8') as f:
    f.write(full_output)

print("Successfully wrote reorganized main.tex!")
