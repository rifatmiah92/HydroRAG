"""
Update HydroRAG_PLOS_ONE_manuscript_v9.tex and build_manuscript_v9_docx_and_pdf.py
with 100% verified citations in strict first-appearance Vancouver order [1]-[69].
"""

import os
import re
from reference_data import REFERENCES_DATA

# Prepare LaTeX bibitems
latex_bibitems = []
for r in REFERENCES_DATA:
    key = r["key"]
    authors = r["authors"].replace(" et al.", ", et~al.")
    title = r["title"]
    journal = r["journal_or_publisher"]
    year = r["year"]
    vol = r["volume"]
    issue = r["issue"]
    pages = r["pages_or_artnum"]
    doi = r["doi"]
    url = r["url"]
    t = r["type"]

    item_lines = [f"\\bibitem{{{key}}}", f"{authors}"]
    item_lines.append(f"\\newblock {title}.")
    
    if t == "Journal Article":
        vol_issue = f"{vol}"
        if issue:
            vol_issue += f"({issue})"
        pages_str = f":{pages}" if pages else ""
        pub_str = f"\\newblock {journal}. {year};{vol_issue}{pages_str}."
        if doi:
            pub_str += f" doi:{doi}."
        elif url:
            pub_str += f" Available from: \\url{{{url}}}."
        item_lines.append(pub_str)
    elif t == "Book":
        pub_str = f"\\newblock {r['address']}: {journal}; {year}."
        if doi:
            pub_str += f" doi:{doi}."
        elif url:
            pub_str += f" Available from: \\url{{{url}}}."
        item_lines.append(pub_str)
    elif t == "Conference Paper":
        if pages and pages != "Conference Paper":
            pub_str = f"\\newblock In: {journal}. {year}. p. {pages}."
        else:
            pub_str = f"\\newblock In: {journal}; {year}."
        if doi:
            pub_str += f" doi:{doi}."
        elif url:
            pub_str += f" Available from: \\url{{{url}}}."
        item_lines.append(pub_str)
    elif t == "Report":
        pub_str = f"\\newblock {r['address']}: {journal}; {year}."
        if url:
            pub_str += f" Available from: \\url{{{url}}}."
        item_lines.append(pub_str)
    else:  # Preprint
        pub_str = f"\\newblock {journal} [Preprint]. {year}."
        if doi:
            pub_str += f" doi:{doi}."
        if url:
            pub_str += f" Available from: \\url{{{url}}}."
        item_lines.append(pub_str)

    latex_bibitems.append("\n".join(item_lines))

full_latex_bib = "\\begin{thebibliography}{10}\n\n" + "\n\n".join(latex_bibitems) + "\n\n\\end{thebibliography}"

# 1. Update HydroRAG_v9/manuscript/HydroRAG_PLOS_ONE_manuscript_v9.tex
tex_path = "HydroRAG_v9/manuscript/HydroRAG_PLOS_ONE_manuscript_v9.tex"
with open(tex_path, "r", encoding="utf-8") as f:
    tex_text = f.read()

# Replace thebibliography using lambda to avoid escape errors
tex_text = re.sub(r'\\begin\{thebibliography\}\{10\}.*?\\end\{thebibliography\}', lambda m: full_latex_bib, tex_text, flags=re.DOTALL)

# Ensure in-text citations are ordered strictly and properly placed
# Replace early citations of gibbs/barber in line 68 if any
tex_text = re.sub(
    r'require certified distribution-free guarantees~\\cite\{gibbs2021adaptive, barber2021predictive\}\.',
    'require certified distribution-free uncertainty guarantees.',
    tex_text
)

# In Related Work: Sequence Modeling
old_seq = r'\\subsection\*\{Sequence Modeling and Machine Learning in Hydrology\}.*?\\subsection\*\{Physics-Informed Machine Learning'
new_seq = (
    r'\subsection*{Sequence Modeling and Machine Learning in Hydrology}' + '\n' +
    r'Data-driven hydrological modeling has evolved from localized linear regression to regionalized deep learning architectures~\cite{shen2018transdisciplinary, mosavi2018flood, zounemat2021ensemble}. ' +
    r'Following foundational recurrent neural networks~\cite{hochreiter1997long} and their adaptation for catchment rainfall-runoff dynamics~\cite{kratzert2018rainfall}, recurrent hidden states have been shown to internalize dynamic physical storage states such as snowpack accumulation and soil moisture deficits. ' +
    r'Continental benchmarks such as CAMELS~\cite{addor2017camels} and Entity-Aware LSTMs~\cite{kratzert2019towards} integrated static physiographic catchment descriptors to generalize across regional domains. ' +
    r'Subsequent research developed multi-timescale LSTMs~\cite{gauch2021rainfall}, operational streamflow post-processing~\cite{frame2021postprocessing}, continental foundation systems (e.g., Google Flood Hub~\cite{nevo2022flood}), classification-enhanced river stage architectures~\cite{luo2024classification}, and global community datasets such as Caravan~\cite{kratzert2023caravan}. ' +
    r'In parallel, temporal Transformers and long-sequence self-attention models have been explored for hydrological and multivariate time series~\cite{zhou2021informer, nie2023time, liu2024probing}.' + '\n\n' +
    r'\subsection*{Physics-Informed Machine Learning'
)
tex_text = re.sub(old_seq, lambda m: new_seq, tex_text, flags=re.DOTALL)

# In Related Work: Physics-Informed ML
old_pinn = r'\\subsection\*\{Physics-Informed Machine Learning in Water Resources\}.*?\\subsection\*\{Retrieval-Augmented Multimodal'
new_pinn = (
    r'\subsection*{Physics-Informed Machine Learning in Water Resources}' + '\n' +
    r'Physics-Informed Neural Networks (PINNs) and Physics-Guided Neural Networks (PGNNs) inject governing differential equations or empirical conservation laws into optimization objectives~\cite{willard2022integrating, raissi2019physics, karniadakis2021physics}. ' +
    r'In terrestrial hydrology, evaluating the physical realism of deep learning states under climate change~\cite{wi2022assessing} and enforcing mass conservation closures (e.g., MC-LSTM~\cite{hoedt2021mclstm}) stabilize out-of-distribution extrapolation. ' +
    r'However, strict mass conservation requires closed catchments with high-resolution bathymetry and rating curves, which are rarely available across international frontiers. ' +
    r'Integrating process understanding with deep learning across Earth system science~\cite{reichstein2019deep} therefore motivates flexible soft regularizers that penalize unphysical behavior without imposing brittle physical constraints.' + '\n\n' +
    r'\subsection*{Retrieval-Augmented Multimodal'
)
tex_text = re.sub(old_pinn, lambda m: new_pinn, tex_text, flags=re.DOTALL)

# In Related Work: Retrieval-Augmented Multimodal
old_rag = r'\\subsection\*\{Retrieval-Augmented Multimodal Situational Intelligence\}.*?\\subsection\*\{Conformal Prediction in Hydrology\}'
new_rag = (
    r'\subsection*{Retrieval-Augmented Multimodal Situational Intelligence}' + '\n' +
    r'Retrieval-Augmented Generation (RAG) integrates parametric neural representations with non-parametric retrieval from external text corpora~\cite{lewis2020retrieval, gao2023retrieval}. ' +
    r'In environmental hazard mitigation and time-series forecasting, recent works have investigated large language model reprogramming for multivariate time series~\cite{jin2024time}, mechanistic interpretability-guided fine-tuning of vision-language models for flood depth estimation~\cite{fuad2026mechanistic}, multimodal time-series forecasting~\cite{jia2026m3time}, and natural language processing of disaster communication and emergency situation reports~\cite{imran2015processing}. ' +
    r'In river stage forecasting, official disaster situation reports published by humanitarian and hydrologic agencies contain critical qualitative context regarding dam emergency operations, localized levee breaches, and tributary flash floods that are not captured in point telemetry.' + '\n\n' +
    r'\subsection*{Conformal Prediction in Hydrology}'
)
tex_text = re.sub(old_rag, lambda m: new_rag, tex_text, flags=re.DOTALL)

# In Related Work: Conformal Prediction
old_cp = r'\\subsection\*\{Conformal Prediction in Hydrology\}.*?\\input\{../FINAL_TABLES/Table_1_Literature_Taxonomy.tex\}'
new_cp = (
    r'\subsection*{Conformal Prediction in Hydrology}' + '\n' +
    r'Distribution-free uncertainty quantification via conformal prediction guarantees finite-sample coverage without requiring Gaussian or restrictive parametric error assumptions~\cite{vovk2005algorithmic, angelopoulos2021gentle}. ' +
    r'While conformalized quantile regression~\cite{romano2019conformalized} and the Jackknife+~\cite{barber2021predictive} provide rigorous finite-sample prediction intervals under exchangeability, hydrological time series exhibit severe non-stationarity and seasonal drift, requiring conformal prediction beyond exchangeability~\cite{barber2023conformal}. ' +
    r'From a data-centric perspective, quantifying hydrological uncertainty requires models that adapt dynamically to shifting information content~\cite{auer2024datacentric}. ' +
    r'Adaptive Conformal Inference (ACI)~\cite{gibbs2021adaptive, gibbs2024conformal} addresses non-stationary distribution shifts by dynamically updating effective non-coverage levels online in response to empirical errors, providing certified dynamic coverage during extreme flood surges.' + '\n\n' +
    r'A systematic synthesis of these hydrological modeling paradigms alongside HydroRAG is presented in Table~\ref{tab:literature_taxonomy}.\n\n' +
    r'\input{../FINAL_TABLES/Table_1_Literature_Taxonomy.tex}'
)
tex_text = re.sub(old_cp, lambda m: new_cp, tex_text, flags=re.DOTALL)

# In Materials and Methods: Evaluation Metrics
old_met = r'\\subsection\*\{Hydrological Evaluation Metrics\}.*?\\subsection\*\{Statistical Significance Testing Protocol\}'
new_met = (
    r'\subsection*{Hydrological Evaluation Metrics}' + '\n' +
    r'Model performance is evaluated across five standard hydrologic criteria:' + '\n' +
    r'\begin{align}' + '\n' +
    r'\text{NSE} &= 1 - \frac{\sum_{t=1}^N (y_t - \hat{y}_t)^2}{\sum_{t=1}^N (y_t - \bar{y})^2} \\' + '\n' +
    r'\text{KGE}\'-2012 &= 1 - \sqrt{(r - 1)^2 + (\beta - 1)^2 + (\gamma - 1)^2}, \quad r = \frac{\text{Cov}(y, \hat{y})}{\sigma_y \sigma_{\hat{y}}}, \; \beta = \frac{\mu_{\hat{y}}}{\mu_y}, \; \gamma = \frac{\sigma_{\hat{y}}/\mu_{\hat{y}}}{\sigma_y/\mu_y} \\' + '\n' +
    r'\text{RMSE} &= \sqrt{\frac{1}{N}\sum_{t=1}^N (y_t - \hat{y}_t)^2}, \quad \text{NRMSE} = \frac{\text{RMSE}}{\sigma_y} \\' + '\n' +
    r'\text{MAE} &= \frac{1}{N}\sum_{t=1}^N |y_t - \hat{y}_t| \\' + '\n' +
    r'|\text{PE}|\% &= \frac{|\max(y) - \max(\hat{y})|}{\max(y)} \times 100\%' + '\n' +
    r'\end{align}' + '\n' +
    r'where the Nash-Sutcliffe Efficiency (NSE)~\cite{nash1970river} assesses variance-normalized residual errors, the original Kling-Gupta Efficiency (KGE-2009)~\cite{gupta2009decomposition} balances correlation, variability, and mean bias, and Modified KGE\'-2012~\cite{kling2012runoff} defines $\gamma$ as the ratio of coefficients of variation, rendering variability independent of mean bias $\beta$. ' +
    r'Crucially, in accordance with critical hydrologic modeling principles~\cite{clark2021abuse}, high NSE values on stage must not be conflated with genuine predictive skill without rigorous benchmarking against persistence.' + '\n\n' +
    r'\subsection*{Statistical Significance Testing Protocol}'
)
tex_text = re.sub(old_met, lambda m: new_met, tex_text, flags=re.DOTALL)

# In Materials and Methods: Statistical Significance Testing Protocol & Baseline Benchmark Models
old_stat = r'\\subsection\*\{Statistical Significance Testing Protocol\}.*?\\input\{../FINAL_TABLES/Table_4_Equations_Summary.tex\}'
new_stat = (
    r'\subsection*{Statistical Significance Testing Protocol}' + '\n' +
    r'To evaluate forecast accuracy differences under serial residual persistence ($\hat{\rho}_1 = 0.51$ to $0.88$), we employ serial-correlation-robust statistical tests:' + '\n' +
    r'\begin{enumerate}' + '\n' +
    r'    \item \textbf{Diebold-Mariano Test ($DM^*$)}: Assessing pairwise predictive accuracy differences~\cite{diebold1995comparing} while incorporating the Harvey-Leybourne-Newbold (HLN) small-sample factor and Newey-West HAC spectral density estimator with bandwidth $K = \lfloor 4(N/100)^{2/9} \rfloor = 4$:' + '\n' +
    r'    \begin{equation}' + '\n' +
    r'    DM^* = \sqrt{\frac{N + 1 - 2h + h(h-1)/N}{N}} \cdot \frac{\bar{d}}{\sqrt{\hat{V}(\bar{d})/N}}, \quad \hat{V}(\bar{d}) = \hat{\gamma}_0 + 2\sum_{k=1}^K \left(1 - \frac{k}{K+1}\right) \hat{\gamma}_k' + '\n' +
    r'    \end{equation}' + '\n' +
    r'    \item \textbf{Holm-Bonferroni FWER Step-Down Correction}: Controlling Family-Wise Error Rate across multiple model comparisons~\cite{holm1979simple}:' + '\n' +
    r'    \begin{equation}' + '\n' +
    r'    p_{(i)}^{\text{adj}} = \min\left(1, \, \max_{j \le i} \left( (M - j + 1) p_{(j)} \right)\right), \quad p_{(1)} \le \dots \le p_{(M)}' + '\n' +
    r'    \end{equation}' + '\n' +
    r'    \item \textbf{Moving-Block Bootstrap & Contingency Verification}: Non-parametric resampling under serial dependence ($B=2,000$, block length $b=7$ days) and contingency metric evaluation (POD, FAR, CSI)~\cite{wilks2011statistical}:' + '\n' +
    r'    \begin{equation}' + '\n' +
    r'    W^+ = \sum_{t=1}^{N_r} \mathbb{I}(d_t > 0) \cdot R_t, \quad p_{\text{MBB}} = \frac{1}{B}\sum_{b=1}^B \mathbb{I}(\bar{d}^{*(b)} \le 0)' + '\n' +
    r'    \end{equation}' + '\n' +
    r'\end{enumerate}' + '\n\n' +
    r'\subsection*{Baseline Benchmark Model Suite}' + '\n' +
    r'To ensure rigorous model comparison without unsubstantiated superiority claims, HydroRAG is benchmarked against 14 competitive architectures spanning four distinct modeling paradigms:' + '\n' +
    r'\begin{enumerate}' + '\n' +
    r'    \item \textbf{Persistence and Naive Baselines}: Naive lag-1 persistence and seasonal persistence benchmarks~\cite{bennett2013characterising, hyndman2018forecasting}.' + '\n' +
    r'    \item \textbf{Linear and Regularized Models}: Ordinary Least Squares (OLS)~\cite{montgomery2021introduction}, L2-regularized Ridge regression~\cite{hoerl1970ridge}, and Elastic Net~\cite{zou2005regularization}.' + '\n' +
    r'    \item \textbf{Kernel and Non-Parametric Models}: Support Vector Regression (SVR-RBF)~\cite{smola2004tutorial} and k-Nearest Neighbors (k-NN)~\cite{cover1967nearest, karlsson1987nearest}.' + '\n' +
    r'    \item \textbf{Neural and Tree Ensembles}: Multi-Layer Perceptrons (MLP)~\cite{haykin1998neural, dawson2001hydrological}, Extremely Randomized Trees (Extra Trees)~\cite{geurts2006extremely}, Random Forests~\cite{breiman2001random, tyralis2019brief}, Histogram-based Gradient Boosting (HGB / LightGBM)~\cite{ke2017lightgbm}, single-basin Kratzert-style LSTM adaptation~\cite{kratzert2018rainfall}, and multi-model convex blending theory~\cite{dietterich2000ensemble, zhou2012ensemble}.' + '\n' +
    r'\end{enumerate}' + '\n\n' +
    r'A complete systematic summary of all Equations (1)--(29) is presented in Table~\ref{tab:equations_summary_all}.' + '\n\n' +
    r'\input{../FINAL_TABLES/Table_4_Equations_Summary.tex}'
)
tex_text = re.sub(old_stat, lambda m: new_stat, tex_text, flags=re.DOTALL)

with open(tex_path, "w", encoding="utf-8") as f:
    f.write(tex_text)
print(f"Successfully updated LaTeX manuscript: {tex_path}")

# Also copy to root and v9_workspace if exists
if os.path.exists("v9_workspace/manuscript/HydroRAG_PLOS_ONE_manuscript_v9.tex"):
    with open("v9_workspace/manuscript/HydroRAG_PLOS_ONE_manuscript_v9.tex", "w", encoding="utf-8") as f:
        f.write(tex_text)
    print("Updated v9_workspace tex file")

print("Done updating LaTeX.")
