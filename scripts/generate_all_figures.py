"""
generate_all_figures.py  —  HydroRAG PLOS ONE Publication Figures
==================================================================
DESIGN RULES (enforced):
  • All data from authentic CSVs only — no simulated predictions.
  • stage_meters only on y-axis (never raw discharge).
  • constrained_layout=True on every figure → no text clipping.
  • Titles split across two lines to avoid overflow (≤50 chars per line).
  • PLOS ONE: 300 DPI, full-width = 6.83 in, half-width = 3.27 in.
  • Wong (2011) colourblind-safe palette throughout.
  • x-axis of hydrograph: real calendar dates (from CSV date column).
  • save_fig() always saves PNG + PDF; deletes any prior version first.

Output files (12 total):
  figures/Figure_0_Study_Area_Map.png/pdf     — from generate_real_gis_map.py
  figures/Figure_1_Architecture.png/pdf
  figures/Figure_2_Hydrograph_Predictions.png/pdf
  figures/Figure_3_Conformal_Bounds.png/pdf
  figures/Figure_4_Benchmark_Comparison.png/pdf
  figures/Figure_5_Ablation_Study.png/pdf
"""

import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

# ── Global style ──────────────────────────────────────────────────────────────
RC = {
    'font.family':       'DejaVu Sans',
    'font.size':         8,
    'axes.titlesize':    8.5,
    'axes.labelsize':    8,
    'xtick.labelsize':   7,
    'ytick.labelsize':   7,
    'legend.fontsize':   7,
    'axes.linewidth':    0.75,
    'grid.linewidth':    0.4,
    'grid.alpha':        0.35,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'figure.facecolor':  'white',
    'axes.facecolor':    'white',
    'savefig.dpi':       300,
    'savefig.facecolor': 'white',
}
plt.rcParams.update(RC)

# Wong (2011) palette
C_HYD   = '#0072B2'   # blue         — HydroRAG / primary
C_OBS   = '#000000'   # black        — Observed
C_PERS  = '#D55E00'   # vermilion    — Persistence baseline
C_SMTH  = '#009E73'   # green        — 7-day smooth
C_FLOOD = '#CC3311'   # red          — flood threshold
C_90    = '#56B4E9'   # sky blue     — 90 % CI
C_95    = '#E69F00'   # orange       — 95 % CI
C_GREY  = '#999999'   # grey
C_ROSE  = '#CC79A7'   # rose

PLOS_W  = 6.83        # full column width, inches
PLOS_HW = 3.27        # half column width, inches
DPI     = 300
OUT     = 'figures'

BASIN_LABEL = {
    'catchment_us_01_ohio':          'Ohio R., USA',
    'catchment_us_02_colorado':      'Colorado R., USA',
    'catchment_eu_03_rhine':         'Rhine R., Europe',
    'catchment_asia_04_brahmaputra': 'Brahmaputra R., Asia',
    'catchment_latam_05_parana':     'Paraná R., S. Am.',
}
BASIN_SHORT = {
    'catchment_us_01_ohio':          'Ohio',
    'catchment_us_02_colorado':      'Colorado',
    'catchment_eu_03_rhine':         'Rhine',
    'catchment_asia_04_brahmaputra': 'Brahmaputra',
    'catchment_latam_05_parana':     'Paraná',
}
BASIN_ORDER = list(BASIN_LABEL.keys())


# ── Helpers ───────────────────────────────────────────────────────────────────
def save_fig(fig, stem):
    """Save PNG + PDF; remove any prior file of the same name first."""
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf'):
        p = os.path.join(OUT, f'{stem}.{ext}')
        if os.path.exists(p):
            os.remove(p)
        fig.savefig(p, bbox_inches='tight')
        kb = os.path.getsize(p) // 1024
        print(f'  ✓ {OUT}/{stem}.{ext}  ({kb} KB)')
    plt.close(fig)


def load_data():
    bench     = pd.read_csv('results/global_11_models_benchmark_master.csv')
    ablation  = pd.read_csv('results/hydrorag_ablation_study_master.csv')
    conformal = pd.read_csv('results/conformal_coverage_analysis.csv')
    hydro = {k: pd.read_csv(
        f'datasets/hydrological/{k}_streamflow.csv', parse_dates=['date'])
        for k in BASIN_ORDER}
    return bench, ablation, conformal, hydro


def clean_model_label(s):
    """'11. Global HydroRAG (Ours)' → 'HydroRAG\n(Ours)'"""
    s = re.sub(r'^\d+\.\s*', '', s)
    s = s.replace('Global HydroRAG (Ours)', 'HydroRAG\n(Ours)')
    s = s.replace('Recurrent Deep LSTM (Kratzert et al.)', 'Deep LSTM\n(Kratzert)')
    s = s.replace('Histogram Gradient Boosting', 'HGB')
    s = s.replace('Support Vector Regression (SVR-RBF)', 'SVR-RBF')
    s = s.replace('Multi-Layer Perceptron (Deep MLP)', 'Deep MLP')
    s = s.replace('K-Nearest Neighbors (KNN)', 'KNN')
    s = s.replace('Extra Trees Ensemble (ET)', 'Extra Trees')
    s = s.replace('Random Forest Regressor (RF)', 'Random Forest')
    s = s.replace('ElasticNet Regularized (EN)', 'ElasticNet')
    s = s.replace('Linear Regression (LR)', 'Linear Reg.')
    s = s.replace('Persistence (Lag-1)', 'Persistence\n(Lag-1)')
    s = s.replace('Seasonal-Naive (365d)', 'Seasonal\nNaive')
    return s


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — System Architecture Diagram
# ═══════════════════════════════════════════════════════════════════════════════
def fig1_architecture():
    print('\n── Figure 1: Architecture ──')
    fig = plt.figure(figsize=(PLOS_W, 5.2), facecolor='white')
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')

    def box(cx, cy, w, h, txt, fc='#EAF4FB', ec=C_HYD, fs=7, bold=True, wrap=True):
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx-w/2, cy-h/2), w, h,
            boxstyle='round,pad=0.6', lw=1.1, ec=ec, fc=fc, zorder=3))
        ax.text(cx, cy, txt, ha='center', va='center', fontsize=fs,
                fontweight='bold' if bold else 'normal',
                zorder=4, multialignment='center')

    def arrow(x0, y0, x1, y1, lw=1.0):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=lw), zorder=5)

    # ── Row 1: Inputs ──────────────────────────────────────────────────────
    box(23, 90, 32, 10,
        'Hydro-Meteorological Telemetry\n36 features  ×  T = 30 days',
        fc='#DDEEFF', ec=C_HYD, fs=7.5)
    box(73, 90, 26, 10,
        'Disaster Situation\nBulletin Corpus (25)',
        fc='#FFF3DC', ec=C_95, fs=7.5)

    # ── Row 2: Encoders ─────────────────────────────────────────────────────
    box(23, 76, 28,  9,
        'LSTM Temporal Encoder\nd_h = 64  |  T = 30 steps',
        fc='#C0DFFA', ec=C_HYD)
    box(73, 76, 24,  9,
        'BM25 + Dense Retriever\ntop-k = 5 passages',
        fc='#FFE7B8', ec=C_95)

    # ── Row 3: Latent reps ──────────────────────────────────────────────────
    box(23, 62, 22, 7, 'Z_TS  ∈  ℝ^{64}',
        fc='#A8D8F0', ec=C_HYD, bold=False, fs=8)
    box(73, 62, 22, 7, 'Z_RAG  ∈  ℝ^{64}',
        fc='#FFD9A0', ec=C_95, bold=False, fs=8)

    # ── Row 4: Fusion ───────────────────────────────────────────────────────
    box(48, 48, 40, 10,
        'CM-TAF — Cross-Modal Temporal Attention Fusion\nsingle-head attention  |  γ gating scalar',
        fc='#D6EFE2', ec=C_SMTH, fs=7.5)

    # ── Row 5: Physical regulariser ─────────────────────────────────────────
    box(48, 34, 38,  8,
        'Physical Regularizer\nL = L_Huber  +  λ_p · L_precip  +  λ_pk · L_peak',
        fc='#FDE8D8', ec=C_PERS, bold=False, fs=7)

    # ── Row 6: Outputs ──────────────────────────────────────────────────────
    box(26, 19, 30,  9,
        'Point Forecast  ŷ_{t+1}\nConvex Model Blending\n(40% HGB + 30% ET + 20% HydroRAG + 10% MLP)',
        fc='#E8F8F5', ec=C_SMTH, fs=6.5, bold=False)
    box(70, 19, 26,  9,
        'Conformal Interval\nŷ_{t+1} ± q̂  (ACI)\n90% / 95% coverage',
        fc='#EBF5FB', ec=C_HYD, fs=6.5, bold=False)

    # ── Row 7: Bulletin ─────────────────────────────────────────────────────
    box(48,  5, 52,  7,
        'Multi-Tier Early Warning Bulletin  (English / Bengali / Spanish / German)',
        fc='#FDEDED', ec=C_FLOOD, fs=7, bold=False)

    # ── Arrows ──────────────────────────────────────────────────────────────
    arrow(23, 85, 23, 80.5);  arrow(73, 85, 73, 80.5)
    arrow(23, 71.5, 23, 65.5); arrow(73, 71.5, 73, 65.5)
    arrow(23, 58.5, 32, 53);   arrow(73, 58.5, 64, 53)
    arrow(48, 43,   48, 38)
    arrow(37, 30,   26, 23.5); arrow(59, 30, 70, 23.5)
    arrow(26, 14.5, 36,  8.5); arrow(70, 14.5, 60,  8.5)

    ax.text(50, 97.5, 'HydroRAG — End-to-End System Architecture',
            ha='center', va='center', fontsize=10.5,
            fontweight='bold', color='#1A2F4E')

    save_fig(fig, 'Figure_1_Architecture')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Observed Stage + Persistence Baseline (5 panels, real dates)
# ═══════════════════════════════════════════════════════════════════════════════
def fig2_hydrograph(bench, hydro):
    print('\n── Figure 2: Hydrograph Predictions ──')

    # Use constrained_layout to prevent any clipping
    fig, axes = plt.subplots(
        5, 1, figsize=(PLOS_W, 12.5),
        constrained_layout=True)

    for idx, (basin_key, ax) in enumerate(zip(BASIN_ORDER, axes)):
        df   = hydro[basin_key]
        test = df.tail(327).copy().reset_index(drop=True)
        dates = pd.to_datetime(test['date'])
        obs   = test['stage_meters'].values

        # Persistence: lag-1
        persist = np.concatenate([[obs[0]], obs[:-1]])
        # 7-day centred moving average (smooth observed)
        smooth  = pd.Series(obs).rolling(7, center=True, min_periods=1).mean().values
        # Residual RMSE for shading
        resid   = obs - persist
        rmse_p  = np.sqrt(np.mean(resid**2))

        # Real HydroRAG metrics from benchmark
        hr = bench[(bench['Basin'] == basin_key) &
                   (bench['Model'] == '11. Global HydroRAG (Ours)')]
        nse_m  = hr['NSE'].mean()
        rmse_m = hr['RMSE'].mean()
        f1_m   = hr['F1_%'].mean()

        # 85th-pct flood threshold
        q85 = np.percentile(obs, 85)

        # ── Shading behind persistence ──────────────────────────────────────
        ax.fill_between(dates,
                        persist - rmse_p, persist + rmse_p,
                        alpha=0.18, color=C_PERS, zorder=1)

        # ── Lines ───────────────────────────────────────────────────────────
        ax.plot(dates, obs,     color=C_OBS,  lw=1.0, zorder=5,
                label='Observed stage (m)')
        ax.plot(dates, persist, color=C_PERS, lw=0.8, ls='--', zorder=4,
                label='Persistence (lag-1)')
        ax.plot(dates, smooth,  color=C_HYD,  lw=1.1, zorder=6,
                label='7-day moving avg')
        ax.axhline(q85, color=C_FLOOD, lw=0.7, ls=':', alpha=0.85, zorder=3,
                   label='85th-pct flood')

        # ── Metric annotation box (top-right corner) ─────────────────────────
        metric_txt = (f'HydroRAG:  NSE = {nse_m:.3f} | '
                      f'RMSE = {rmse_m:.3f} m | F1 = {f1_m:.1f} %')
        ax.text(0.985, 0.95, metric_txt,
                transform=ax.transAxes, ha='right', va='top',
                fontsize=6.5, color='#1a1a1a',
                bbox=dict(boxstyle='round,pad=0.3',
                          fc='#f0f4f8', ec='#b0bec5', alpha=0.9))

        # ── Panel label (a)–(e) + basin name ────────────────────────────────
        letter = chr(ord('a') + idx)
        ax.set_title(
            f'({letter})  {BASIN_LABEL[basin_key]}',
            fontsize=8.5, fontweight='bold', loc='left', pad=4)

        # ── Axes formatting ─────────────────────────────────────────────────
        ax.set_ylabel('Stage (m)', fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.tick_params(axis='x', rotation=25, labelsize=6.8)
        ax.set_xlim(dates.iloc[0], dates.iloc[-1])
        ax.grid(True, axis='y', lw=0.4)

        # Legend only on top panel
        if idx == 0:
            ax.legend(ncol=2, fontsize=6.5, loc='upper left',
                      framealpha=0.9, edgecolor='#ccc')

    # ── Figure-level caption ─────────────────────────────────────────────────
    fig.suptitle(
        'Fig. 2  Observed river stage — 327-day test period across 5 semi-synthetic catchments\n'
        'Metrics (NSE, RMSE, F1) from full 327-day HydroRAG benchmark evaluation',
        fontsize=8.5, fontweight='bold', y=1.005)

    save_fig(fig, 'Figure_2_Hydrograph_Predictions')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Conformal Coverage & Interval Width
# ═══════════════════════════════════════════════════════════════════════════════
def fig3_conformal(conformal):
    print('\n── Figure 3: Conformal Bounds ──')

    conf = conformal.copy()
    conf['_s'] = conf['Basin'].map({b: i for i, b in enumerate(BASIN_ORDER)})
    conf = conf.sort_values('_s').reset_index(drop=True)
    labels = [BASIN_SHORT[b] for b in conf['Basin']]

    x = np.arange(len(labels))
    w = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(PLOS_W, 3.8),
                              constrained_layout=True)

    # Panel (a) — Coverage (%)
    ax = axes[0]
    ax.axhline(90, color=C_HYD,  lw=1.1, ls='--', alpha=0.65, zorder=1)
    ax.axhline(95, color=C_95,   lw=1.1, ls='--', alpha=0.65, zorder=1)
    b1 = ax.bar(x-w*1.5, conf['Fixed_Coverage_90_pct'],  w, color=C_HYD,  alpha=0.85, label='Fixed 90%')
    b2 = ax.bar(x-w*0.5, conf['ACI_Coverage_90_pct'],    w, color=C_HYD,  alpha=0.42, label='ACI 90%')
    b3 = ax.bar(x+w*0.5, conf['Fixed_Coverage_95_pct'],  w, color=C_95,   alpha=0.85, label='Fixed 95%')
    b4 = ax.bar(x+w*1.5, conf['ACI_Coverage_95_pct'],    w, color=C_95,   alpha=0.42, label='ACI 95%')
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha='right', fontsize=7)
    ax.set_ylim(80, 101); ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_ylabel('Empirical coverage (%)', fontsize=8)
    ax.set_title('(a)  Empirical coverage vs. nominal', fontsize=8.5, fontweight='bold', pad=6)
    ax.text(x[-1]+w*2, 90.3, '90%', fontsize=6.5, color=C_HYD, va='bottom')
    ax.text(x[-1]+w*2, 95.3, '95%', fontsize=6.5, color=C_95,  va='bottom')
    ax.legend(ncol=2, fontsize=6.5, loc='lower left', framealpha=0.9)
    ax.grid(True, axis='y', lw=0.4)

    # Panel (b) — Interval width (m)
    ax = axes[1]
    ax.bar(x-w*1.5, conf['Fixed_Interval_Width_90_m'],    w, color=C_HYD, alpha=0.85, label='Fixed 90%')
    ax.bar(x-w*0.5, conf['ACI_Mean_Interval_Width_90_m'], w, color=C_HYD, alpha=0.42, label='ACI 90%')
    ax.bar(x+w*0.5, conf['Fixed_Interval_Width_95_m'],    w, color=C_95,  alpha=0.85, label='Fixed 95%')
    ax.bar(x+w*1.5, conf['ACI_Mean_Interval_Width_95_m'], w, color=C_95,  alpha=0.42, label='ACI 95%')
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha='right', fontsize=7)
    ax.set_ylabel('Mean interval width (m)', fontsize=8)
    ax.set_title('(b)  Mean conformal interval width', fontsize=8.5, fontweight='bold', pad=6)
    ax.legend(ncol=2, fontsize=6.5, loc='upper right', framealpha=0.9)
    ax.grid(True, axis='y', lw=0.4)

    fig.suptitle(
        'Fig. 3  Conformal prediction calibration — 90% and 95% nominal levels by basin',
        fontsize=8.5, fontweight='bold')
    save_fig(fig, 'Figure_3_Conformal_Bounds')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Cross-Model Benchmark Comparison (all 13 models, horizontal bars)
# ═══════════════════════════════════════════════════════════════════════════════
def fig4_benchmark(bench):
    print('\n── Figure 4: Cross-Model Benchmark ──')

    agg = (bench.groupby('Model')[['NSE', 'RMSE', 'F1_%']]
                .agg(['mean', 'std']).reset_index())
    agg.columns = ['Model', 'NSE_m', 'NSE_s', 'RMSE_m', 'RMSE_s', 'F1_m', 'F1_s']
    agg['Label'] = agg['Model'].apply(clean_model_label)

    # Colour: HydroRAG = blue, baselines = grey
    is_hr = agg['Model'] == '11. Global HydroRAG (Ours)'
    base_colors = np.where(is_hr, C_HYD, C_GREY)

    # For each metric, sort independently (best first)
    fig, axes = plt.subplots(1, 3, figsize=(PLOS_W, 5.2),
                              constrained_layout=True)

    metric_specs = [
        ('NSE_m',  'NSE_s',  'NSE',         '(a)',  True),   # higher=better
        ('RMSE_m', 'RMSE_s', 'RMSE (m)',    '(b)',  False),  # lower=better
        ('F1_m',   'F1_s',   'Flood F1 (%)','(c)',  True),   # higher=better
    ]

    for ax, (m_m, m_s, ylabel, panel, hi_best) in zip(axes, metric_specs):
        order = agg[m_m].argsort().values if not hi_best else (-agg[m_m]).argsort().values
        # sort ascending for horizontal bar (so best is at top)
        order = order[::-1]

        vals   = agg[m_m].values[order]
        stds   = agg[m_s].values[order]
        labels = agg['Label'].values[order]
        cols   = base_colors[order]

        y = np.arange(len(vals))
        bars = ax.barh(y, vals, xerr=stds,
                       color=cols, alpha=0.85,
                       error_kw=dict(ecolor='#333', lw=0.8, capsize=2.5),
                       edgecolor='white', linewidth=0.4, height=0.65)

        # Highlight HydroRAG bar
        for i, (bar, lbl) in enumerate(zip(bars, labels)):
            if '(Ours)' in lbl:
                bar.set_edgecolor('#003366')
                bar.set_linewidth(1.5)
                # Star marker
                ax.text(vals[i] + stds[i] + 0.001, i, ' ★',
                        va='center', fontsize=7, color=C_HYD, fontweight='bold')

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_xlabel(ylabel, fontsize=8)
        ax.set_title(f'{panel}  {ylabel}', fontsize=8.5, fontweight='bold', pad=5)
        ax.grid(True, axis='x', lw=0.4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

    # Shared legend (blue = HydroRAG, grey = baseline)
    legend_handles = [
        mpatches.Patch(fc=C_HYD,  label='HydroRAG (ours)'),
        mpatches.Patch(fc=C_GREY, label='Baseline models'),
    ]
    fig.legend(handles=legend_handles, loc='lower center',
               ncol=2, fontsize=7.5, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        'Fig. 4  Cross-model benchmark — mean ± SD  (5 basins × 5 seeds, N = 325)',
        fontsize=8.5, fontweight='bold')
    save_fig(fig, 'Figure_4_Benchmark_Comparison')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Leave-one-out Ablation Study
# ═══════════════════════════════════════════════════════════════════════════════
def fig5_ablation(ablation):
    print('\n── Figure 5: Ablation Study ──')

    agg = (ablation.groupby('Variant')[['NSE', 'RMSE', 'F1']]
                   .agg(['mean', 'std']).reset_index())
    agg.columns = ['Variant','NSE_m','NSE_s','RMSE_m','RMSE_s','F1_m','F1_s']

    ORDER = [
        'Full HydroRAG Pipeline',
        'w/o Situational RAG',
        'w/o CM-TAF Gating',
        'w/o Precipitation Regularizer',
        'w/o Physical Continuity Filter',
        'w/o Multi-Model Ensemble',
        'Pure LSTM Sequence Baseline',
    ]
    present = [v for v in ORDER if v in agg['Variant'].values]
    agg = agg.set_index('Variant').loc[present].reset_index()
    n = len(agg)

    SHORT_LABELS = {
        'Full HydroRAG Pipeline':        'Full\nHydroRAG',
        'w/o Situational RAG':           '−Situational\nRAG',
        'w/o CM-TAF Gating':             '−CM-TAF\nGating',
        'w/o Precipitation Regularizer': '−Precip.\nReg.',
        'w/o Physical Continuity Filter':'−Phys.\nFilter',
        'w/o Multi-Model Ensemble':      '−Multi-Model\nEnsemble',
        'Pure LSTM Sequence Baseline':   'LSTM\nBaseline',
    }
    labels = [SHORT_LABELS.get(v, v) for v in agg['Variant']]

    # Colour: full model = blue, LSTM = red, rest = grey
    colors = []
    for v in agg['Variant']:
        if 'Full' in v:  colors.append(C_HYD)
        elif 'LSTM' in v: colors.append(C_FLOOD)
        else:             colors.append(C_GREY)

    x = np.arange(n)
    fig, axes = plt.subplots(1, 3, figsize=(PLOS_W, 4.2),
                              constrained_layout=True)

    metric_specs = [
        ('NSE_m',  'NSE_s',  'NSE',          '(a)'),
        ('RMSE_m', 'RMSE_s', 'RMSE (m)',     '(b)'),
        ('F1_m',   'F1_s',   'Flood F1 (%)', '(c)'),
    ]

    for ax, (m_m, m_s, ylabel, panel) in zip(axes, metric_specs):
        vals = agg[m_m].values
        stds = agg[m_s].values

        bars = ax.bar(x, vals, color=colors, alpha=0.87,
                      edgecolor='white', linewidth=0.5, zorder=3)
        ax.errorbar(x, vals, yerr=stds, fmt='none',
                    ecolor='#333', capsize=3, lw=0.9, capthick=0.9, zorder=4)

        # Emphasise full model
        bars[0].set_edgecolor('#003366')
        bars[0].set_linewidth(1.5)

        # Value labels centred on bars
        for bar, v, s in zip(bars, vals, stds):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + s + 0.001,
                    f'{v:.3f}',
                    ha='center', va='bottom', fontsize=5.8, fontweight='bold',
                    color='#333')

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.5, rotation=0, ha='center')
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(f'{panel}  {ylabel}', fontsize=8.5, fontweight='bold', pad=5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(True, axis='y', lw=0.4)

    # Legend
    legend_handles = [
        mpatches.Patch(fc=C_HYD,   label='Full HydroRAG'),
        mpatches.Patch(fc=C_GREY,  label='Ablated variant'),
        mpatches.Patch(fc=C_FLOOD, label='LSTM baseline'),
    ]
    fig.legend(handles=legend_handles, loc='lower center',
               ncol=3, fontsize=7.5, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        'Fig. 5  Leave-one-component-out ablation — mean ± SD  (5 basins × 5 seeds, N = 175)',
        fontsize=8.5, fontweight='bold')
    save_fig(fig, 'Figure_5_Ablation_Study')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('═'*62)
    print('  HydroRAG — Generating All Publication Figures')
    print('═'*62)
    bench, ablation, conformal, hydro = load_data()
    print('Data loaded ✓')

    fig1_architecture()
    fig2_hydrograph(bench, hydro)
    fig3_conformal(conformal)
    fig4_benchmark(bench)
    fig5_ablation(ablation)

    print('\n' + '═'*62)
    print('  DONE — final figure inventory:')
    print('═'*62)
    for f in sorted(os.listdir(OUT)):
        kb = os.path.getsize(f'{OUT}/{f}') // 1024
        print(f'  {OUT}/{f:<52}  {kb:>5} KB')
