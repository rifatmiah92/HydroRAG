"""
generate_publication_figures.py — HydroRAG Publication Figures & Data Export (PLOS ONE Compliant)
=================================================================================================
Generates all publication figures at 300 DPI PNG + LZW-compressed 300 DPI TIFF (figures_tiff/):
  1. Figure 1: System Architecture (Forward LSTM d_h=64, 36 features, d_e=384, d_k=32, CM-TAF, 0.033 ms synthesis, zero navy banner)
  2. Figure 2: Verified Gauge Locations (Natural Earth 1:10m vectors; preserved clean PNG -> TIFF)
  3. Figure 3: Benchmark Performance Comparison (ALL 14 benchmark models, clean panel spacing)
  4. Figure 4: Actual Target vs HydroRAG and Strong Forecasts (327-day holdout test hydrographs)
  5. Figure 5: Comprehensive Ablation Study (14 ablated variants vs Full HydroRAG, clean tick/title layout)
  6. Figure 6: Conformal Prediction Bounds & Coverage (90%, 95% coverage & width efficiency)
  7. Figure 7: Cross-Modal Attention Diagnostics (Heatmap, boundary collapse profile, entropy distribution)
  8. Figure 8: Authentic USGS Observational Validation (5-seed NSE mean ± SD) & All 6 Operational Stress Scenarios
"""

import os
import sys
import shutil
import json
import tempfile
import numpy as np
import pandas as pd
from PIL import Image

os.environ['MPLCONFIGDIR'] = os.path.join(tempfile.gettempdir(), 'matplotlib_hydrorag')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DAILY_DIR = os.path.join(RESULTS_DIR, "DAILY_PREDICTIONS")
FIG_OUT_DIR = os.path.join(ROOT_DIR, "figures")
TIFF_OUT_DIR = os.path.join(ROOT_DIR, "figures_tiff")
DATA_OUT_DIR = os.path.join(ROOT_DIR, "FIGURE_DATA")

os.makedirs(FIG_OUT_DIR, exist_ok=True)
os.makedirs(TIFF_OUT_DIR, exist_ok=True)
os.makedirs(DATA_OUT_DIR, exist_ok=True)

PLOS_FULL_W = 6.83    # 17.35 cm full 2-column width (inches)
DPI = 300

RC = {
    'font.family':       'DejaVu Sans',
    'font.size':         8,
    'axes.titlesize':    8.2,
    'axes.labelsize':    8,
    'xtick.labelsize':   7,
    'ytick.labelsize':   7,
    'legend.fontsize':   6.5,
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

C_BLUE   = '#0072B2'   # HydroRAG / primary
C_OBS    = '#000000'   # Observed ground truth
C_PERS   = '#D55E00'   # Vermilion / Persistence baseline
C_GREEN  = '#009E73'   # Bluish green / Tree Ensembles
C_RED    = '#CC3311'   # Red / Flood alert threshold
C_90     = '#56B4E9'   # Sky blue / 90% Fixed Conformal
C_95     = '#E69F00'   # Orange / 95% Fixed Conformal
C_GREY   = '#777777'   # Muted grey
C_ROSE   = '#CC79A7'   # Reddish purple / LSTM
C_RIDGE  = '#44AA99'   # Teal / Ridge regression


def save_publication_figure(fig, stem):
    """Save 300 DPI PNG and LZW-compressed 300 DPI TIFF per PLOS ONE requirements."""
    png_path = os.path.join(FIG_OUT_DIR, f"{stem}.png")
    tif_path = os.path.join(TIFF_OUT_DIR, f"{stem}.tif")
    if os.path.exists(png_path):
        os.remove(png_path)
    fig.savefig(png_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    with Image.open(png_path) as im:
        im_rgb = im.convert("RGB")
        im_rgb.save(tif_path, format="TIFF", dpi=(DPI, DPI), compression="tiff_lzw")
    kb_png = os.path.getsize(png_path) // 1024
    kb_tif = os.path.getsize(tif_path) // 1024
    print(f"  [SAVED] {stem}.png ({kb_png} KB) | {stem}.tif ({kb_tif} KB, 300 DPI LZW)")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: System Architecture Diagram (Forward LSTM d_h=64, 0.033 ms, Zero Navy)
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figure_1():
    print("\n>>> Generating Figure 1: System Architecture...")
    fig = plt.figure(figsize=(7.5, 9.4), facecolor='white', dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    def box(cx, cy, w, h, txt, fc='#EAF4FB', ec=C_BLUE, fs=7.0, bold=True, zorder=3, text_color='#1A252C', ha='center', linespacing=1.32):
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx - w/2, cy - h/2), w, h,
            boxstyle='round,pad=0.5', lw=1.2, ec=ec, fc=fc, zorder=zorder))
        tx = cx if ha == 'center' else (cx - w/2 + 2.0)
        ax.text(tx, cy, txt, ha=ha, va='center', fontsize=fs, color=text_color,
                fontweight='bold' if bold else 'normal', zorder=zorder+1, multialignment=ha, linespacing=linespacing)

    def arrow(x0, y0, x1, y1, lw=1.2, color='#334155'):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=6)

    # Monochrome academic banner (dark charcoal #222222, zero navy blue)
    ax.fill_between([0, 100], [96.2, 96.2], [100.0, 100.0], color='#222222')
    ax.text(50, 98.1, 'HydroRAG: Dual-Stream Multimodal Architecture & Early Warning Pipeline',
            ha='center', va='center', fontsize=10.5, fontweight='bold', color='white')

    # Tier 1: Input Data Streams
    box(26, 90.0, 46, 9.2,
        'STREAM 1: Numerical Telemetry Time Series\n'
        '36 Domain Features  ×  T = 30 Days Lookback\n'
        '(Stage Lags, Precipitation Sums, PET Indices)',
        fc='#F3F7FA', ec=C_BLUE, fs=7.0)

    box(74, 90.0, 46, 9.2,
        'STREAM 2: Disaster Bulletin Text Corpus\n'
        '25 Curated Flood Situation Reports & Advisories\n'
        '(Causal Filter: t_pub < t Prevents Leakage)',
        fc='#FDF8EE', ec=C_95, fs=7.0)

    # Tier 2: Encoders (Verified forward LSTM d_h=64 & hybrid text projection)
    box(26, 75.0, 46, 10.5,
        'Sequential Temporal Encoder (Forward LSTM)\n'
        'Hidden Dimension: d_h = 64  (Uni-Directional Units)\n'
        'Temporal Telemetry Hidden Sequence:\n'
        'Z_TS = [h_1, ..., h_30]  ∈ ℝ^{B × 30 × 64}',
        fc='#E6F1F8', ec=C_BLUE, fs=6.9)

    box(74, 75.0, 46, 10.5,
        'Causal Hybrid Dense-Sparse Text Retriever\n'
        '40% Okapi BM25 + 60% Dense all-MiniLM-L6-v2\n'
        'Hybrid Weight λ_r = 0.40  |  d_e = 384 → d_h = 64\n'
        'Projected Context: Z_RAG = ReLU(W_txt e + b_txt) ∈ ℝ^{B×64}',
        fc='#FBF0D9', ec=C_95, fs=6.8)

    # Tier 3: Cross-Modal Temporal Attention Fusion (CM-TAF)
    ax.add_patch(mpatches.FancyBboxPatch(
        (50 - 94/2, 56.5 - 14.0/2), 94, 14.0,
        boxstyle='round,pad=0.5', lw=1.2, ec=C_GREEN, fc='#EDF8F4', zorder=3))
    ax.text(50, 61.2, 'Cross-Modal Temporal Attention Fusion (CM-TAF)',
            ha='center', va='center', fontsize=7.8, fontweight='bold', color='#11332B', zorder=4)
    cm_taf_eqs = (
        'Projections (Eq 11):  Q = Z_RAG W_Q ∈ ℝ^{B×32}   |   K = Z_TS W_K ∈ ℝ^{B×30×32}   |   V = Z_TS W_V ∈ ℝ^{B×30×64}\n'
        'Attention & Context (Eqs 12–13):  A = softmax(Q K^T / √32) ∈ ℝ^{B×30}   |   C = ∑_{τ=1}^{30} A_τ V_τ ∈ ℝ^{B×64}\n'
        'Gated Residual Fusion (Eq 13):  Z_fused = LayerNorm(h_T + γ C) ∈ ℝ^{B×64}   (γ = Learnable Gating Parameter)'
    )
    ax.text(50, 54.2, cm_taf_eqs, ha='center', va='center', fontsize=6.15, fontweight='normal',
            color='#1A252C', zorder=4, multialignment='center', linespacing=1.35)

    # Tier 4: Training Loss vs Inference
    ax.add_patch(mpatches.FancyBboxPatch(
        (3, 14.8), 46, 32.8, boxstyle='round,pad=0.6', lw=1.3, ls='--', ec=C_PERS, fc='#FDF4EC', zorder=2))
    ax.text(26, 45.4, '[TRAINING PHASE: Multi-Objective Loss Formulation]',
            ha='center', va='center', fontsize=7.5, fontweight='bold', color=C_PERS, zorder=4)

    train_txt = (
        "Multi-Objective Regularized Loss (Eqs 14–17):\n\n"
        "• Primary Huber Loss (Eq 14; δ = 0.25σ_y):\n"
        "  ℒ_Huber = 0.5 e²  (|e| ≤ δ);  δ|e| − 0.5δ²  (|e| > δ)\n\n"
        "• Rainfall Underprediction Penalty (Eq 15; λ_precip = 0.20):\n"
        "  ℒ_precip = (1/B) ∑ 𝕀(P_b > 25 ∧ ŷ < y) (y − ŷ)² (P_b / 50)\n\n"
        "• Extreme Flood Crest Penalty (Eq 16; λ_peak = 0.15):\n"
        "  ℒ_peak = (1/B) ∑ 𝕀(y > y_85%) (ŷ − y)²\n\n"
        "• Autograd backpropagation across differentiable tensors"
    )
    box(26, 29.8, 43, 27.2, train_txt, fc='#FFFFFF', ec=C_PERS, fs=6.05, bold=False, ha='left', linespacing=1.22)

    ax.add_patch(mpatches.FancyBboxPatch(
        (51, 14.8), 46, 32.8, boxstyle='round,pad=0.6', lw=1.3, ls='-', ec=C_BLUE, fc='#F1F7FB', zorder=2))
    ax.text(74, 45.4, '[INFERENCE PHASE: Blending & Conformal ACI]',
            ha='center', va='center', fontsize=7.5, fontweight='bold', color=C_BLUE, zorder=4)

    infer_txt = (
        "Convex Multi-Model Blending Ensemble (Eq 19):\n\n"
        "• ŷ_ens = 0.40 ŷ_HGB + 0.30 ŷ_ET\n"
        "         + 0.20 ŷ_HydroRAG + 0.10 ŷ_MLP\n"
        "  (Decision tree models command 70% aggregate weight)\n\n"
        "Operational Hydraulics & Conformal Bounds (Eqs 20–21):\n\n"
        "• Post-hoc continuity check (Eq 18): 0.98 ŷ_t damper\n"
        "• Online Adaptive Conformal Inference (ACI, γ = 0.005):\n"
        "  α_{t+1} = clip(α_t + γ(α − err_t))  →  tracks flood peaks\n"
        "• Certified Bounds: [ŷ − q̂, ŷ + q̂] (90% & 95% nominal)\n"
        "• Warning Tiers: Advisory (y_75), Watch (y_85), Warning (y_95)"
    )
    box(74, 29.8, 43, 27.2, infer_txt, fc='#FFFFFF', ec=C_BLUE, fs=6.0, bold=False, ha='left', linespacing=1.20)

    # Tier 5: Multilingual Warning Bulletin Output (Exact Table 10 timings)
    t5_txt = (
        'Automated Multilingual Early Warning Advisory Dissemination (5 Global Languages)\n'
        'English (NOAA NWS)  •  Spanish (CENAPRED)  •  German (DWD / FOEN)  •  Bengali (BWDB FFWC)  •  Portuguese (CEMADEN)\n'
        'End-to-End Cycle: 0.959 ms (Warm) / 0.994 ms (Cold)   |   5-Language Synthesis: 0.033 ms (Table 10)\n'
        '(In-memory CPU pass executes in < 1 ms; external sensor telemetry polling latency is 250–1,500 ms)'
    )
    box(50, 6.75, 94, 10.5, t5_txt, fc='#FDF0EE', ec=C_RED, fs=6.25, bold=False, linespacing=1.30)

    arrow(26, 85.0, 26, 80.5)
    arrow(74, 85.0, 74, 80.5)
    arrow(26, 69.5, 36, 63.8)
    arrow(74, 69.5, 64, 63.8)
    arrow(26, 49.2, 26, 47.6, lw=1.3, color=C_PERS)
    arrow(74, 49.2, 74, 47.6, lw=1.3, color=C_BLUE)
    arrow(74, 14.6, 74, 12.2, lw=1.3, color=C_RED)

    save_publication_figure(fig, "Figure_1_Architecture")

    spec_data = {
        "figure": "Figure 1",
        "title": "Dual-Stream Multimodal Architecture & Early Warning Pipeline",
        "telemetry_features": 36,
        "lookback_timesteps": 30,
        "lstm_type": "Forward uni-directional LSTM",
        "lstm_hidden_dim": 64,
        "text_corpus_documents": 25,
        "text_embedding_model": "all-MiniLM-L6-v2 (d_e=384)",
        "bm25_dense_fusion_weight_lambda_r": 0.40,
        "text_projection_dim": 64,
        "attention_key_dim": 32,
        "attention_query_dim": 32,
        "attention_value_dim": 64,
        "multilingual_synthesis_mean_ms": 0.03264,
        "end_to_end_warm_ms": 0.95894,
    }
    with open(os.path.join(DATA_OUT_DIR, "Figure_1_architecture_specs.json"), "w", encoding="utf-8") as f:
        json.dump(spec_data, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Study Area Map (convert verified Natural Earth map to TIFF)
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figure_2():
    print("\n>>> Exporting Figure 2: Study Area Map to TIFF...")
    png_path = os.path.join(FIG_OUT_DIR, "Figure_2_Study_Area_Map.png")
    tif_path = os.path.join(TIFF_OUT_DIR, "Figure_2_Study_Area_Map.tif")
    if os.path.exists(png_path):
        with Image.open(png_path) as im:
            im.convert("RGB").save(tif_path, format="TIFF", dpi=(DPI, DPI), compression="tiff_lzw")
        print(f"  [SAVED] Figure_2_Study_Area_Map.tif ({os.path.getsize(tif_path)//1024} KB, 300 DPI LZW)")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Benchmark Performance Comparison (ALL 14 models matching Table 5)
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figure_3():
    print("\n>>> Generating Figure 3: Benchmark Performance Comparison (All 14 Models)...")
    t5_csv = os.path.join(ROOT_DIR, "FINAL_TABLES", "Table_5_Benchmark_Master_Results.csv")
    df_plot = pd.read_csv(t5_csv)

    short_map = {
        "00-A. Persistence (Lag-1)": "Persist.",
        "00-B. Seasonal-Naive (365d)": "Seas. Naive",
        "00-C. Autoregressive Hydrometry (AR-Stage)": "AR-Stage",
        "01. Linear Regression (OLS)": "OLS",
        "02. ElasticNet Regularized (EN)": "ElasticNet",
        "03. Ridge Regression (L2)": "Ridge (L2)",
        "04. Support Vector Regression (SVR-RBF)": "SVR-RBF",
        "05. K-Nearest Neighbors (KNN)": "KNN",
        "06. Multi-Layer Perceptron (Deep MLP)": "Deep MLP",
        "07. Extra Trees Ensemble (ET)": "Extra Trees",
        "08. Random Forest Regressor (RF)": "Random For.",
        "09. Histogram Gradient Boosting (HGB)": "HGB",
        "10. Kratzert-style Hydrological LSTM": "Kratzert LSTM",
        "11. Global HydroRAG (Full Pipeline)": "HydroRAG",
    }
    df_plot["Short_Label"] = df_plot["Model_Name"].map(short_map)

    fig, axes = plt.subplots(2, 2, figsize=(PLOS_FULL_W, 6.0), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.08, hspace=0.08)

    colors = [
        C_PERS, '#888888', '#888888',
        C_RIDGE, C_RIDGE, C_RIDGE,
        '#999999', '#999999', C_GREY,
        C_GREEN, C_GREEN, C_GREEN,
        C_ROSE, C_BLUE,
    ]
    x = np.arange(len(df_plot))

    # Panel (a) NSE
    ax = axes[0, 0]
    ax.bar(x, df_plot["NSE_mean"], yerr=df_plot["NSE_std"], capsize=2.0, color=colors, edgecolor='#333333', lw=0.55, alpha=0.88)
    ax.axhline(0, color='#333333', lw=0.6, ls='--')
    ax.set_ylabel("Nash–Sutcliffe Efficiency (NSE)", fontsize=7.5)
    ax.set_title("(a) Point Skill: NSE (Mean ± SD)", loc='left', fontsize=8.0, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.set_ylim(-0.30, 1.05)
    ax.grid(axis='y', ls=':', alpha=0.5)

    # Panel (b) KGE'
    ax = axes[0, 1]
    ax.bar(x, df_plot["KGE_mean"], yerr=df_plot["KGE_std"], capsize=2.0, color=colors, edgecolor='#333333', lw=0.55, alpha=0.88)
    ax.axhline(0, color='#333333', lw=0.6, ls='--')
    ax.set_ylabel("Modified KGE' (2012)", fontsize=7.5)
    ax.set_title("(b) Dynamics: KGE'-2012 (Mean ± SD)", loc='left', fontsize=8.0, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis='y', ls=':', alpha=0.5)

    # Panel (c) RMSE
    ax = axes[1, 0]
    ax.bar(x, df_plot["RMSE_mean"], yerr=df_plot["RMSE_std"], capsize=2.0, color=colors, edgecolor='#333333', lw=0.55, alpha=0.88)
    ax.set_ylabel("Root Mean Square Error (m)", fontsize=7.5)
    ax.set_title("(c) Forecast Error: RMSE (m)", loc='left', fontsize=8.0, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["Short_Label"], rotation=48, ha='right', fontsize=6.0)
    ax.set_ylim(0, 0.22)
    ax.grid(axis='y', ls=':', alpha=0.5)

    # Panel (d) |PE|%
    ax = axes[1, 1]
    ax.bar(x, df_plot["Peak_Err_mean"], yerr=df_plot["Peak_Err_std"], capsize=2.0, color=colors, edgecolor='#333333', lw=0.55, alpha=0.88)
    ax.set_ylabel("Peak Crest Error (|PE|, %)", fontsize=7.5)
    ax.set_title("(d) Crest Magnitude Error (|PE|, %)", loc='left', fontsize=8.0, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["Short_Label"], rotation=48, ha='right', fontsize=6.0)
    ax.set_ylim(0, 8.5)
    ax.grid(axis='y', ls=':', alpha=0.5)

    save_publication_figure(fig, "Figure_3_Benchmark_Comparison")
    df_plot.to_csv(os.path.join(DATA_OUT_DIR, "Figure_3_benchmark_performance_data.csv"), index=False)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Holdout 327-Day Test Hydrographs
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figure_4():
    print("\n>>> Generating Figure 4: Holdout Test Hydrographs (327 days)...")
    ohio_csv = os.path.join(DAILY_DIR, "predictions_catchment_us_01_ohio.csv")
    brahma_csv = os.path.join(DAILY_DIR, "predictions_catchment_sa_01_brahmaputra.csv")

    df_ohio = pd.read_csv(ohio_csv)
    df_brahma = pd.read_csv(brahma_csv)
    df_ohio = df_ohio[df_ohio["Seed"] == 42].copy()
    df_brahma = df_brahma[df_brahma["Seed"] == 42].copy()
    df_ohio["Date"] = pd.to_datetime(df_ohio["Date"])
    df_brahma["Date"] = pd.to_datetime(df_brahma["Date"])

    def extract_series(df_catch):
        piv = df_catch.pivot(index="Date", columns="Model_Name", values="Predicted_Target")
        piv["Observed"] = df_catch.groupby("Date")["Observed_Target"].first()
        return piv

    piv_ohio = extract_series(df_ohio)
    piv_brahma = extract_series(df_brahma)

    fig, axes = plt.subplots(2, 1, figsize=(PLOS_FULL_W, 6.2), constrained_layout=True)

    # Panel A: Ohio River
    ax = axes[0]
    ax.plot(piv_ohio.index, piv_ohio["Observed"], label="Observed Target Stage", color=C_OBS, lw=1.2, zorder=5)
    ax.plot(piv_ohio.index, piv_ohio["11. Global HydroRAG (Full Pipeline)"], label="HydroRAG Full Blend", color=C_BLUE, lw=1.1, ls='-', zorder=4)
    ax.plot(piv_ohio.index, piv_ohio["03. Ridge Regression (L2)"], label="Ridge Regression (L2)", color=C_RIDGE, lw=1.0, ls='--', zorder=3)
    ax.plot(piv_ohio.index, piv_ohio["10. Kratzert-style Hydrological LSTM"], label="Kratzert LSTM", color=C_ROSE, lw=0.9, ls=':', zorder=2)
    q85_ohio = np.percentile(piv_ohio["Observed"].dropna(), 85)
    ax.axhline(q85_ohio, color=C_RED, lw=0.8, ls='-.', alpha=0.75, label=f"Watch Threshold (y_85 = {q85_ohio:.2f} m)")
    ax.set_ylabel("Semi-Synthetic Stage (m)", fontsize=7.5)
    ax.set_title("(a) Ohio River Basin (Allegheny) — 327-Day Holdout Test Forecasts (Q_t = 125 y_t − 250 Proxy)", loc='left', fontsize=8, fontweight='bold')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.set_ylim(2.05, 3.16)
    ax.grid(ls=':', alpha=0.5)
    ax.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=6.2, ncol=3)

    # Panel B: Brahmaputra River
    ax = axes[1]
    ax.plot(piv_brahma.index, piv_brahma["Observed"], label="Observed Target Stage", color=C_OBS, lw=1.2, zorder=5)
    ax.plot(piv_brahma.index, piv_brahma["11. Global HydroRAG (Full Pipeline)"], label="HydroRAG Full Blend", color=C_BLUE, lw=1.1, ls='-', zorder=4)
    ax.plot(piv_brahma.index, piv_brahma["03. Ridge Regression (L2)"], label="Ridge Regression (L2)", color=C_RIDGE, lw=1.0, ls='--', zorder=3)
    ax.plot(piv_brahma.index, piv_brahma["10. Kratzert-style Hydrological LSTM"], label="Kratzert LSTM", color=C_ROSE, lw=0.9, ls=':', zorder=2)
    q85_brahma = np.percentile(piv_brahma["Observed"].dropna(), 85)
    ax.axhline(q85_brahma, color=C_RED, lw=0.8, ls='-.', alpha=0.75, label=f"Alert Threshold (y_85 = {q85_brahma:.2f} m)")
    ax.set_ylabel("Semi-Synthetic Stage (m)", fontsize=7.5)
    ax.set_title("(b) Brahmaputra River Basin (Bahadurabad) — 327-Day Transboundary Monsoon Inflow Period", loc='left', fontsize=8, fontweight='bold')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.set_ylim(1.75, 8.10)
    ax.grid(ls=':', alpha=0.5)
    ax.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=6.2, ncol=3)

    save_publication_figure(fig, "Figure_4_Hydrograph_Predictions")
    piv_ohio["Basin"] = "catchment_us_01_ohio"
    piv_brahma["Basin"] = "catchment_sa_01_brahmaputra"
    pd.concat([piv_ohio.reset_index(), piv_brahma.reset_index()], ignore_index=True).to_csv(
        os.path.join(DATA_OUT_DIR, "Figure_4_hydrograph_saved_predictions.csv"), index=False
    )


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5: Comprehensive Ablation Study (clean ticks + zero title collision)
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figure_5():
    print("\n>>> Generating Figure 5: Comprehensive Ablation Study...")
    df_pair = pd.read_csv(os.path.join(RESULTS_DIR, "ABLATION_PAIRED_DIFFERENCES.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(PLOS_FULL_W, 4.7), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.08)

    y_pos = np.arange(len(df_pair))
    labels = [
        "02. Numerical Ensemble (No Text)",
        "03. Core Only (No Ensemble)",
        "04. No Text (Zero Vector)",
        "05. No Cross-Attention",
        "06. Linear Concatenation",
        "07. Self-Attention (w/o RAG)",
        "08. Random Gaussian Text",
        "09. Temporally Shuffled Text",
        "10. No Precipitation Loss",
        "11. No Peak Crest Loss",
        "12. No Continuity Filter",
        "13. No Discharge Predictors",
        "14. Pure LSTM Sequence",
        "15. Ridge Regression",
    ]

    ax = axes[0]
    bars = ax.barh(y_pos, df_pair["Mean_Delta_NSE"], color=C_BLUE, edgecolor='#333333', lw=0.6, alpha=0.88)
    for i, b in enumerate(bars):
        if "02." in df_pair.loc[i, "Ablated_Variant"]:
            b.set_color(C_GREEN)
        elif "15." in df_pair.loc[i, "Ablated_Variant"]:
            b.set_color(C_RIDGE)
    ax.axvline(0, color='#333333', lw=0.8, ls='-')
    ax.axvline(0.01, color=C_PERS, lw=0.8, ls='--', label="|ΔNSE| = 0.01 threshold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xticks([-0.01, 0.00, 0.01, 0.02, 0.03])
    ax.set_xlim(-0.014, 0.029)
    ax.set_xlabel("Paired ΔNSE (Full − Ablated)", fontsize=7.5)
    ax.set_title("(a) Skill Difference: ΔNSE (N=375)", loc='left', fontsize=7.9, fontweight='bold')
    ax.grid(axis='x', ls=':', alpha=0.5)
    ax.legend(loc='lower right', fontsize=6.0, framealpha=0.92)

    ax = axes[1]
    err_low = df_pair["Mean_Delta_RMSE_m"] - df_pair["RMSE_Bootstrap_CI_95_Lower"]
    err_high = df_pair["RMSE_Bootstrap_CI_95_Upper"] - df_pair["Mean_Delta_RMSE_m"]
    ax.errorbar(df_pair["Mean_Delta_RMSE_m"], y_pos, xerr=[err_low, err_high],
                fmt='o', color=C_BLUE, ecolor='#333333', elinewidth=1.0, capsize=2.5, markersize=4.5)
    ax.axvline(0, color='#333333', lw=0.8, ls='-')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel("Paired ΔRMSE (m, 95% CI)", fontsize=7.5)
    ax.set_title("(b) Continuous Error: ΔRMSE (m)", loc='left', fontsize=7.9, fontweight='bold')
    ax.grid(axis='x', ls=':', alpha=0.5)

    save_publication_figure(fig, "Figure_5_Ablation_Study")
    df_pair.to_csv(os.path.join(DATA_OUT_DIR, "Figure_5_ablation_paired_differences.csv"), index=False)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6: Conformal Prediction Bounds, Coverage & Interval Widths
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figure_6():
    print("\n>>> Generating Figure 6: Conformal Prediction Bounds & Coverage...")
    df_conf = pd.read_csv(os.path.join(RESULTS_DIR, "CONFORMAL_RESULTS_MASTER.csv"))
    df_semi = df_conf[df_conf["Dataset_Type"] == "International_Semi_Synthetic"].copy()
    agg = df_semi.groupby(["Model_Label", "Nominal_Coverage", "Conformal_Mode"]).agg({
        "Empirical_Coverage_Pct": "mean",
        "Mean_Interval_Width": "mean",
        "Winkler_Score": "mean",
        "Coverage_Baseflow_Pct": "mean",
        "Coverage_PeakFlow_Pct": "mean"
    }).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(PLOS_FULL_W, 4.1), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.07)

    models = ["Persistence", "Ridge", "Numerical_Ensemble", "LSTM", "HydroRAG"]
    m_labels = ["Persist.", "Ridge", "Num. Ens.", "LSTM", "HydroRAG"]
    x = np.arange(len(models))
    w = 0.35

    df_90 = agg[agg["Nominal_Coverage"] == "90%"]
    fixed_90 = [df_90[(df_90["Model_Label"] == m) & (df_90["Conformal_Mode"] == "Fixed")]["Empirical_Coverage_Pct"].values[0] for m in models]
    aci_90 = [df_90[(df_90["Model_Label"] == m) & (df_90["Conformal_Mode"] == "Adaptive")]["Empirical_Coverage_Pct"].values[0] for m in models]

    ax = axes[0]
    ax.bar(x - w/2, fixed_90, width=w, label="Fixed Split", color=C_90, edgecolor='#333333', lw=0.6)
    ax.bar(x + w/2, aci_90, width=w, label="Adaptive (ACI)", color=C_BLUE, edgecolor='#333333', lw=0.6)
    ax.axhline(90.0, color=C_RED, lw=1.0, ls='--', label="Target (90%)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, rotation=40, ha='right', fontsize=6.6)
    ax.set_ylabel("Empirical Coverage (%)", fontsize=7.5)
    ax.set_title("(a) 90% Conformal Coverage", loc='left', fontsize=7.8, fontweight='bold')
    ax.set_ylim(75, 105)
    ax.grid(axis='y', ls=':', alpha=0.5)
    ax.legend(loc='upper center', ncol=2, fontsize=5.5, framealpha=0.92)

    df_95 = agg[agg["Nominal_Coverage"] == "95%"]
    fixed_95 = [df_95[(df_95["Model_Label"] == m) & (df_95["Conformal_Mode"] == "Fixed")]["Empirical_Coverage_Pct"].values[0] for m in models]
    aci_95 = [df_95[(df_95["Model_Label"] == m) & (df_95["Conformal_Mode"] == "Adaptive")]["Empirical_Coverage_Pct"].values[0] for m in models]

    ax = axes[1]
    ax.bar(x - w/2, fixed_95, width=w, label="Fixed Split", color=C_95, edgecolor='#333333', lw=0.6)
    ax.bar(x + w/2, aci_95, width=w, label="Adaptive (ACI)", color=C_PERS, edgecolor='#333333', lw=0.6)
    ax.axhline(95.0, color=C_RED, lw=1.0, ls='--', label="Target (95%)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, rotation=40, ha='right', fontsize=6.6)
    ax.set_ylabel("Empirical Coverage (%)", fontsize=7.5)
    ax.set_title("(b) 95% Conformal Coverage", loc='left', fontsize=7.8, fontweight='bold')
    ax.set_ylim(85, 104)
    ax.grid(axis='y', ls=':', alpha=0.5)
    ax.legend(loc='upper center', ncol=2, fontsize=5.5, framealpha=0.92)

    width_fixed_90 = [df_90[(df_90["Model_Label"] == m) & (df_90["Conformal_Mode"] == "Fixed")]["Mean_Interval_Width"].values[0] for m in models]
    width_aci_90 = [df_90[(df_90["Model_Label"] == m) & (df_90["Conformal_Mode"] == "Adaptive")]["Mean_Interval_Width"].values[0] for m in models]

    ax = axes[2]
    ax.bar(x - w/2, width_fixed_90, width=w, label="Fixed Width", color=C_90, edgecolor='#333333', lw=0.6)
    ax.bar(x + w/2, width_aci_90, width=w, label="ACI Width", color=C_BLUE, edgecolor='#333333', lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, rotation=40, ha='right', fontsize=6.6)
    ax.set_ylabel("Mean Interval Width (m)", fontsize=7.5)
    ax.set_title("(c) 90% Interval Width (m)", loc='left', fontsize=7.8, fontweight='bold')
    ax.set_ylim(0, 0.50)
    ax.grid(axis='y', ls=':', alpha=0.5)
    ax.legend(loc='upper left', fontsize=5.8, framealpha=0.92)

    save_publication_figure(fig, "Figure_6_Conformal_Bounds")
    agg.to_csv(os.path.join(DATA_OUT_DIR, "Figure_6_conformal_coverage_and_intervals.csv"), index=False)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 7: Cross-Modal Attention Diagnostics (clean tick labels + spacing)
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figure_7():
    print("\n>>> Generating Figure 7: Cross-Modal Attention Diagnostics...")
    data = np.load(os.path.join(RESULTS_DIR, "attention_matrices.npz"))
    A_matrix = data["attention_matrix"]
    mean_profile = data["mean_attention_profile"]
    std_profile = data["std_attention_profile"]
    entropy_arr = data["entropy_array"]

    fig, axes = plt.subplots(1, 3, figsize=(PLOS_FULL_W, 3.8), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.06, wspace=0.09)

    ax = axes[0]
    im = ax.imshow(A_matrix[100:160, :], aspect='auto', cmap='Blues', origin='upper')
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xticklabels(["t-30d", "t-24d", "t-18d", "t-12d", "t-6d"], fontsize=6.0)
    ax.set_xlabel("Antecedent Lag", fontsize=7.5)
    ax.set_ylabel("Test Days (60-Day Slice)", fontsize=7.5)
    ax.set_title("(a) Attention Heatmap", loc='left', fontsize=7.9, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.04)
    cbar.set_label("Weight A_τ", fontsize=6.5)

    ax = axes[1]
    lags = np.arange(1, 31)
    ax.plot(lags, mean_profile, color=C_BLUE, lw=1.3, marker='o', markersize=2.8, label="Mean (Seed 404)")
    ax.fill_between(lags, np.clip(mean_profile - std_profile, 0, 1), np.clip(mean_profile + std_profile, 0, 1),
                    color='#BAE6FD', alpha=0.45, label="±1 SD")
    ax.axhline(y=1.0/30.0, color=C_RED, ls='--', lw=1.0, label="Uniform (3.3%)")
    ax.scatter([1], [mean_profile[0]], color=C_RED, s=34, zorder=5, label=f"A_0 = {mean_profile[0]*100:.1f}%")
    ax.set_xticks([1, 7, 13, 19, 25])
    ax.set_xticklabels(["t-30d", "t-24d", "t-18d", "t-12d", "t-6d"], fontsize=6.0)
    ax.set_xlabel("Lookback Horizon", fontsize=7.5)
    ax.set_ylabel("Mean Attention Weight A_τ", fontsize=7.5)
    ax.set_title("(b) Boundary Collapse", loc='left', fontsize=7.9, fontweight='bold')
    ax.set_ylim(-0.05, 1.08)
    ax.grid(ls=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize=5.8, framealpha=0.92)

    ax = axes[2]
    H_uniform = np.log(30.0)
    mean_H = np.mean(entropy_arr)
    med_H = np.median(entropy_arr)
    ax.hist(entropy_arr, bins=25, color='#3B82F6', edgecolor='#1D4ED8', alpha=0.75, density=True)
    ax.axvline(x=H_uniform, color=C_RED, ls='--', lw=1.2, label=f"ln 30 = {H_uniform:.2f} nats")
    ax.axvline(x=mean_H, color=C_GREEN, ls='-', lw=1.2, label=f"Mean = {mean_H:.2f} nats")
    ax.axvline(x=med_H, color=C_PERS, ls=':', lw=1.2, label=f"Median = {med_H:.2f} nats")
    ax.set_xlabel("Shannon Entropy (nats)", fontsize=7.5)
    ax.set_ylabel("Probability Density", fontsize=7.5)
    ax.set_title("(c) Entropy vs. Capacity", loc='left', fontsize=7.9, fontweight='bold')
    ax.grid(ls=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize=5.8, framealpha=0.92)

    save_publication_figure(fig, "Figure_7_CrossModal_Attention")
    pd.DataFrame({
        "Lookback_Lag_Step": lags,
        "Lag_Label": [f"t-{30-i}d" for i in range(30)],
        "Mean_Attention_Weight": mean_profile,
        "Std_Attention_Weight": std_profile,
    }).to_csv(os.path.join(DATA_OUT_DIR, "Figure_7_attention_diagnostics_data.csv"), index=False)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 8: Observational Validation (FINAL_BENCHMARK_MASTER 5-seed NSE) &
#           Operational Robustness Stress Degradation (All 6 Scenarios Fixed!)
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figure_8():
    print("\n>>> Generating Figure 8: Authentic USGS Validation & Operational Robustness...")
    bm_df = pd.read_csv(os.path.join(RESULTS_DIR, "FINAL_BENCHMARK_MASTER.csv"), low_memory=False)
    df_obs = bm_df[bm_df["Dataset_Type"] == "Authentic_USGS_Observational"].copy()
    df_obs["Catchment_ID_str"] = df_obs["Catchment_ID"].astype(str).str.zfill(8)

    df_rob = pd.read_csv(os.path.join(RESULTS_DIR, "ROBUSTNESS_RESULTS.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(PLOS_FULL_W, 4.4), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.06, wspace=0.08)

    # Panel (a): Authentic USGS 5-seed mean NSE ± SD
    ax = axes[0]
    models_map = [
        ("Persistence", "00-A. Persistence (Lag-1)"),
        ("Ridge Reg.", "03. Ridge Regression (L2)"),
        ("Kratzert LSTM", "10. Kratzert-style Hydrological LSTM"),
        ("HydroRAG Blend", "11. Global HydroRAG (Full Pipeline)"),
    ]
    m_labels = [p[0] for p in models_map]

    def get_stats(station_id):
        sub = df_obs[df_obs["Catchment_ID_str"] == station_id]
        means, stds = [], []
        for _, m_name in models_map:
            vals = sub[sub["Model_Name"] == m_name]["NSE"].values
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        return means, stds

    m_gunn, s_gunn = get_stats("09114500")
    m_allg, s_allg = get_stats("03049500")

    x = np.arange(len(models_map))
    w = 0.36
    ax.bar(x - w/2, m_gunn, yerr=s_gunn, capsize=2.5, width=w,
           label="Gunnison R. (USGS 09114500)", color=C_BLUE, edgecolor='#333333', lw=0.6, alpha=0.88)
    ax.bar(x + w/2, m_allg, yerr=s_allg, capsize=2.5, width=w,
           label="Allegheny R. (USGS 03049500)", color=C_GREEN, edgecolor='#333333', lw=0.6, alpha=0.88)
    ax.set_ylabel("Nash–Sutcliffe Efficiency (NSE)", fontsize=7.5)
    ax.set_title("(a) Authentic USGS Streamflow (5-Seed NSE)", loc='left', fontsize=8.0, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, rotation=28, ha='right', fontsize=6.8)
    ax.set_ylim(0.75, 1.02)
    ax.grid(axis='y', ls=':', alpha=0.5)
    ax.legend(loc='lower right', fontsize=6.3, framealpha=0.92)

    # Panel (b): Exact scenario IDs from ROBUSTNESS_RESULTS.csv
    ax = axes[1]
    agg_rob = df_rob.groupby(["Scenario_ID", "Model"]).agg({"Delta_NSE_vs_Clean": "mean"}).reset_index()
    scenarios = [
        "SCEN_01_Clean_Baseline",
        "SCEN_02_Telemetry_Gap_3d",
        "SCEN_03_Telemetry_Gap_7d",
        "SCEN_04_NWP_Met_Dropout",
        "SCEN_05_Text_Advisory_Loss",
        "SCEN_06_Compound_Telemetry_Text",
    ]
    scen_labels = [
        "Clean",
        "3d Gap",
        "7d Gap",
        "NWP Drop",
        "Text Drop",
        "Compound",
    ]
    x_scen = np.arange(len(scenarios))
    rob_models = [
        ("Full HydroRAG Pipeline", "HydroRAG Full", C_BLUE, '-'),
        ("Numerical-Only Ensemble", "Numerical Ensemble", C_GREEN, '--'),
        ("Kratzert LSTM", "Kratzert LSTM", C_ROSE, '-.'),
        ("Ridge Regression", "Ridge Regression", C_RIDGE, ':'),
    ]
    for model_full, model_display, col, ls in rob_models:
        sub = agg_rob[agg_rob["Model"] == model_full].set_index("Scenario_ID").reindex(scenarios)
        ax.plot(x_scen, sub["Delta_NSE_vs_Clean"], marker='o', label=model_display,
                color=col, ls=ls, lw=1.25, markersize=4.2)

    ax.axhline(0, color='#333333', lw=0.75, ls='-')
    ax.set_ylabel("Skill Change: ΔNSE vs Clean Baseline", fontsize=7.5)
    ax.set_title("(b) Operational Stress Degradation Curves", loc='left', fontsize=8.0, fontweight='bold')
    ax.set_xticks(x_scen)
    ax.set_xticklabels(scen_labels, rotation=32, ha='right', fontsize=6.6)
    ax.set_ylim(-0.075, 0.008)
    ax.grid(ls=':', alpha=0.5)
    ax.legend(loc='lower left', fontsize=6.3, framealpha=0.92)

    save_publication_figure(fig, "Figure_8_Observational_and_Robustness")

    agg_rob.to_csv(os.path.join(DATA_OUT_DIR, "Figure_8_observational_and_robustness_data.csv"), index=False)


def main():
    print("=" * 80)
    print("HydroRAG Publication Figure Regeneration & 300-DPI TIFF Export")
    print(f"PNGs:  {FIG_OUT_DIR}")
    print(f"TIFFs: {TIFF_OUT_DIR}")
    print("=" * 80)
    generate_figure_1()
    generate_figure_2()
    generate_figure_3()
    generate_figure_4()
    generate_figure_5()
    generate_figure_6()
    generate_figure_7()
    generate_figure_8()
    print("\nALL 8 FIGURES GENERATED & EXPORTED TO 300 DPI TIFF!")


if __name__ == "__main__":
    main()
