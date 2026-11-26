#!/usr/bin/env python3
"""
HydroRAG Prompt 16 Figure Generator:
Generates:
1. figures/Figure_6_Extreme_Event_Hydrographs.png & .pdf
   - Multi-panel publication figure visualizing hydrograph regimes, discrete event peaks, timing lag, and POD/FAR/CSI detection skill.
2. figures/Figure_7_Robustness_Stress_Degradation.png & .pdf
   - Multi-panel publication figure visualizing robustness degradation curves across telemetry outages, NWP dropouts, and compound stress.
"""

import os
import sys

V9_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ['MPLCONFIGDIR'] = os.path.join(V9_DIR, 'scratch', 'mpl')
os.makedirs(os.path.join(V9_DIR, 'scratch', 'mpl'), exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
FIG_DIR = os.path.join(V9_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# Publication styling
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

def generate_figure_6():
    print("Generating Figure 6: Extreme Event Hydrographs and Detection...")
    
    npz_path = os.path.join(V9_DIR, 'results', 'extreme_event_predictions.npz')
    data = np.load(npz_path, allow_pickle=True)
    
    y_true = data['ohio_y_true']
    dates = data['ohio_dates']
    p_full = data['ohio_clean_Full HydroRAG Pipeline']
    p_ridge = data['ohio_clean_Ridge Regression']
    p_hgb = data['ohio_clean_HistGradientBoosting']
    p_et = data['ohio_clean_Extra Trees']
    p_pers = data['ohio_clean_Persistence']
    
    csv_path = os.path.join(V9_DIR, 'results', 'EXTREME_EVENT_RESULTS.csv')
    df_ext = pd.read_csv(csv_path)
    ohio_ext = df_ext[(df_ext['Catchment_ID'] == 'catchment_us_01_ohio') & (df_ext['Dataset_Type'] == 'International_Catchment')]
    
    y_85 = float(ohio_ext['Action_Threshold_y85'].iloc[0])
    y_95 = float(ohio_ext['Extreme_Threshold_y95'].iloc[0])
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    
    # Panel A: Hydrograph zoom on major flood event (samples 120 to 220)
    ax_a = axes[0, 0]
    idx_start, idx_end = 130, 210
    x_range = np.arange(idx_start, idx_end)
    
    ax_a.plot(x_range, y_true[idx_start:idx_end], 'k-', lw=2.2, label='Observed Stage (m)', zorder=5)
    ax_a.plot(x_range, p_full[idx_start:idx_end], color='#1f77b4', lw=1.6, ls='-', label='Full HydroRAG Blend', zorder=4)
    ax_a.plot(x_range, p_ridge[idx_start:idx_end], color='#2ca02c', lw=1.4, ls='--', label='Ridge Regression', zorder=3)
    ax_a.plot(x_range, p_et[idx_start:idx_end], color='#ff7f0e', lw=1.2, ls=':', label='Extra Trees', zorder=3)
    ax_a.plot(x_range, p_pers[idx_start:idx_end], color='#7f7f7f', lw=1.0, ls='-.', label='Persistence (Lag-1)', zorder=2)
    
    # Threshold lines and shading
    ax_a.axhline(y_85, color='#d62728', ls='--', lw=1.0, alpha=0.8, label=f'Action Stage $y_{{85}}$ ({y_85:.2f} m)')
    ax_a.axhline(y_95, color='#8c564b', ls=':', lw=1.2, alpha=0.9, label=f'Extreme Stage $y_{{95}}$ ({y_95:.2f} m)')
    ax_a.fill_between(x_range, y_85, np.maximum(y_85, y_true[idx_start:idx_end]), color='#d62728', alpha=0.12, label='Exceedance Zone')
    
    ax_a.set_title('(A) Event Hydrograph & Crest Alignment (Ohio River Benchmark)', fontsize=11, fontweight='bold', pad=8)
    ax_a.set_xlabel('Operational Test Lead Timestep (Days)', fontsize=10)
    ax_a.set_ylabel('Stage Level (m)', fontsize=10)
    ax_a.grid(True, linestyle=':', alpha=0.5)
    ax_a.legend(loc='upper right', fontsize=8, framealpha=0.9)
    
    # Panel B: Peak Magnitude Error and Timing Lag Across Models
    ax_b = axes[0, 1]
    overall_ohio = ohio_ext[ohio_ext['Regime'] == 'All Flow (Overall)'].sort_values('Model')
    models = overall_ohio['Model'].tolist()
    clean_labels = [m.replace(' Pipeline', '').replace(' Regression', '') for m in models]
    mag_errs = overall_ohio['Mean_Peak_Mag_Err_Pct'].tolist()
    timing_errs = overall_ohio['Mean_Peak_Timing_Err_Days'].tolist()
    
    x = np.arange(len(models))
    width = 0.35
    
    rects1 = ax_b.bar(x - width/2, mag_errs, width, label='Peak Magnitude Error (%)', color='#3b528b', alpha=0.85)
    ax_b_twin = ax_b.twinx()
    rects2 = ax_b_twin.bar(x + width/2, timing_errs, width, label='Peak Timing Error (Days)', color='#e377c2', alpha=0.85)
    
    ax_b.set_title('(B) Discrete Flood Event Peak Magnitude & Timing Errors', fontsize=11, fontweight='bold', pad=8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(clean_labels, rotation=35, ha='right', fontsize=9)
    ax_b.set_ylabel('Mean Peak Magnitude Error (%)', fontsize=10, color='#3b528b')
    ax_b_twin.set_ylabel('Mean Timing Lag (Days)', fontsize=10, color='#e377c2')
    ax_b.grid(True, linestyle=':', alpha=0.4)
    
    # Combined legend
    lines1, labels1 = ax_b.get_legend_handles_labels()
    lines2, labels2 = ax_b_twin.get_legend_handles_labels()
    ax_b.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=8, framealpha=0.9)
    
    # Panel C: Contingency Metrics (POD, FAR, CSI, F1)
    ax_c = axes[1, 0]
    pod_vals = overall_ohio['POD_y85'].tolist()
    far_vals = overall_ohio['FAR_y85'].tolist()
    csi_vals = overall_ohio['CSI_y85'].tolist()
    f1_vals = overall_ohio['F1_y85'].tolist()
    
    x_c = np.arange(len(models))
    w_c = 0.18
    ax_c.bar(x_c - 1.5*w_c, pod_vals, w_c, label='POD (Recall)', color='#2ca02c', alpha=0.85)
    ax_c.bar(x_c - 0.5*w_c, far_vals, w_c, label='FAR (False Alarm)', color='#d62728', alpha=0.85)
    ax_c.bar(x_c + 0.5*w_c, csi_vals, w_c, label='CSI (Threat Score)', color='#1f77b4', alpha=0.85)
    ax_c.bar(x_c + 1.5*w_c, f1_vals, w_c, label='F1 Score', color='#9467bd', alpha=0.85)
    
    ax_c.set_title('(C) Flood Event Detection Contingency Metrics ($y > y_{85}$)', fontsize=11, fontweight='bold', pad=8)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(clean_labels, rotation=35, ha='right', fontsize=9)
    ax_c.set_ylabel('Score / Probability', fontsize=10)
    ax_c.set_ylim([0.0, 1.1])
    ax_c.grid(True, linestyle=':', alpha=0.5)
    ax_c.legend(loc='lower left', fontsize=8, framealpha=0.9, ncol=2)
    
    # Panel D: Hydrograph Regime-Stratified NSE
    ax_d = axes[1, 1]
    regime_order = [
        "Normal Flow (y <= y_85)",
        "Rising Limb (y > y_75, dy > 0)",
        "Peak Crests (Local Max > y_85)",
        "Recession Limb (y > y_75, dy < 0)",
        "Extreme Flow (y > y_95)"
    ]
    regime_short = ["Normal Flow", "Rising Limb", "Peak Crests", "Recession", "Extreme Flow"]
    
    for m_idx, m_name in enumerate(["Full HydroRAG Pipeline", "Ridge Regression", "HistGradientBoosting", "Persistence"]):
        m_rows = ohio_ext[ohio_ext['Model'] == m_name]
        nse_vals = [m_rows[m_rows['Regime'] == r]['NSE'].values[0] if len(m_rows[m_rows['Regime'] == r]) > 0 else np.nan for r in regime_order]
        clean_name = m_name.replace(' Pipeline', '').replace(' Regression', '')
        ax_d.plot(regime_short, nse_vals, marker='o', lw=1.8, label=clean_name)
        
    ax_d.set_title('(D) Nash-Sutcliffe Efficiency by Hydrograph Flow Regime', fontsize=11, fontweight='bold', pad=8)
    ax_d.set_ylabel('NSE Efficiency', fontsize=10)
    ax_d.set_xlabel('Hydrograph Dynamic Regime', fontsize=10)
    ax_d.grid(True, linestyle=':', alpha=0.5)
    ax_d.axhline(0.0, color='gray', ls='--', lw=0.8)
    ax_d.legend(loc='lower left', fontsize=8, framealpha=0.9)
    
    plt.tight_layout()
    png_path = os.path.join(FIG_DIR, 'Figure_6_Extreme_Event_Hydrographs.png')
    pdf_path = os.path.join(FIG_DIR, 'Figure_6_Extreme_Event_Hydrographs.pdf')
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path, dpi=300)
    plt.close()
    print(f"Saved: {png_path} and {pdf_path}")


def generate_figure_7():
    print("Generating Figure 7: Robustness Stress Degradation Curves...")
    
    csv_path = os.path.join(V9_DIR, 'results', 'ROBUSTNESS_RESULTS.csv')
    df_rob = pd.read_csv(csv_path)
    
    # Mean across 5 catchments
    agg_rob = df_rob[df_rob['Dataset_Type'] == 'International_Catchment'].groupby(['Scenario_Name', 'Model'])[['NSE', 'RMSE', 'Peak_Err_Pct', 'F1_Score', 'Delta_NSE_vs_Clean']].mean().reset_index()
    
    scenarios = [
        "01. Clean Baseline",
        "02. 3-Day Telemetry Outage (LOCF)",
        "03. 7-Day Telemetry Outage (LOCF)",
        "04. NWP Meteorology Dropout",
        "05. Qualitative Advisory Loss (Z=0)",
        "06. Compound Outage (3d Telemetry + No Text)"
    ]
    scen_short = ["Clean Baseline", "3-Day Telemetry", "7-Day Telemetry", "NWP Dropout", "No Text (Z=0)", "Compound Outage"]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    
    models = ["Full HydroRAG Pipeline", "Ridge Regression", "HistGradientBoosting", "Extra Trees", "Kratzert LSTM", "Persistence"]
    model_labels = ["Full HydroRAG", "Ridge", "HGB", "Extra Trees", "LSTM", "Persistence"]
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#d62728', '#7f7f7f']
    
    # Panel A: Absolute NSE across Scenarios
    ax_a = axes[0, 0]
    for m_idx, m_name in enumerate(models):
        m_df = agg_rob[agg_rob['Model'] == m_name]
        nse_seq = [m_df[m_df['Scenario_Name'] == s]['NSE'].values[0] for s in scenarios]
        ax_a.plot(range(len(scen_short)), nse_seq, marker='s', lw=1.8, color=colors[m_idx], label=model_labels[m_idx])
        
    ax_a.set_title('(A) Hydrological Skill (NSE) across Telemetry & Weather Dropouts', fontsize=11, fontweight='bold', pad=8)
    ax_a.set_ylabel('Nash-Sutcliffe Efficiency (NSE)', fontsize=10)
    ax_a.set_xticks(range(len(scen_short)))
    ax_a.set_xticklabels(scen_short, rotation=30, ha='right', fontsize=9)
    ax_a.grid(True, linestyle=':', alpha=0.5)
    ax_a.legend(loc='lower left', fontsize=8, framealpha=0.9)
    
    # Panel B: Delta NSE Degradation vs Clean Baseline
    ax_b = axes[0, 1]
    for m_idx, m_name in enumerate(models):
        m_df = agg_rob[agg_rob['Model'] == m_name]
        delta_seq = [m_df[m_df['Scenario_Name'] == s]['Delta_NSE_vs_Clean'].values[0] for s in scenarios]
        ax_b.plot(range(len(scen_short)), delta_seq, marker='^', lw=1.8, color=colors[m_idx], label=model_labels[m_idx])
        
    ax_b.set_title(r'(B) Performance Degradation ($\Delta\mathrm{NSE}$) Relative to Clean Input', fontsize=11, fontweight='bold', pad=8)
    ax_b.set_ylabel(r'$\Delta\mathrm{NSE} = \mathrm{NSE}_{\mathrm{Stress}} - \mathrm{NSE}_{\mathrm{Clean}}$', fontsize=10)
    ax_b.set_xticks(range(len(scen_short)))
    ax_b.set_xticklabels(scen_short, rotation=30, ha='right', fontsize=9)
    ax_b.axhline(0.0, color='black', lw=0.8, ls='--')
    ax_b.grid(True, linestyle=':', alpha=0.5)
    ax_b.legend(loc='lower left', fontsize=8, framealpha=0.9)
    
    # Panel C: Peak Error % Sensitivity
    ax_c = axes[1, 0]
    for m_idx, m_name in enumerate(models):
        m_df = agg_rob[agg_rob['Model'] == m_name]
        peak_seq = [m_df[m_df['Scenario_Name'] == s]['Peak_Err_Pct'].values[0] for s in scenarios]
        ax_c.plot(range(len(scen_short)), peak_seq, marker='o', lw=1.8, color=colors[m_idx], label=model_labels[m_idx])
        
    ax_c.set_title('(C) Peak Flow Relative Error (%) Under Operational Stress', fontsize=11, fontweight='bold', pad=8)
    ax_c.set_ylabel('Mean Peak Error (%)', fontsize=10)
    ax_c.set_xticks(range(len(scen_short)))
    ax_c.set_xticklabels(scen_short, rotation=30, ha='right', fontsize=9)
    ax_c.grid(True, linestyle=':', alpha=0.5)
    ax_c.legend(loc='upper left', fontsize=8, framealpha=0.9)
    
    # Panel D: F1 Event Detection Robustness
    ax_d = axes[1, 1]
    for m_idx, m_name in enumerate(models):
        m_df = agg_rob[agg_rob['Model'] == m_name]
        f1_seq = [m_df[m_df['Scenario_Name'] == s]['F1_Score'].values[0] for s in scenarios]
        ax_d.plot(range(len(scen_short)), f1_seq, marker='d', lw=1.8, color=colors[m_idx], label=model_labels[m_idx])
        
    ax_d.set_title('(D) Flood Exceedance Event Detection (F1 Score) Resilience', fontsize=11, fontweight='bold', pad=8)
    ax_d.set_ylabel('F1 Classification Score', fontsize=10)
    ax_d.set_xticks(range(len(scen_short)))
    ax_d.set_xticklabels(scen_short, rotation=30, ha='right', fontsize=9)
    ax_d.grid(True, linestyle=':', alpha=0.5)
    ax_d.set_ylim([0.65, 1.02])
    ax_d.legend(loc='lower left', fontsize=8, framealpha=0.9)
    
    plt.tight_layout()
    png_path = os.path.join(FIG_DIR, 'Figure_7_Robustness_Stress_Degradation.png')
    pdf_path = os.path.join(FIG_DIR, 'Figure_7_Robustness_Stress_Degradation.pdf')
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path, dpi=300)
    plt.close()
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == '__main__':
    generate_figure_6()
    generate_figure_7()
