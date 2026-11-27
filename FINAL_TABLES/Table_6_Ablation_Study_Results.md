# Table 6: Comprehensive Ablation Study Results

| Ablated_Variant | Mean_Delta_NSE | Mean_Delta_RMSE_m | Wilcoxon_P_Value | Scientific_Interpretation |
| --- | --- | --- | --- | --- |
| 02. Numerical-Only Ensemble | -0.00011465224310602817 | -9.553357670507829e-05 | 0.4107651710510254 | Statistically Indistinguishable from Full Pipeline (p >= 0.05) |
| 03. Core Without Ensemble | 0.017519779776343045 | -0.03150072850144567 | 5.960464477539063e-08 | Essential Component: Statistically and Practically Significant Contribution |
| 04. No Text (Zero Fallback) | 0.01740227018067277 | -0.03151952404902225 | 5.960464477539063e-08 | Essential Component: Statistically and Practically Significant Contribution |
| 05. No Cross-Attention | 0.01864928622130145 | -0.03467656211564494 | 8.344650268554688e-07 | Essential Component: Statistically and Practically Significant Contribution |
| 06. Linear Concatenation | 0.025531104925105078 | -0.03654561615393349 | 5.960464477539063e-08 | Essential Component: Statistically and Practically Significant Contribution |
| 07. Self-Attention (w/o RAG) | 0.019186199274044663 | -0.03209285017976949 | 5.960464477539063e-08 | Essential Component: Statistically and Practically Significant Contribution |
| 08. Random Gaussian Text | 0.01741361763853761 | -0.031501612055944574 | 5.960464477539063e-08 | Essential Component: Statistically and Practically Significant Contribution |
| 09. Temporally Shuffled Text | 0.017520266594776127 | -0.03150211432643409 | 5.960464477539063e-08 | Essential Component: Statistically and Practically Significant Contribution |
| 10. No Precipitation Loss | 0.017466647079749115 | -0.03416673460719854 | 8.344650268554688e-07 | Essential Component: Statistically and Practically Significant Contribution |
| 11. No Peak Loss | 0.01993851532940557 | -0.03614367234125957 | 1.1324882507324219e-06 | Essential Component: Statistically and Practically Significant Contribution |
| 12. No Continuity Filter | 0.0031728277495623614 | -0.0042938465551294915 | 0.043114446783075355 | Statistically Detectable but Practically Negligible Contribution |
| 13. No Deterministic Discharge Predictors | 0.00010542970060314793 | -0.0008438435582802772 | 0.10731470584869385 | Statistically Indistinguishable from Full Pipeline (p >= 0.05) |
| 14. Pure LSTM Sequence Baseline | 0.017989945837754654 | -0.033680710112799196 | 4.172325134277344e-07 | Essential Component: Statistically and Practically Significant Contribution |
| 15. Ridge Regression Baseline | -0.010333875773938832 | 0.026162822723665748 | 0.0027848482131958008 | Detrimental Component: Ablated Variant Statistically Superior |