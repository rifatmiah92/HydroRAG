# Obsolete & Deprecated Scripts Archive

**Archive Date:** November 27, 2026  
**HydroRAG Research Paper Revision Protocol — Prompt 26**

This directory archives legacy, exploratory, and one-off diagnostic scripts from earlier development iterations (v7/v8) to maintain a clean, maintainable, and production-grade codebase. None of these scripts are required for reproducing the v9 manuscript, benchmark tables, or publication figures.

## Deprecated Scripts Inventory

| Script Filename | Original Purpose | Deprecation / Obsolescence Rationale |
|:---|:---|:---|
| pply_all_audit_fixes.py | Legacy v7 batch patcher | Deprecated; superseded by modular prompt-driven scripts and verified source modules in src/. |
| make_v7_clean.py | Legacy v7 manuscript cleanup | Deprecated; superseded by uild_manuscript_v9_docx_and_pdf.py for v9 delivery. |
| 
eorganize_main_tex.py | Legacy v7 LaTeX restructuring | Deprecated; superseded by verified HydroRAG_PLOS_ONE_manuscript_v9.tex. |
| ormat_plos_docx.py | Legacy v7 Word document formatter | Deprecated; superseded by uild_manuscript_v9_docx_and_pdf.py. |
| locate_stage_generator.py | Early diagnostic search probe | One-off exploratory probe to locate legacy stage generator code. |
| 
everse_engineer_stage.py | Early reverse engineering probe | One-off diagnostic script used in Prompt 07 to discover the linear rating proxy  = 125 y - 250$. |
| udit_references.py | Preliminary reference check probe | One-off exploratory probe; superseded by generate_reference_verification_artifacts.py. |
| udit_tex_cites.py | Preliminary citation check probe | One-off exploratory probe; superseded by generate_reference_verification_artifacts.py. |
| clean_double_dots.py | One-off typographic cleanup probe | Temporary text cleanup script for bibliography periods. |
