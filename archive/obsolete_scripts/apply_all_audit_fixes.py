"""
Apply all remaining audit fixes to HydroRAG_Manuscript_PLOS_ONE_v7_clean.docx:
1. Fig 3 caption & in-text callout
2. Fig 4 caption & text additions (Ohio F1=54.2%, Parana persistence)
3. Fig 6 caption (per-basin empirical coverage & interval widths)
4. Update Fig 2 embedded image to clean version without colorbars + add Fig 2 & Table 5 callouts
5. Separate Headings 2.1, 2.2, 2.4 into proper Heading 3 style
6. Add footer page numbering
7. Correct References 48 and 37 in the text bibliography and references.bib
"""
import io
import re
from pathlib import Path
from PIL import Image
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = Path(r"c:\Users\Rifat\OneDrive\Documents\Research Paper data and file\HydraRAG")
DOCX_PATH = BASE / "HydroRAG_Manuscript_PLOS_ONE_v7_clean.docx"
BIB_PATH  = BASE / "references.bib"
FIG0_PNG  = BASE / "figures" / "Figure_0_Study_Area_Map.png"

doc = Document(DOCX_PATH)

# ==============================================================================
# 1. Update Fig 2 Embedded Image (Replace image2.png with clean colorbar-free map)
# ==============================================================================
if FIG0_PNG.exists():
    with open(FIG0_PNG, 'rb') as f:
        clean_img_bytes = f.read()
    for rel_part in doc.part.related_parts.values():
        if rel_part.partname == '/word/media/image2.png':
            rel_part._blob = clean_img_bytes
            print("Successfully replaced /word/media/image2.png with clean Figure_0_Study_Area_Map.png")

# ==============================================================================
# 2. Fix Captions and Text Callouts
# ==============================================================================
for i, p in enumerate(doc.paragraphs):
    text = p.text.strip()

    # --- Fig 2 & Table 5 Callouts in Methods ---
    if text.startswith("To evaluate the proposed multimodal retrieval-augmented forecasting architecture under standardized"):
        callout_text = (
            " Fig 2 illustrates the geographic locations, river hydrography, and national reference "
            "hydrometric gauging stations across all five analogue river basins. Catchment metadata, "
            "physiographic regimes, and benchmark parameters are summarized in Table 5."
        )
        if "Fig 2" not in p.text:
            p.text = p.text.strip() + callout_text
            print(f"Added Fig 2 and Table 5 callout at P{i}")

    # --- Fig 3 Callout & Table 6 Callout ---
    elif text.startswith("Table 6 details multi-model benchmark results across all five catchments averaged across five independent random seeds"):
        if "Fig 3" not in p.text:
            p.text = p.text.replace(
                "Table 6 details multi-model benchmark results",
                "Table 6 and Fig 3 detail multi-model benchmark results"
            )
            print(f"Added Fig 3 callout at P{i}")

    # --- Fig 3 Caption Fix ---
    elif text.startswith("Fig 3. Cross-model benchmark comparison"):
        new_fig3_caption = (
            "Fig 3. Cross-model benchmark comparison — NSE, RMSE, and Flood F1 across all 13 models. "
            "Mean \u00b1 SD across 5 international basins \u00d7 5 independent random seeds (seeds averaged within each basin "
            "prior to cross-basin aggregation; N = 25 evaluations). Blue horizontal bar = HydroRAG (this study); "
            "grey bars = baseline models. HydroRAG achieves cross-basin mean NSE = 0.943 \u00b1 0.039, competitive "
            "Flood F1 = 87.22 \u00b1 18.72%, and RMSE = 0.096 \u00b1 0.073 m. Autoregressive Ridge Regression and Linear "
            "Regression achieve marginally higher point NSE (0.959 \u00b1 0.040, RMSE = 0.067 \u00b1 0.024 m) during "
            "stationary baseflow due to dominant lag-1 stage persistence."
        )
        p.text = new_fig3_caption
        print(f"Updated Fig 3 caption at P{i}")

    # --- Fig 4 Caption & Scientific Context ---
    elif text.startswith("Fig 4. Out-of-sample observed river stage and persistence baseline"):
        new_fig4_caption = (
            "Fig 4. Out-of-sample observed river stage, moving average, and lag-1 persistence baseline across the 327-day "
            "test period (five catchments). Each panel shows the continuous observed stage hydrograph (black line), "
            "7-day moving average (blue), and lag-1 persistence baseline (vermilion dashed) with \u00b1RMSE uncertainty band. "
            "Red dotted horizontal line denotes the empirical 85th-percentile flood warning threshold per basin. "
            "Inset metric boxes report HydroRAG out-of-sample benchmark evaluation metrics over the full 327-day test "
            "partition (5 seeds). (a) Ohio, (b) Colorado, (c) Upper Rhine, (d) Brahmaputra, (e) Paran\u00e1. "
            "Benchmark stage series are semi-synthetic."
        )
        p.text = new_fig4_caption
        print(f"Updated Fig 4 caption at P{i}")

    # --- Fig 4 In-Text Discussion Additions (Ohio F1 = 54.2%, Parana persistence) ---
    elif text.startswith("A prominent empirical finding across all five catchments is the high point predictive skill"):
        discussion_addition = (
            " Basin-specific disaggregation reveals important operational nuances. In the Ohio Catchment, flood event "
            "classification yields F1 = 54.2% due to relatively few threshold-exceedance peak days and sharp hydrograph recessions "
            "where minor timing misalignments heavily penalize binary classification contingency metrics. Conversely, in the "
            "Upper Paran\u00e1 River Basin, the lag-1 persistence baseline achieves an exceptional point NSE of 0.980 compared to "
            "HydroRAG's 0.909; in low-gradient, heavily regulated subtropical wetland basins where daily stage changes are highly "
            "autocorrelated during continuous baseflow, autoregressive persistence provides a formidable point baseline, although "
            "it inherently fails to anticipate sudden non-stationary flood waves."
        )
        p.text = p.text.strip() + discussion_addition
        print(f"Added Ohio F1 and Parana persistence discussion at P{i}")

    # --- Fig 6 Caption Fix ---
    elif text.startswith("Fig 6. Split conformal prediction uncertainty calibration"):
        new_fig6_caption = (
            "Fig 6. Split conformal prediction uncertainty calibration across the five catchments. "
            "(a) Empirical out-of-sample coverage bars at nominal 90% and 95% confidence levels comparing Fixed Split Conformal "
            "against Adaptive Conformal Inference (ACI); (b) mean conformal prediction interval width (m) across all five catchments. "
            "ACI dynamically modulates nonconformity quantiles to track non-stationary hydrological regimes, delivering empirical "
            "coverage matching target nominal levels while maintaining constrained interval widths."
        )
        p.text = new_fig6_caption
        print(f"Updated Fig 6 caption at P{i}")

    # --- Reference 48 Fix in Bibliography ---
    elif text.startswith("48. Kling H, Fuchs M, Paulin M."):
        new_ref48 = (
            "48. Kling H, Fuchs M, Paulin M. Runoff conditions in the upper Danube basin under an ensemble of climate change "
            "scenarios. Journal of Hydrology. 2012;424-425:264-277. doi:10.1016/j.jhydrol.2012.01.011"
        )
        p.text = new_ref48
        print(f"Corrected Ref 48 at P{i}")

    # --- Reference 37 Fix in Bibliography ---
    elif text.startswith("37. ") and "M3Time" in text:
        new_ref37 = (
            "37. Jia S, Song B, Ye C, Yuan C. M3Time: LLM-Enhanced Multi-Modal, Multi-Scale, and Multi-Frequency Multivariate "
            "Time Series Forecasting. Proceedings of the AAAI Conference on Artificial Intelligence. 2026;40(27):22265-22273. "
            "doi:10.1609/aaai.v40i27.39383"
        )
        p.text = new_ref37
        print(f"Corrected Ref 37 at P{i}")

# ==============================================================================
# 3. Separate Merged Headings 2.1, 2.2, 2.4 into Standalone Heading 3
# ==============================================================================
# We search for paragraphs starting with 2.1., 2.2., 2.4. and split them
heading_patterns = [
    ("2.1. Sequence Modeling and Machine Learning in Hydrology", "2.1. Sequence Modeling and Machine Learning in Hydrology"),
    ("2.2. Physics-Informed Machine Learning in Water Resources", "2.2. Physics-Informed Machine Learning in Water Resources"),
    ("2.4. Distribution-Free Conformal Prediction", "2.4. Distribution-Free Conformal Prediction"),
]

for title_prefix, exact_title in heading_patterns:
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip().startswith(title_prefix) and len(p.text.strip()) > len(title_prefix) + 20:
            full_text = p.text.strip()
            # Split off the heading title
            body_text = full_text[len(title_prefix):].lstrip()
            # Turn current paragraph into Heading 3
            p.text = exact_title
            p.style = 'Heading 3'
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            
            # Insert new paragraph right after it for the body text
            new_p = doc.add_paragraph(body_text)
            new_p.style = 'Normal'
            new_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            # Move new_p element immediately after p element
            p._element.addnext(new_p._element)
            print(f"Split and styled Heading 3: '{exact_title}'")
            break

# ==============================================================================
# 4. Add Page Numbering to Footer
# ==============================================================================
def add_footer_page_number(run):
    fldSimple = OxmlElement('w:fldSimple')
    fldSimple.set(qn('w:instr'), 'PAGE')
    run._r.append(fldSimple)

for section in doc.sections:
    footer = section.footer
    footer_p = footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer_p.text = "Page "
    run_pg = footer_p.add_run()
    add_footer_page_number(run_pg)
    footer_p.add_run(" of ")
    run_num = footer_p.add_run()
    fldNum = OxmlElement('w:fldSimple')
    fldNum.set(qn('w:instr'), 'NUMPAGES')
    run_num._r.append(fldNum)

print("Added automatic footer page numbering ('Page X of Y').")

doc.save(DOCX_PATH)
print(f"[SUCCESS] All fixes successfully applied and saved to: {DOCX_PATH.name}")

# ==============================================================================
# 5. Also Update references.bib
# ==============================================================================
if BIB_PATH.exists():
    with open(BIB_PATH, 'r', encoding='utf-8') as f:
        bib_txt = f.read()

    # Update kling2012runoff
    new_kling_bib = (
        "@article{kling2012runoff,\n"
        "  title={Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios},\n"
        "  author={Kling, Harald and Fuchs, Maria and Paulin, Michael},\n"
        "  journal={Journal of Hydrology},\n"
        "  volume={424--425},\n"
        "  pages={264--277},\n"
        "  year={2012},\n"
        "  publisher={Elsevier},\n"
        "  doi={10.1016/j.jhydrol.2012.01.011}\n"
        "}"
    )
    bib_txt = re.sub(r'@article\{kling2012runoff,.*?\n\}', new_kling_bib, bib_txt, flags=re.DOTALL)

    # Update lin2024m3time
    new_m3_bib = (
        "@inproceedings{lin2024m3time,\n"
        "  title={M3Time: LLM-Enhanced Multi-Modal, Multi-Scale, and Multi-Frequency Multivariate Time Series Forecasting},\n"
        "  author={Jia, Shuning and Song, Baijun and Ye, Canming and Yuan, Chun},\n"
        "  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},\n"
        "  volume={40},\n"
        "  number={27},\n"
        "  pages={22265--22273},\n"
        "  year={2026},\n"
        "  doi={10.1609/aaai.v40i27.39383},\n"
        "  url={https://doi.org/10.1609/aaai.v40i27.39383}\n"
        "}"
    )
    bib_txt = re.sub(r'@inproceedings\{lin2024m3time,.*?\n\}', new_m3_bib, bib_txt, flags=re.DOTALL)

    with open(BIB_PATH, 'w', encoding='utf-8') as f:
        f.write(bib_txt)
    print("Successfully updated references.bib for Ref 48 and Ref 37.")
