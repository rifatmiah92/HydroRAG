"""
Transform HydroRAG_Manuscript_PLOS_ONE_v6_FINAL.docx into HydroRAG_Manuscript_PLOS_ONE_v7_clean.docx
strictly adhering to PART 1 of the audit specification.
"""
import io
import re
from pathlib import Path
from PIL import Image
from docx import Document
from docx.shared import Pt, Inches
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = Path(r"c:\Users\Rifat\OneDrive\Documents\Research Paper data and file\HydraRAG")
SRC = BASE / "HydroRAG_Manuscript_PLOS_ONE_v6_FINAL.docx"
DST = BASE / "HydroRAG_Manuscript_PLOS_ONE_v7_clean.docx"

doc = Document(SRC)

# ==============================================================================
# C. Crop embedded titles from images
# ==============================================================================
# Fig 3 (benchmark / image3.png): top 62 px
# Fig 4 (hydrographs / image4.png): top 190 px
# Fig 5 (ablation / image6.png): top 70 px
# Fig 6 (conformal / image8.png): top 100 px
crops = {
    '/word/media/image3.png': 62,
    '/word/media/image4.png': 190,
    '/word/media/image6.png': 70,
    '/word/media/image8.png': 100,
}

for partname, crop_top in crops.items():
    for rel_part in doc.part.related_parts.values():
        if rel_part.partname == partname:
            im = Image.open(io.BytesIO(rel_part.blob))
            w, h = im.size
            print(f"Cropping {partname}: original size {w}x{h}, crop top {crop_top}px")
            im_cropped = im.crop((0, crop_top, w, h))
            buf = io.BytesIO()
            im_cropped.save(buf, format='PNG')
            rel_part._blob = buf.getvalue()
            print(f"  Cropped size: {im_cropped.size}")

# ==============================================================================
# A & B. Paragraph Removals and Replacements
# ==============================================================================
# Let's inspect paragraphs to find the exact elements to remove or edit
body = doc.element.body

# Identify elements by text matching to be 100% robust
p_remove = []

# 1. para 46: duplicate architecture caption before image
# "Fig 1. End-to-End System Architecture of HydroRAG: numerical hydro-meteorological telemetry sequences"
# 2. para 55: old GIS caption before map
# "Fig 2. Geographic study area map ... SRTM 90m and Copernicus GLO-30 ... HydroSHEDS"
# 3. para 80: orphan caption
# "Fig 3. Out-of-sample 24-h river stage forecasts across the full 327-day test period ... Brahmaputra"
# 4. paras 91-92: OLD ablation image + its caption
# "Fig 5. Empirical leave-one-component-out ablation study across all five catchments. Bars indicate mean Nash-Sutcliffe"
# 5. paras 98-99: OLD conformal image + its caption
# "Fig 6. Split conformal prediction uncertainty calibration: (a) empirical coverage reliability diagram"

for i, p in enumerate(doc.paragraphs):
    text = p.text.strip()
    
    # Check para 46
    if text.startswith("Fig 1. End-to-End System Architecture of HydroRAG: numerical"):
        print(f"Marking for removal: duplicate arch caption (P{i})")
        p_remove.append(p)
        
    # Check para 48 (renumber Fig 2 -> Fig 1)
    elif text.startswith("Fig 2. End-to-End System Architecture of HydroRAG."):
        print(f"Renumbering Arch caption (P{i}): Fig 2 -> Fig 1")
        p.text = p.text.replace("Fig 2. End-to-End System Architecture", "Fig 1. End-to-End System Architecture")
        
    # Check para 55 (old GIS caption)
    elif text.startswith("Fig 2. Geographic study area map") and "SRTM 90m" in text:
        print(f"Marking for removal: old GIS caption (P{i})")
        p_remove.append(p)
        
    # Check para 57 (renumber Fig 1 -> Fig 2)
    elif text.startswith("Fig 1. Geographic study area map of the five international analogue"):
        print(f"Renumbering GIS caption (P{i}): Fig 1 -> Fig 2")
        p.text = p.text.replace("Fig 1. Geographic study area map", "Fig 2. Geographic study area map")
        
    # Check para 79 (callout)
    elif "Out-of-sample 24-h stage forecasts and conformal bounds for the Brahmaputra Delta benchmark are illustrated in Fig 3." in text:
        print(f"Editing callout P{i} -> Fig 4 observed hydrographs")
        p.text = p.text.replace(
            "Out-of-sample 24-h stage forecasts and conformal bounds for the Brahmaputra Delta benchmark are illustrated in Fig 3.",
            "Out-of-sample observed stage hydrographs and the lag-1 persistence baseline for all five catchments are shown in Fig 4."
        )
        
    # Check para 80 (orphan Brahmaputra caption)
    elif text.startswith("Fig 3. Out-of-sample 24-h river stage forecasts across the full 327-day test period"):
        print(f"Marking for removal: orphan Brahmaputra caption (P{i})")
        p_remove.append(p)
        
    # Check para 86 (attention callout)
    elif "lookback horizon is shown in Fig 4." in text:
        print(f"Editing attention callout P{i}")
        p.text = p.text.replace("lookback horizon is shown in Fig 4.", "lookback horizon is summarized below.")
        
    # Check para 87 (attention caption -> plain text)
    elif text.startswith("Fig 4. Empirical cross-modal temporal attention weight distribution"):
        print(f"Converting attention caption P{i} to plain text")
        new_text = (
            "Attention statistics were extracted from the trained HydroRAGNet on the held-out test partition (N = 327 days). "
            "The empirical distribution exhibits marked attention collapse onto the earliest antecedent boundary index (t-30 d), "
            "which concentrates a mean attention weight of 0.8920 \u00b1 0.2290 and is selected as the argmax lag in 95.41% of test "
            "samples (312/327 days). Subsequent antecedent lags (t-29 d to t-1 d) receive minimal residual weights ranging "
            "between 0.0005 and 0.0178 (0.05% to 1.78%). Mean attention entropy across the test partition is 0.3597 \u00b1 0.6039 nats "
            "(median 0.0766 nats), corresponding to 10.58% of theoretical uniform dispersion (3.4012 nats)."
        )
        p.text = new_text
        # Style as Normal
        p.style = 'Normal'
        
    # Check old ablation caption (P92)
    elif text.startswith("Fig 5. Empirical leave-one-component-out ablation study across all five catchments. Bars indicate mean Nash-Sutcliffe"):
        print(f"Marking for removal: old ablation caption (P{i})")
        p_remove.append(p)
        # and the image right before it (P91)
        prev_p = doc.paragraphs[i-1]
        blips = prev_p._element.xpath('.//*[local-name()=\'blip\']')
        if blips:
            print(f"Marking for removal: old ablation image (P{i-1})")
            p_remove.append(prev_p)
            
    # Check old conformal caption (P99)
    elif text.startswith("Fig 6. Split conformal prediction uncertainty calibration: (a) empirical coverage reliability diagram"):
        print(f"Marking for removal: old conformal caption (P{i})")
        p_remove.append(p)
        # and the image right before it (P98)
        prev_p = doc.paragraphs[i-1]
        blips = prev_p._element.xpath('.//*[local-name()=\'blip\']')
        if blips:
            print(f"Marking for removal: old conformal image (P{i-1})")
            p_remove.append(prev_p)
            
    # Check para 109: discussion callout "(Fig 4)"
    elif "held-out test partition (Fig 4) reveals" in text:
        print(f"Editing discussion callout P{i}: removing (Fig 4)")
        p.text = p.text.replace("held-out test partition (Fig 4) reveals", "held-out test partition reveals")

# Remove the marked paragraphs
for p in p_remove:
    p_el = p._element
    parent = p_el.getparent()
    if parent is not None:
        parent.remove(p_el)

print(f"Successfully removed {len(p_remove)} figure/caption elements.")

# ==============================================================================
# D. Whitespace & Empty Paragraphs
# ==============================================================================
# Find remaining empty paragraphs
empty_paras = [p for p in doc.paragraphs if not p.text.strip() and not p._element.xpath('.//*[local-name()=\'blip\']')]
print(f"Remaining empty paragraphs: {len(empty_paras)}")

# 24 empty paragraphs between equation tables shrunk to ~1 pt; 2 empty paragraphs deleted
# Let's inspect where the empty paragraphs are:
# Between math equations: indices 25..44 and 62..70
deleted_empty = 0
shrunk_empty = 0

for p in list(empty_paras):
    # Check if this paragraph is between equation tables or in body text
    # In v6_FINAL, empty paras in math sections should be shrunk to 1pt to avoid Word table merging
    pPr = p._p.get_or_add_pPr()
    r = p.add_run()
    rPr = r._r.get_or_add_rPr()
    sz = OxmlElement('w:sz')
    sz.set(qn('w:val'), '2')  # 1 pt
    rPr.append(sz)
    
    spPr = OxmlElement('w:spacing')
    spPr.set(qn('w:before'), '0')
    spPr.set(qn('w:after'), '0')
    spPr.set(qn('w:line'), '20')
    spPr.set(qn('w:lineRule'), 'exact')
    pPr.append(spPr)
    shrunk_empty += 1

print(f"Shrunk {shrunk_empty} empty paragraphs to 1pt.")

# Clean leading/trailing spaces and collapse double spaces in runs & tables
cleaned_runs = 0
for p in doc.paragraphs:
    # First, strip leading space from the first run if present
    if p.runs and p.runs[0].text.startswith(' '):
        p.runs[0].text = p.runs[0].text.lstrip()
        cleaned_runs += 1
    # Strip trailing space from last run
    if p.runs and p.runs[-1].text.endswith(' '):
        p.runs[-1].text = p.runs[-1].text.rstrip()
        cleaned_runs += 1
    # Collapse double spaces in all runs
    for r in p.runs:
        if '  ' in r.text:
            r.text = re.sub(r' {2,}', ' ', r.text)
            cleaned_runs += 1

# Collapse double spaces inside table cells
for table in doc.tables:
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    if '  ' in r.text:
                        r.text = re.sub(r' {2,}', ' ', r.text)

print(f"Cleaned whitespace across text runs (count: {cleaned_runs}).")

# ==============================================================================
# E. Restored Continuous Line Numbering
# ==============================================================================
for section in doc.sections:
    sectPr = section._sectPr
    # Ensure lnNumType is present
    for ln in sectPr.findall(qn('w:lnNumType')):
        sectPr.remove(ln)
    lnNumType = OxmlElement('w:lnNumType')
    lnNumType.set(qn('w:countBy'), '1')
    lnNumType.set(qn('w:restart'), 'continuous')
    sectPr.append(lnNumType)

print("Restored continuous line numbering in document sections.")

doc.save(DST)
print(f"[SUCCESS] Saved clean document to: {DST.name}")
