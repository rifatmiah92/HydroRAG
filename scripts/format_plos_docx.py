import docx
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import re

def format_document(input_path, output_path):
    doc = docx.Document(input_path)
    
    # 1. Update docDefaults in styles.xml
    doc_defaults = doc.styles.element.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}docDefaults')
    if doc_defaults is not None:
        rPrDefault = doc_defaults.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rPrDefault')
        if rPrDefault is not None:
            rPr = rPrDefault.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rPr')
            if rPr is not None:
                rFonts = rPr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rFonts')
                if rFonts is not None:
                    rFonts.set(qn('w:ascii'), 'Times New Roman')
                    rFonts.set(qn('w:hAnsi'), 'Times New Roman')
                    rFonts.set(qn('w:cs'), 'Times New Roman')
                    for attr in ['asciiTheme', 'hAnsiTheme', 'cstheme', 'eastAsiaTheme']:
                        full_attr = f'{{http://schemas.openxmlformats.org/wordprocessingml/2006/main}}{attr}'
                        if full_attr in rFonts.attrib:
                            del rFonts.attrib[full_attr]
                sz = rPr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}sz')
                if sz is not None:
                    sz.set(qn('w:val'), '20')
                szCs = rPr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}szCs')
                if szCs is not None:
                    szCs.set(qn('w:val'), '20')
    
    # 2. Update styles
    style_specs = {
        'Normal': (Pt(10), False, RGBColor(0, 0, 0)),
        'Heading 1': (Pt(13), True, RGBColor(0, 0, 0)),
        'Heading 2': (Pt(11), True, RGBColor(0, 0, 0)),
        'Heading 3': (Pt(10), True, RGBColor(0, 0, 0)),
    }
    for s_name, (sz, bold, col) in style_specs.items():
        if s_name in doc.styles:
            s = doc.styles[s_name]
            s.font.name = 'Times New Roman'
            s.font.size = sz
            s.font.bold = bold
            s.font.color.rgb = col
    
    # 3. Insert missing 2.3 Heading if not present
    has_2_3 = any('2.3.' in p.text for p in doc.paragraphs)
    if not has_2_3:
        for p in doc.paragraphs:
            if p.text.strip().startswith('Retrieval-Augmented Generation (RAG) combines'):
                h23 = doc.add_paragraph('2.3. Retrieval-Augmented Multimodal Situational Intelligence')
                h23.style = 'Heading 3'
                h23.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p._element.addprevious(h23._element)
                print("Inserted Heading 3: '2.3. Retrieval-Augmented Multimodal Situational Intelligence'")
                break
                
    # 4. Standardize heading titles according to PLOS ONE (Sentence Case)
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt == 'Materials and Methods':
            p.text = 'Materials and methods'
            p.style = 'Heading 1'
            print("Renamed 'Materials and Methods' -> 'Materials and methods'")
        elif txt == 'Conclusions':
            p.text = 'Conclusion'
            p.style = 'Heading 1'
            print("Renamed 'Conclusions' -> 'Conclusion'")
            
    # 5. Process all paragraphs: font, alignment, spacing, no line-break bugs
    for idx, p in enumerate(doc.paragraphs):
        p_text = p.text.strip()
        
        # Check if heading
        is_heading1 = (p.style.name == 'Heading 1')
        is_heading2 = (p.style.name == 'Heading 2')
        is_heading3 = (p.style.name == 'Heading 3') or (p_text.startswith(('2.1.', '2.2.', '2.3.', '2.4.')) and len(p_text) < 100)
        
        if is_heading1 or is_heading2 or is_heading3:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            # Remove any internal newline or tabs
            clean_t = re.sub(r'[\r\n\t]+', ' ', p.text).strip()
            clean_t = re.sub(r'\s{2,}', ' ', clean_t)
            p.text = clean_t
            
            if is_heading1:
                p.style = 'Heading 1'
                font_sz = Pt(13)
            elif is_heading2:
                p.style = 'Heading 2'
                font_sz = Pt(11)
            else:
                p.style = 'Heading 3'
                font_sz = Pt(10)
                
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = font_sz
                r.font.bold = True
                r.font.color.rgb = RGBColor(0, 0, 0)
            continue
            
        # Title and Front matter paragraphs (indices 0 to 6)
        if idx == 0: # Title
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(16)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0, 0, 0)
            continue
        elif idx == 1: # Authors
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0, 0, 0)
            continue
        elif idx in [2, 3]: # Affiliations / Corresp
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(9)
                r.font.color.rgb = RGBColor(0, 0, 0)
            continue
        elif idx == 4: # Short title
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0, 0, 0)
            continue
        elif idx == 5: # Abstract heading
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(12)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0, 0, 0)
            continue
            
        # Captions (Fig / Table)
        if p_text.startswith(('Fig ', 'Table ')):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0, 0, 0)
            continue
            
        # Empty paragraphs (spacing)
        if not p_text:
            continue
            
        # Regular Body Paragraphs
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        
        # Check if runs have newlines that break justification
        has_break = any(('\n' in r.text or '\r' in r.text) for r in p.runs)
        if has_break:
            # Clean runs so newlines do not cause Word justification stretching
            for r in p.runs:
                if '\n' in r.text or '\r' in r.text:
                    r.text = r.text.replace('\r', ' ').replace('\n', ' ')
                    
        for r in p.runs:
            r.font.name = 'Times New Roman'
            r.font.size = Pt(10.0)
            r.font.color.rgb = RGBColor(0, 0, 0)
            
    # 6. Process all Tables
    print(f"Formatting {len(doc.tables)} tables to 9pt Times New Roman...")
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    for cr in cp.runs:
                        cr.font.name = 'Times New Roman'
                        # if font size was 1pt (the tiny spacer table separator), keep 1pt
                        if cr.font.size and cr.font.size.pt <= 2.0:
                            continue
                        cr.font.size = Pt(9.0)
                        cr.font.color.rgb = RGBColor(0, 0, 0)
                        
    # 7. Ensure Continuous Line Numbering in all sections
    for section in doc.sections:
        sectPr = section._sectPr
        lnNumType = sectPr.find(qn('w:lnNumType'))
        if lnNumType is None:
            lnNumType = OxmlElement('w:lnNumType')
            sectPr.append(lnNumType)
        lnNumType.set(qn('w:countBy'), '1')
        lnNumType.set(qn('w:restart'), 'continuous')
        lnNumType.set(qn('w:distance'), '360')
        
    doc.save(output_path)
    print(f"Successfully formatted and saved: {output_path}")

if __name__ == '__main__':
    format_document('HydroRAG_Manuscript_PLOS_ONE_v7_clean.docx', 'HydroRAG_Manuscript_PLOS_ONE_v7_clean.docx')
