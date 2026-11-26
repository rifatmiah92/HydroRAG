import docx
import re
import sys
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn

target_file = sys.argv[1] if len(sys.argv) > 1 else 'HydroRAG_Manuscript_PLOS_ONE_v6.docx'
doc = docx.Document(target_file)

# 1. Reading order extraction (paragraphs and tables in document body order)
body_elements = []
ref_heading_idx = -1
for i, p in enumerate(doc.paragraphs):
    if re.match(r'^(References|REFERENCES)\b', p.text.strip()):
        ref_heading_idx = i
        break

body_paras = doc.paragraphs[:ref_heading_idx]
ref_paras = doc.paragraphs[ref_heading_idx+1:]

# Extract XML body children to maintain exact reading order
elements = []
for child in doc.element.body:
    tag = child.tag.split('}')[-1]
    if tag == 'p':
        for idx, p in enumerate(body_paras):
            if p._element == child:
                if p.text.strip():
                    elements.append({
                        "type": "paragraph",
                        "idx": idx,
                        "text": p.text.strip(),
                        "element": p
                    })
                break
    elif tag == 'tbl':
        for t_idx, tbl in enumerate(doc.tables):
            if tbl._element == child:
                rows_text = []
                for r_idx, row in enumerate(tbl.rows):
                    for c_idx, cell in enumerate(row.cells):
                        if cell.text.strip():
                            rows_text.append({
                                "cell": f"R{r_idx}C{c_idx}",
                                "text": cell.text.strip()
                            })
                elements.append({
                    "type": "table",
                    "t_idx": t_idx + 1,
                    "rows": rows_text,
                    "element": tbl
                })
                break

print(f"Total body elements in reading order: {len(elements)}")
print(f"Total references in bibliography: {len(ref_paras)}")

# Helper to extract citations
def parse_brackets(text):
    cites = []
    matches = list(re.finditer(r'\[([\d\s,\–\-]+)\]', text))
    for m in matches:
        inner = m.group(1).strip()
        if re.search(r'\b0\b', inner): # Skip intervals like [0, 6]
            continue
        parts = re.split(r'[,;]', inner)
        for part in parts:
            part = part.strip()
            if not part: continue
            if '-' in part or '–' in part:
                rng = re.split(r'[-–]', part)
                try:
                    s, e = int(rng[0]), int(rng[1])
                    for n in range(s, e+1):
                        cites.append(n)
                except:
                    pass
            else:
                try:
                    cites.append(int(part))
                except:
                    pass
    return cites

# 2. Extract citations in reading order
first_appearance_order = []
seen_cites = set()
cite_locations = {} # cite_num -> list of locations
seen_in_body_text = set()

table_citations_not_in_text_prior = []

for el in elements:
    if el["type"] == "paragraph":
        c_list = parse_brackets(el["text"])
        for c in c_list:
            if c not in seen_cites:
                seen_cites.add(c)
                first_appearance_order.append(c)
            seen_in_body_text.add(c)
            if c not in cite_locations:
                cite_locations[c] = []
            cite_locations[c].append(f"Paragraph {el['idx']}")
    elif el["type"] == "table":
        for r in el["rows"]:
            c_list = parse_brackets(r["text"])
            for c in c_list:
                if c not in seen_cites:
                    seen_cites.add(c)
                    first_appearance_order.append(c)
                if c not in cite_locations:
                    cite_locations[c] = []
                cite_locations[c].append(f"Table {el['t_idx']} ({r['cell']})")
                
                # Check condition 4: introduced in body text before the table?
                if c not in seen_in_body_text:
                    table_citations_not_in_text_prior.append({
                        "cite": c,
                        "table": el["t_idx"],
                        "cell": r["cell"],
                        "text": r["text"]
                    })

print("\n--- FIRST APPEARANCE SEQUENCE ---")
print(first_appearance_order)

# 3. Check strictly increasing Vancouver order
vancouver_mismatches = []
expected = 1
for idx, c in enumerate(first_appearance_order):
    if c != idx + 1:
        vancouver_mismatches.append((idx + 1, c))

print(f"\nVancouver strict order check: {'PASSED' if not vancouver_mismatches else 'FAILED'}")
if vancouver_mismatches:
    for exp, got in vancouver_mismatches[:10]:
        print(f"  At position {exp}: expected [{exp}], but got [{got}]")

# 4. Check bibliography match
total_refs = len(ref_paras)
cited_set = set(cite_locations.keys())
missing_from_bib = [c for c in cited_set if c > total_refs or c < 1]
uncited_in_bib = [i for i in range(1, total_refs + 1) if i not in cited_set]

print(f"\nTotal references in bibliography: {total_refs}")
print(f"Total unique cited numbers: {len(cited_set)} (min: {min(cited_set) if cited_set else 0}, max: {max(cited_set) if cited_set else 0})")
print(f"Numbers cited but missing from bibliography: {missing_from_bib}")
print(f"References in bibliography NOT cited anywhere: {uncited_in_bib}")

# 5. Check table citations introduced in text prior to table
print(f"\nTable citations not introduced in body text prior to the table: {len(table_citations_not_in_text_prior)}")
for item in table_citations_not_in_text_prior:
    print(f"  Ref [{item['cite']}] first appears in Table {item['table']} ({item['cell']}): {item['text'][:60]}")

# 6. Placeholders / Flags search across all paragraphs, tables, and runs
placeholder_patterns = [
    r'NEEDS\s*SOURCE', r'FLAG', r'TODO', r'MISSING', r'\[\?\]', r'Author\s*Action',
    r'NOTE:', r'UNVERIFIED'
]
found_placeholders = []

for idx, p in enumerate(doc.paragraphs):
    # Check text
    for pat in placeholder_patterns:
        m = re.search(pat, p.text, re.IGNORECASE)
        if m:
            found_placeholders.append({
                "loc": f"Paragraph {idx}",
                "match": m.group(0),
                "text": p.text[:100]
            })
    # Check red or highlighted runs
    for r in p.runs:
        if r.font.color and r.font.color.rgb:
            rgb_str = str(r.font.color.rgb)
            if rgb_str in ['B40000', 'FF0000', 'B22222']:
                found_placeholders.append({
                    "loc": f"Paragraph {idx} (Run)",
                    "match": f"Red text ({rgb_str})",
                    "text": r.text[:80]
                })
        if r.font.highlight_color:
            found_placeholders.append({
                "loc": f"Paragraph {idx} (Run)",
                "match": f"Highlighted ({r.font.highlight_color})",
                "text": r.text[:80]
            })

for t_idx, tbl in enumerate(doc.tables):
    for r_idx, row in enumerate(tbl.rows):
        for c_idx, cell in enumerate(row.cells):
            for pat in placeholder_patterns:
                m = re.search(pat, cell.text, re.IGNORECASE)
                if m:
                    found_placeholders.append({
                        "loc": f"Table {t_idx+1} (R{r_idx}C{c_idx})",
                        "match": m.group(0),
                        "text": cell.text[:80]
                    })
            for p in cell.paragraphs:
                for r in p.runs:
                    if r.font.color and r.font.color.rgb:
                        rgb_str = str(r.font.color.rgb)
                        if rgb_str in ['B40000', 'FF0000', 'B22222']:
                            found_placeholders.append({
                                "loc": f"Table {t_idx+1} R{r_idx}C{c_idx} (Run)",
                                "match": f"Red text ({rgb_str})",
                                "text": r.text[:80]
                            })

print(f"\nPlaceholders / Flags / Highlights found: {len(found_placeholders)}")
for p in found_placeholders:
    print(f"  [{p['loc']}] {p['match']}: {p['text']}")

# 7. Check bibliography entries completeness (PLOS ONE / NLM Vancouver)
# Standard format: Author(s). Title. Journal. Year;Volume(Issue):Pages. doi:10.xxx
incomplete_entries = []
for idx, p in enumerate(ref_paras):
    num = idx + 1
    t = p.text.strip()
    
    # Checks:
    has_author = bool(re.match(r'^\d+\.\s+[A-Z][a-zA-Z\s\-,\.]+', t))
    has_year = bool(re.search(r'\b(19\d\d|20\d\d)\b', t))
    has_doi_or_url = bool(re.search(r'(doi:|doi\.org|http|https|Available:)', t))
    has_journal_or_book = bool(re.search(r'\b(Nature|Journal|Water|Sciences|Bulletin|Advances|Letters|Press|McGraw-Hill|Springer|OTexts|CRC|Wiley|PMLR|Conference|Transactions)\b', t, re.IGNORECASE))
    
    # Missing pages or volume for journal articles (skip books, websites)
    is_book_or_web = bool(re.search(r'(McGraw-Hill|Springer|Press|Wiley & Sons|OTexts|Available:|preliminary|survey|ICLR)', t, re.IGNORECASE))
    has_vol_pages = bool(re.search(r';\d+(\(\d+\))?:\d+([–\-]\d+)?', t)) or bool(re.search(r';\d+:\w+', t))
    
    issues = []
    if not has_year: issues.append("Missing Year")
    if not has_doi_or_url: issues.append("Missing DOI/URL")
    if not is_book_or_web and not has_vol_pages: issues.append("Missing Vol/Pages/ArtNum")
    
    if issues:
        incomplete_entries.append({
            "num": num,
            "issues": issues,
            "text": t
        })

print(f"\nIncomplete reference entries: {len(incomplete_entries)}")
for e in incomplete_entries:
    print(f"  Ref [{e['num']}] Issues: {', '.join(e['issues'])}\n       Text: {e['text']}")
