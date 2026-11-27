"""
Clean author double-dots and synchronize build_manuscript_v9_docx_and_pdf.py.
"""

import re
from reference_data import REFERENCES_DATA

with open('HydroRAG_v9/scripts/build_manuscript_v9_docx_and_pdf.py', 'r', encoding='utf-8') as f:
    text = f.read()

# Build the verified references_list python strings
ref_strings = []
for r in REFERENCES_DATA:
    authors = r["authors"].rstrip('.')
    title = r["title"].rstrip('.')
    journal = r["journal_or_publisher"].rstrip('.')
    year = r["year"]
    vol = r["volume"]
    issue = r["issue"]
    pages = r["pages_or_artnum"]
    doi = r["doi"]
    url = r["url"]
    t = r["type"]

    if t == "Journal Article":
        vol_issue = f"{vol}"
        if issue:
            vol_issue += f"({issue})"
        pages_str = f":{pages}" if pages else ""
        s = f"{authors}. {title}. {journal}. {year};{vol_issue}{pages_str}."
        if doi:
            s += f" doi: {doi}"
        elif url:
            s += f" Available from: {url}"
    elif t == "Book":
        s = f"{authors}. {title}. {r['address']}: {journal}; {year}."
        if doi:
            s += f" doi: {doi}"
        elif url:
            s += f" Available from: {url}"
    elif t == "Conference Paper":
        if pages and pages != "Conference Paper":
            s = f"{authors}. {title}. In: {journal}. {year}. p. {pages}."
        else:
            s = f"{authors}. {title}. In: {journal}; {year}."
        if doi:
            s += f" doi: {doi}"
        elif url:
            s += f" Available from: {url}"
    elif t == "Report":
        s = f"{authors}. {title}. {r['address']}: {journal}; {year}."
        if url:
            s += f" Available from: {url}"
    else:  # Preprint
        s = f"{authors}. {title}. {journal} [Preprint]. {year}."
        if doi:
            s += f" doi: {doi}"
        if url:
            s += f" Available from: {url}"

    clean_s = s.replace('"', '\\"')
    ref_strings.append(f'        "{clean_s}"')

new_refs_code = "    references_list = [\n" + ",\n".join(ref_strings) + "\n    ]"

text = re.sub(r'    references_list = \[.*?\]\s+for idx', lambda m: new_refs_code + "\n    for idx", text, flags=re.DOTALL)

with open('HydroRAG_v9/scripts/build_manuscript_v9_docx_and_pdf.py', 'w', encoding='utf-8') as f:
    f.write(text)

print("Updated build_manuscript_v9_docx_and_pdf.py without double dots.")
