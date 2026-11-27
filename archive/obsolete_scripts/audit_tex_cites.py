import re

with open('HydroRAG_v9/manuscript/HydroRAG_PLOS_ONE_manuscript_v9.tex', 'r', encoding='utf-8') as f:
    text = f.read()

main_text = text.split(r'\begin{thebibliography}')[0]

# Extract bibitems in order to know key -> index mapping
bib_match = re.search(r'\\begin\{thebibliography\}\{10\}(.*?)\\end\{thebibliography\}', text, re.DOTALL)
bib_content = bib_match.group(1)
items = re.split(r'\\bibitem\{([^}]+)\}', bib_content)
bib_keys = items[1::2]
key_to_idx = {k: i for i, k in enumerate(bib_keys, 1)}

# Find all \cite{...} in main_text
cites = re.findall(r'\\cite\{([^}]+)\}', main_text)
order_indices = []
for c in cites:
    for k in c.split(','):
        k = k.strip()
        if k in key_to_idx:
            order_indices.append(key_to_idx[k])

first_app = []
seen = set()
for idx in order_indices:
    if idx not in seen:
        first_app.append(idx)
        seen.add(idx)

print("First appearance order in LaTeX tex file:")
print(first_app)

missing = [i for i in range(1, 70) if i not in seen]
print(f"Missing in LaTeX ({len(missing)}):", missing)
for m in missing:
    print(f"  [{m}] {bib_keys[m-1]}")
