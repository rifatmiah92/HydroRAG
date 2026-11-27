import re
import os

with open('HydroRAG_v9/scripts/build_manuscript_v9_docx_and_pdf.py', 'r', encoding='utf-8') as f:
    text = f.read()

# Find all citations in text order
pattern = re.compile(r'\[(\d+(?:[,\s–-]+\d+)*)\]')
citations_in_order = []
for line in text.split('\n'):
    if 'references_list =' in line:
        break
    matches = pattern.findall(line)
    for m in matches:
        # Split by comma or whitespace or dash
        nums = re.findall(r'\b\d+\b', m)
        for n in nums:
            val = int(n)
            if val <= 69:
                citations_in_order.append(val)

print("Total citation occurrences in docx builder before reference list:", len(citations_in_order))

# Print first appearance of each number
first_app = []
seen = set()
for c in citations_in_order:
    if c not in seen:
        first_app.append(c)
        seen.add(c)

print("First appearance order of citation numbers:")
print(first_app)

# Check missing numbers
missing = [i for i in range(1, 70) if i not in seen]
print(f"Numbers 1-69 not cited anywhere in body text ({len(missing)} missing):")
print(missing)
