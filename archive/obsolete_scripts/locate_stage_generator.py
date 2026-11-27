"""
Deep search for the original stage generator and generation mechanisms across the repository.
Excludes .venv and .git directories.
"""

import os
import re

ROOT_DIR = r"d:\Downloads File\HydroRAG research paper"
EXCLUDE_DIRS = {".venv", ".git", "__pycache__", "node_modules"}

SEARCH_TERMS = [
    r"125\s*\*\s*stage",
    r"125\s*\*",
    r"250",
    r"generate.*stage",
    r"simulate.*stage",
    r"synthetic.*stage",
    r"stage_meters",
    r"stage.*generation",
    r"rating_curve",
    r"Q\s*=\s*",
    r"discharge_m3s"
]

compiled_regexes = [re.compile(p, re.IGNORECASE) for p in SEARCH_TERMS]

def scan_file(filepath):
    # Only search text-like files
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in [".py", ".md", ".tex", ".json", ".csv", ".txt", ".rdb", ".sh", ".bat", ".ps1"]:
        return []
    
    # Skip large CSVs over 2MB
    if ext == ".csv" and os.path.getsize(filepath) > 2 * 1024 * 1024:
        return []

    hits = []
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for line_no, line in enumerate(f, 1):
                for regex in compiled_regexes:
                    if regex.search(line):
                        hits.append((filepath, line_no, regex.pattern, line.strip()))
                        break
    except Exception as e:
        pass
    return hits

def main():
    print("=" * 80)
    print("SCANNING CODEBASE FOR ORIGINAL STAGE GENERATOR & MECHANISMS")
    print("=" * 80)
    
    all_hits = []
    file_count = 0
    
    for root, dirs, files in os.walk(ROOT_DIR):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for f in files:
            file_count += 1
            path = os.path.join(root, f)
            hits = scan_file(path)
            if hits:
                all_hits.extend(hits)
                
    print(f"Scanned {file_count} files.")
    print(f"Found {len(all_hits)} matching lines.")
    print("-" * 80)
    
    # Group by file
    hits_by_file = {}
    for path, line_no, pattern, line in all_hits:
        rel = os.path.relpath(path, ROOT_DIR)
        if rel not in hits_by_file:
            hits_by_file[rel] = []
        hits_by_file[rel].append((line_no, pattern, line))
        
    for rel_path, lines in sorted(hits_by_file.items()):
        print(f"\nFile: {rel_path} ({len(lines)} matches)")
        for lno, pat, ltxt in lines[:8]:
            print(f"  Line {lno} [{pat}]: {ltxt[:100]}")
        if len(lines) > 8:
            print(f"  ... and {len(lines)-8} more matches in this file")

if __name__ == "__main__":
    main()
