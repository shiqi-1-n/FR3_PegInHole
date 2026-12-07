#!/usr/bin/env python3
"""Verify self-contained runtime files; no dependency on experiment history."""
import argparse, hashlib, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--core',action='store_true',help='compatibility alias; all runtime files are checked')
p.parse_args()
rows=[]
for line in (ROOT/'SHA256SUMS').read_text().splitlines():
    expected, name=line.split('  ',1)
    target=ROOT/name
    if not target.is_file():
        print('MISSING',name); rows.append(False); continue
    with target.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
    ok=actual==expected
    if not ok: print('HASH_MISMATCH',name,actual)
    rows.append(ok)
print(f'STATIC_HASH_CHECK {sum(rows)}/{len(rows)}; not a runtime test')
sys.exit(0 if rows and all(rows) else 1)
