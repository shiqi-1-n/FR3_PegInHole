#!/usr/bin/env python3
"""Static integrity only; missing or changed files fail closed."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
R=Path(__file__).resolve().parent
def check(path,expected,allow_archive=False):
    p=R/path
    if p.is_file():
        with p.open("rb") as f: h=hashlib.file_digest(f,"sha256").hexdigest()
    elif allow_archive:
        try:
            with zipfile.ZipFile(R/"experiments/archive/RC3_historical_records.zip") as z:
                h=hashlib.sha256(z.read(path)).hexdigest()
        except (OSError,KeyError,zipfile.BadZipFile):
            print("MISSING",path);return False
    else:
        print("MISSING",path);return False
    if h!=expected: print("HASH_MISMATCH",path,h);return False
    return True
rows=json.loads((R/"docs/source_mapping.json").read_text()); extra=json.loads((R/"configs/missing_required.json").read_text())
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--core",action="store_true",help="verify runtime files only, without experiments")
a=parser.parse_args()
if a.core: rows=[x for x in rows if x["path"].startswith(("src/","configs/"))]
checks=[check(x["path"],x["sha256"],allow_archive=not a.core and not x["path"].startswith(("src/","configs/","weights/"))) for x in rows]+[check(p,h) for p,h in extra.items()]
print(f"STATIC_HASH_CHECK {sum(checks)}/{len(checks)}; not a runtime test")
sys.exit(0 if all(checks) else 1)
