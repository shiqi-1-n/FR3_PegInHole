"""Identity checks for the refactored runtime, never historical E hashes."""
from pathlib import Path
import hashlib
import sys

def runtime_source_identity():
    root=Path(__file__).resolve().parent
    result={}
    for p in sorted(root.glob('*.py')):
        name='__main__' if p.stem=='env' else 'fr3_insert' if p.stem=='__init__' else 'fr3_insert.'+p.stem
        mod=sys.modules.get(name)
        actual=Path(getattr(mod,'__file__','')).resolve()
        if actual!=p.resolve():
            raise RuntimeError('REFACTORED_MODULE_ORIGIN_DRIFT:'+name)
        result[p.name]={'path':str(actual),'sha256':hashlib.sha256(actual.read_bytes()).hexdigest()}
    return result
