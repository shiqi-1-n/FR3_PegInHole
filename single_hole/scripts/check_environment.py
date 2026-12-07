#!/usr/bin/env python3
"""Read-only host checks. Does not start Docker containers or pull images."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
meta = json.loads((ROOT / 'environment/host_image_metadata.json').read_text())
expected = json.JSONDecoder().raw_decode(meta['image_inspect']['stdout'])[0]
image = meta['image_requested_now']
def run(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
def main():
    if sys.version_info < (3, 11):
        raise RuntimeError('Python 3.11+ required')
    if not shutil.which('docker'):
        raise RuntimeError('Docker not found')
    print('HOST_PYTHON', sys.version.split()[0])
    print('DOCKER', run(['docker','version','--format','{{.Server.Version}}']))
    actual = run(['docker','image','inspect','--format','{{.Id}}',image])
    if actual != expected:
        raise RuntimeError(f'LOCAL_IMAGE_ID_DRIFT: {actual}; expected {expected}')
    print('IMAGE_MATCH', actual)
    active = run(['docker','ps','--format','{{.Image}} {{.Names}}'])
    if any('isaac-lab' in x.lower() or 'fr3formal' in x.lower() for x in active.splitlines()):
        raise RuntimeError('OTHER_ISAAC_RUNNING: ' + active)
    print('FFMPEG', shutil.which('ffmpeg') or 'not found; demo will retain frames only')
    if shutil.which('nvidia-smi'):
        print('GPU', run(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader']))
    else:
        print('GPU_CHECK_PENDING: nvidia-smi unavailable')
    print('HOST_PREFLIGHT_PASS; GPU container access, assets, shared lock and physics are checked at actual run or remain unverified')
if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        print('HOST_PREFLIGHT_STOP', str(e), file=sys.stderr)
        sys.exit(2)
