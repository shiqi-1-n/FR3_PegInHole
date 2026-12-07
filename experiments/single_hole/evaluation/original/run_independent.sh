#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec 9>.formal.lock
flock -n 9 || { echo '[FR3_EI100_STOP] ANOTHER_RUN_ACTIVE'; exit 3; }
[[ -f STOP_AFTER_ROUND ]] || { echo '[FR3_EI100_STOP] KEEP_STAGE1_PAUSED'; exit 4; }
sha256sum -c PACKAGE_SHA256.txt
(cd stage2_E_independent_100_20261206 && sha256sum -c SHA256.txt)
PYTHONDONTWRITEBYTECODE=1 python3 -u stage2_E_independent_100_20261206/run_eval.py
