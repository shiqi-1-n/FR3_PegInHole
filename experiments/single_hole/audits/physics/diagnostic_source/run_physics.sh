#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec 9>.formal.lock
flock -n 9 || { echo '[FR3_SINGLE_PHYSICS_STOP] ANOTHER_RUN_ACTIVE'; exit 3; }
[[ -f STOP_AFTER_ROUND ]] || { echo '[FR3_SINGLE_PHYSICS_STOP] KEEP_STAGE1_PAUSED'; exit 4; }
(cd single_E_physics_20261207 && sha256sum -c SHA256.txt)
PYTHONDONTWRITEBYTECODE=1 python3 -u single_E_physics_20261207/run_physics.py
