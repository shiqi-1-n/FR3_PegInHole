#!/usr/bin/env bash
# Launch a frozen E evaluation; no training, no automatic image pull.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode="${1:-smoke}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1
case "$mode" in
  smoke|demo|eval|review)
    exec python3 -u main.py --mode "$mode" "$@"
    ;;
  verify)
    [[ $# -eq 0 ]] || { echo 'verify takes no arguments' >&2; exit 2; }
    sha256sum -c --quiet SHA256SUMS
    exec python3 verify_package.py
    ;;
  check)
    [[ $# -eq 0 ]] || { echo 'check takes no arguments' >&2; exit 2; }
    python3 verify_package.py --core
    exec python3 check_environment.py
    ;;
  -h|--help|help)
    cat <<'EOF'
bash run.sh                 # replay one historical successful seed (smoke)
bash run.sh demo            # replay and record RGB views
bash run.sh eval --num-scenes 10
bash run.sh eval --protocol independent100
bash run.sh smoke --dry-run # no Docker launch
bash run.sh verify         # release files and original historical pins
bash run.sh check          # read-only host preflight; no simulation
bash run.sh review --review-dir /path/to/smoke/run
EOF
    ;;
  *) echo "Unknown mode: $mode; use bash run.sh help" >&2; exit 2;;
esac
