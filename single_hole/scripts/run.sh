#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
mode="${1:-smoke}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  smoke) exec python3 -u scripts/launch.py --mode smoke "$@" ;;
  infer) exec python3 -u scripts/launch.py --mode eval "$@" ;;
  verify) [[ $# -eq 0 ]]; exec python3 scripts/verify.py ;;
  check) [[ $# -eq 0 ]]; python3 scripts/verify.py; exec python3 scripts/check_environment.py ;;
  help|-h|--help) printf '%s\n' 'bash run.sh                         # one frozen successful seed' 'bash run.sh infer --seed 123        # one requested scene' 'bash run.sh infer                   # one new random scene' 'bash run.sh smoke --dry-run         # no simulation' 'bash run.sh verify                  # local integrity' 'bash run.sh check                   # environment preflight' ;;
  *) echo "Unknown mode: $mode; use bash run.sh help" >&2; exit 2 ;;
esac
