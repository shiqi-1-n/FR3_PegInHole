#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME="$HERE/.frozen_runtime"
export PYTHONDONTWRITEBYTECODE=1
if [[ ! -d "$RUNTIME" ]]; then
  mkdir -p "$RUNTIME.tmp"
  python3 -m zipfile -e "$HERE/archive/frozen_runtime.zip" "$RUNTIME.tmp"
  mv "$RUNTIME.tmp" "$RUNTIME"
fi
mode="${1:-help}"; if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
 eval) exec python3 -u "$RUNTIME/main.py" --mode eval "$@" ;;
 demo) exec python3 -u "$RUNTIME/main.py" --mode demo --capture-dir "$HERE/demo" "$@" ;;
 review) exec python3 -u "$RUNTIME/main.py" --mode review "$@" ;;
 *) echo 'Use eval, demo, or review; original frozen source, not refactored candidate.' ;;
esac
