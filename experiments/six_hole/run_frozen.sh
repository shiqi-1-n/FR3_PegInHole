#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME="$HERE/.frozen_runtime"
if [[ ! -d "$RUNTIME" ]]; then
  TMP="$(mktemp -d "$HERE/.frozen_runtime.XXXXXX")"
  python3 -m zipfile -e "$HERE/archive/HR_validated_runtime.zip" "$TMP"
  mv -T -- "$TMP" "$RUNTIME"
fi
exec bash "$RUNTIME/run.sh" "$@"
