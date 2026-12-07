#!/usr/bin/env bash
# No automatic installation or image replacement; check pinned environment.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" check
