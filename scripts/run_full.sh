#!/usr/bin/env bash
# Full reconstructed campaign with the default settings. Add --resume to continue a saved one.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export XDG_DATA_HOME="$PWD/inspect-data"
exec uv run --locked python -m scheming_inspect.campaign \
  --profile full --poststages all --execute "$@"
