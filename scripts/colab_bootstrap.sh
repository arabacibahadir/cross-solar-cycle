#!/usr/bin/env bash
# Installs the package and creates the Drive layout; run it after Drive is mounted and the repo
# is cloned. It works from any directory. MTF_DRIVE_ROOT overrides the Drive root.
# Usage inside a Colab cell:  !bash scripts/colab_bootstrap.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DRIVE="${MTF_DRIVE_ROOT:-/content/drive/MyDrive/mtf-solarnet}"
pip install -q -e ".[dev]"
MTF_DRIVE_ROOT="$DRIVE" python - <<'PY'
import os
from pathlib import Path
root = Path(os.environ["MTF_DRIVE_ROOT"])
for sub in ("manifest", "shards", "labels", "reports", "synthetic", "checkpoints", "runs"):
    (root / sub).mkdir(parents=True, exist_ok=True)
print("Drive layout ready at", root)
PY
