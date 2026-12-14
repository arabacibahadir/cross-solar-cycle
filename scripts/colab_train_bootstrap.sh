#!/usr/bin/env bash
# Prepare a Colab training session: installs the training extras, packs the splits from the
# Drive shards into a cache on the runtime's local disk and prints the free disk and RAM.
# Run it after Drive is mounted; it works from any directory. MTF_DRIVE_ROOT overrides the Drive root.
# Usage inside a Colab cell (CACHE is an absolute path):  !bash scripts/colab_train_bootstrap.sh /content/cache train,val,test
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [ "$#" -ne 2 ]; then
    echo "usage: $0 CACHE SPLITS   (e.g. $0 /content/cache train,val,test)" >&2
    exit 2
fi
CACHE="$1"
SPLITS="$2"
DRIVE="${MTF_DRIVE_ROOT:-/content/drive/MyDrive/mtf-solarnet}"

pip install -q -e ".[train]"

if [ ! -f "$DRIVE/manifest/records.csv" ]; then
    echo "error: '$DRIVE/manifest/records.csv' not found; mount Drive and finish tier generation first" >&2
    exit 1
fi

python scripts/pack_splits.py --root "$DRIVE" --cache "$CACHE" --splits "$SPLITS"

echo "Free disk on '$CACHE':"
df -h "$CACHE" | tail -n 1
echo "RAM:"
free -h
