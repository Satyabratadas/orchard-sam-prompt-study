#!/usr/bin/env bash
# Download the ACFR Orchard Fruit Dataset (Univ. of Sydney, 2016) into ./data/raw
# The apple subset (1,120 images, 308x202, circle annotations + pixel fruit masks)
# lives under acfr-fruit-dataset/apples after extraction.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
URL=http://data.acfr.usyd.edu.au/ag/treecrops/2016-multifruit/acfr-multifruit-2016.zip
ZIP=data/raw/acfr-multifruit-2016.zip
[[ -f "$ZIP" ]] || curl -L --fail -o "$ZIP" "$URL"
unzip -q -n "$ZIP" -d data/raw
echo "Done. Contents of data/raw:"; ls data/raw

# Fallback dataset (only if ACFR per-apple GT proves unreliable):
# MinneApple — https://conservancy.umn.edu/handle/11299/206575
