#!/usr/bin/env bash
# Download pre-trained SAM / SAM 2 checkpoints into ./checkpoints
# Usage: bash scripts/download_checkpoints.sh [vit_b|vit_l|vit_h|sam2|all]   (default: vit_b vit_h)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p checkpoints

SAM_BASE=https://dl.fbaipublicfiles.com/segment_anything
SAM2_BASE=https://dl.fbaipublicfiles.com/segment_anything_2/092824

fetch() { # url
  local f="checkpoints/$(basename "$1")"
  if [[ -f "$f" ]]; then echo "exists: $f"; else echo "downloading: $f"; curl -L --fail -o "$f" "$1"; fi
}

targets=("${@:-vit_b vit_h}")
for t in ${targets[@]}; do
  case "$t" in
    vit_b) fetch "$SAM_BASE/sam_vit_b_01ec64.pth" ;;
    vit_l) fetch "$SAM_BASE/sam_vit_l_0b3195.pth" ;;
    vit_h) fetch "$SAM_BASE/sam_vit_h_4b8939.pth" ;;
    sam2)  fetch "$SAM2_BASE/sam2.1_hiera_base_plus.pt"; fetch "$SAM2_BASE/sam2.1_hiera_large.pt" ;;
    all)   bash "$0" vit_b vit_l vit_h sam2 ;;
    *) echo "unknown target: $t"; exit 1 ;;
  esac
done
