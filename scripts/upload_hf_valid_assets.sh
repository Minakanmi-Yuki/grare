#!/usr/bin/env bash
# Publish checkpoints, dumps, and features for each released detector and camera.
set -euo pipefail

if [[ -n "${GRARE_ASSET_WORKSPACE:-}" ]]; then
  source "$GRARE_ASSET_WORKSPACE/grare_paths.env"
fi
for path_var in GRARE_OUTPUT_ROOT GRARE_DATA_ROOT GRARE_DUMP_ROOT GRASPNET_ROOT GRARE_POINT_MAE_CKPT; do
  if [[ -z "${!path_var:-}" ]]; then
    echo "Missing $path_var. Set GRARE_ASSET_WORKSPACE or source grare_paths.env." >&2
    exit 2
  fi
done
if [[ -z "${HF_TOKEN:-}" && -n "${HF_TOKEN_FILE:-}" ]]; then
  HF_TOKEN="$(<"$HF_TOKEN_FILE")"
fi
: "${HF_TOKEN:?Set HF_TOKEN or provide HF_TOKEN_FILE.}"
export HF_TOKEN
grare_python="${GRARE_PYTHON:-python}"

settings=(
  "graspnet_baseline realsense gn_realsense"
  "graspnet_baseline kinect gn_kinect"
  "scale_balanced_grasp realsense sbg_realsense"
  "economicgrasp realsense eg_realsense"
  "economicgrasp kinect eg_kinect"
  "hggd realsense hggd_realsense"
  "hggd kinect hggd_kinect"
  "rngnet realsense rngnet_realsense"
  "rngnet kinect rngnet_kinect"
)

for setting in "${settings[@]}"; do
  read -r detector camera config <<<"${setting}"
  echo "[upload] checkpoint ${config}"
  "${grare_python}" scripts/publish_hf_assets.py checkpoint --config "configs/${config}.yaml"
  echo "[upload] dumps ${detector}/${camera}"
  "${grare_python}" scripts/publish_hf_assets.py dumps --detector "${detector}" --camera "${camera}"
  echo "[upload] features ${detector}/${camera}"
  "${grare_python}" scripts/publish_hf_assets.py features --detector "${detector}" --camera "${camera}"
done
