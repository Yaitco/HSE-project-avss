#!/usr/bin/env bash
set -eu

dataset="$(realpath "${1:?Pass the dataset directory}")"
output="$(realpath -m "${2:?Pass the output directory}")"
model="${3:?Pass the checkpoint name}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
bundle="$(realpath "${AVSS_BUNDLE_DIR:-saved/hf_avss_models}")"

AVSS_BUNDLE_DIR="$bundle" python inference.py --config-path "$bundle/$model" \
  "data_dir='$dataset'" "inferencer.save_path='$output/$model'" \
  "hydra.run.dir='$output/hydra/$model'"
