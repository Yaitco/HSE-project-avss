#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" hf download YaItco/avss-models \
  --local-dir "${AVSS_BUNDLE_DIR:-saved/hf_avss_models}" \
  --include '*/model.pth' --include '*/inference.yaml' --include 'common/*'
