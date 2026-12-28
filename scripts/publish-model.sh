#!/usr/bin/env bash
# Uploads Krite-1.0-0.15B (model directory, model card, license) to the Hugging Face Hub.
# Log in first: uvx --from huggingface_hub hf auth login. Usage: scripts/publish-model.sh [repo id]
set -euo pipefail
cd "$(dirname "$0")/.."
model=${KRITE_MODEL_DIR:-training/ckpt/late8-v2/candle}
repo=${1:-skyoo2003/Krite-1.0-0.15B}
if ! grep -q '"model_id": "Krite-1.0-0.15B"' "$model/krite.json"; then
  echo "FAIL: $model is not Krite-1.0-0.15B" >&2; exit 1
fi
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp "$model"/{model.safetensors,config.json,tokenizer.json,krite.json,probe.json} "$stage"/
cp docs/models/Krite-1.0-0.15B.md "$stage/README.md"
cp LICENSE "$stage/LICENSE"
uvx --from huggingface_hub hf upload "$repo" "$stage" . --repo-type model --commit-message "Krite-1.0-0.15B"
echo "model ok: https://huggingface.co/$repo"
