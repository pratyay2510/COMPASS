#!/bin/bash
# =============================================================================
# Download the datasets and models COMPASS uses. Neither is in the repository.
#
#   ./download.sh datasets            all six datasets -> $DATASETS_ROOT
#   ./download.sh models              all three models -> $MODEL_CACHE_ROOT
#   ./download.sh all                 both
#
#   ./download.sh dataset <name>      one of: math gsm8k svamp math500 gsm_plus harp
#   ./download.sh model <name>        one of: llama qwen3_4b gemma4_12b
#
# Set DATASETS_ROOT and MODEL_CACHE_ROOT in data/paths.py first. Run inside any
# of the three environments (it needs `datasets` and `huggingface_hub`).
#
# Llama-3.1-8B-Instruct and Gemma are gated on the Hugging Face Hub: accept
# their licenses on the model pages and log in (`huggingface-cli login`, or
# export HF_TOKEN) before downloading them.
#
#   datasets   MATH       EleutherAI/hendrycks_math      fitting pool, dev rows
#              GSM8K      openai/gsm8k                   fitting pool, dev rows, test
#              SVAMP      ChilleD/SVAMP                  fitting pool, dev rows, test
#              MATH-500   HuggingFaceH4/MATH-500         test
#              GSM-Plus   qintongli/GSM-Plus             test (transfer)
#              HARP       github.com/aadityasingh/HARP   test (transfer)
#   models     llama        meta-llama/Llama-3.1-8B-Instruct
#              qwen3_4b     Qwen/Qwen3-4B
#              gemma4_12b   google/gemma-4-12B-it
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
eval "$(python3 data/paths.py --sh)"

DATASETS="math gsm8k svamp math500 gsm_plus harp"
MODELS="llama qwen3_4b gemma4_12b"

model_id() {
  case "$1" in
    llama)      echo meta-llama/Llama-3.1-8B-Instruct ;;
    qwen3_4b)   echo Qwen/Qwen3-4B ;;
    gemma4_12b) echo google/gemma-4-12B-it ;;
    *) echo "unknown model '$1' (one of: $MODELS)" >&2; return 1 ;;
  esac
}

dataset() {
  : "${DATASETS_ROOT:?set DATASETS_ROOT in data/paths.py}"
  case "$1" in
    harp)
      # HARP ships as a zipped JSONL in its GitHub repository.
      if [ -f "$HARP_JSONL" ]; then echo "harp: already at $HARP_JSONL"; return 0; fi
      mkdir -p "$(dirname "$HARP_JSONL")"
      curl -fL -o "$HARP_JSONL.zip" https://github.com/aadityasingh/HARP/raw/main/HARP.jsonl.zip
      python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
        "$HARP_JSONL.zip" "$(dirname "$HARP_JSONL")"
      [ -f "$HARP_JSONL" ] || { echo "harp: HARP.jsonl not found after unzip" >&2; return 1; }
      echo "harp -> $HARP_JSONL" ;;
    math|gsm8k|svamp|math500|gsm_plus)
      python3 -m src.utils.collect.download_dataset "$1" ;;
    *) echo "unknown dataset '$1' (one of: $DATASETS)" >&2; return 1 ;;
  esac
}

model() {
  : "${MODEL_CACHE_ROOT:?set MODEL_CACHE_ROOT in data/paths.py}"
  local id; id=$(model_id "$1")
  # Into the per-model cache directory the loaders read (common.model_cache_dir).
  HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1} python3 - "$id" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
from src.core.common import model_cache_dir
model = sys.argv[1]
path = snapshot_download(model, cache_dir=model_cache_dir(model))
print(f"{model} -> {path}")
PYEOF
}

case "${1:-}" in
  datasets) for d in $DATASETS; do dataset "$d"; done ;;
  models)   for m in $MODELS; do model "$m"; done ;;
  all)      for d in $DATASETS; do dataset "$d"; done
            for m in $MODELS; do model "$m"; done ;;
  dataset)  dataset "${2:?which dataset? one of: $DATASETS}" ;;
  model)    model "${2:?which model? one of: $MODELS}" ;;
  *) sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
