#!/bin/bash
# =============================================================================
# Reproduce one COMPASS result from the released artifacts. Nothing is fitted:
#
#   generations/<model>/<dataset>/   the standard-prompt run on the full test
#                                    split (prompts, generations, labels)
#   vectors/<model>/<fit>.npz        the steering vectors (theta, sigma per head)
#   vectors/settings.json            the heads, alpha and token cap per setting,
#                                    with the paper's numbers and `reference`:
#                                    what this script produced on our hardware
#
# The stored prompts are replayed with the vectors added at the listed heads,
# and the steered answers are graded with the same instrument as the
# standard-prompt rows.
#
#   ./reproduce.sh <model> <dataset>      e.g. ./reproduce.sh llama gsm8k
#   ./reproduce.sh list                   every released setting
#
#   model    llama | qwen3_4b | gemma4_12b
#   dataset  gsm8k | svamp | math500 | gsm_plus | harp
#
# Activate the model family's environment first (README, Setup). Needs
# EMBED_ROOT and MODEL_CACHE_ROOT in data/paths.py; outputs go to
# $EMBED_ROOT/reproduce/<model>_<dataset>/ and the run resumes per row.
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SETTINGS=vectors/settings.json
if [ "${1:-}" = list ]; then
  python3 - "$SETTINGS" <<'PYEOF'
import json, sys
print(f"{'setting':22} {'fitted on':10} {'band':6} {'alpha':>6}   standard -> COMPASS")
for key, s in json.load(open(sys.argv[1])).items():
    ref = s["reference"]["compass"]
    print(f"{key:22} {s['fit_dataset']:10} {s['band']:6} {s['alpha']:>6g}   "
          f"{s['reference']['standard']:.2f} -> {'  n/a' if ref is None else format(ref, '.2f')}   "
          f"(paper: {s['paper']['standard']:.1f} -> {s['paper']['compass']:.1f})")
PYEOF
  exit 0
fi
[ $# -eq 2 ] || { echo "usage: ./reproduce.sh <model> <dataset>   |   ./reproduce.sh list" >&2; exit 1; }
MODEL_TAG=$1; DATASET=$2

eval "$(python3 data/paths.py --sh)"
: "${EMBED_ROOT:?set EMBED_ROOT in data/paths.py}"

# One setting -> shell variables.
eval "$(python3 - "$SETTINGS" "$MODEL_TAG/$DATASET" <<'PYEOF'
import json, shlex, sys
settings = json.load(open(sys.argv[1]))
s = settings.get(sys.argv[2])
if s is None:
    sys.exit(f"no released setting {sys.argv[2]!r}; one of: {' '.join(settings)}")
for name, value in (("MODEL_ID", s["model"]), ("VECTORS", s["vectors"]),
                    ("STANDARD", s["standard"]), ("BAND", s["band"]),
                    ("HEADS", " ".join(s["heads"])), ("ALPHA", f"{s['alpha']:g}"),
                    ("MNT", s["max_new_tokens"]), ("MPT", s["max_prompt_tokens"]),
                    ("BS", s["batch_size"]), ("SEED", s["seed"]), ("DTYPE", s["dtype"])):
    print(f"{name}={shlex.quote(str(value))}")
PYEOF
)"
BATCH_SIZE=${BATCH_SIZE:-$BS}
OUT=$EMBED_ROOT/reproduce/${MODEL_TAG}_${DATASET}
GEN=gen_HE${BAND}_alpha${ALPHA}_com_cos.jsonl

echo "model     $MODEL_ID"
echo "dataset   $DATASET   (standard-prompt run: $STANDARD)"
echo "vectors   $VECTORS   band $BAND   alpha $ALPHA"
echo "heads     $HEADS"
echo "output    $OUT"
echo

python3 -u -m src.steering.steering_driver \
  --model_name "$MODEL_ID" --dtype "$DTYPE" \
  --vectors "$VECTORS" --exp1_test_collection "$STANDARD" --out_dir "$OUT" \
  --heads $HEADS --heads_tag "E$BAND" --alpha "$ALPHA" \
  --seed "$SEED" --batch_size "$BATCH_SIZE" \
  --max_new_tokens "$MNT" --max_prompt_tokens "$MPT"

# The grading instrument of the paper: the deterministic grader OR the
# restated answer, for the rows the deterministic pass marks wrong.
python3 -u -m src.core.grading --collection "$STANDARD" \
  --gen_dir "$OUT" --gen_glob "$GEN" --batch_size "$BATCH_SIZE" --dtype "$DTYPE"

python3 - "$OUT/summary_HE${BAND}_alpha${ALPHA}_com_cos.json" "$STANDARD/grade.json" "$SETTINGS" "$MODEL_TAG/$DATASET" <<'PYEOF'
import json, sys
run, standard = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
s = json.load(open(sys.argv[3]))[sys.argv[4]]
print(f"\n{'':17}{'this run':>9}{'reference':>11}{'paper':>8}")
print(f"{'standard prompt':17}{standard['final_accuracy']:9.2f}{s['reference']['standard']:11.2f}{s['paper']['standard']:8.1f}")
ref = s["reference"]["compass"]
print(f"{'COMPASS':17}{100 * run['accuracy']:9.2f}{'n/a' if ref is None else format(ref, '.2f'):>11}{s['paper']['compass']:8.1f}")
print(f"over {run['n']} rows; {run['flipped_to_correct']} wrong->right, {run['flipped_to_wrong']} right->wrong")
PYEOF
