#!/bin/bash
# Re-run the TG2 sweep on the corrected 720-molecule label policy (target tg2v2).
#
# Ordered cheapest-and-most-decisive first, because the job is long and interruptible: the three
# tuned baselines finish all three protocols before any learned representation starts, so stopping
# early still leaves the comparison that matters. Each entrant merges into
# results/sota_tg2v2.csv and results/sota_preds_tg2v2.csv as it finishes; the committed
# results/sota_tg2.csv and results/sota_preds.csv are never written, because tg2v2 is a separate
# target in run_sota.paths().
#
# Measured cost from the v1 sweep's own `seconds` column: ~7 h over 51 folds for all ten entrants,
# of which ~6.7 h is the seven non-baseline entrants. The corrected set is 14% larger.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kareem/projects/celiac-ai-research/.venv/bin/python

run() {  # run <model-list> <split>
  echo "=== $1 on $2 ($(date +%H:%M)) ==="
  "$PY" -u scripts/run_sota.py --target tg2v2 --split "$2" --model "$1" 2>&1 \
    | grep -E "AUROC [0-9]|FAILED|Traceback" || true
}

for split in scaffold_pub paper_lopo; do run logreg,rf,xgb "$split"; done
for model in chemberta_frozen molformer_frozen tabpfn chemberta_ft chemprop chemprop_rdkit chemeleon; do
  for split in scaffold scaffold_pub paper_lopo; do run "$model" "$split"; done
done
echo "=== sweep finished $(date +%H:%M) ==="
