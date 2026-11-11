#!/bin/bash
# Resume the tg2v2 sweep: same order as run_tg2v2_sweep.sh, but skip any entrant/protocol cell that
# already has its full complement of folds in results/sota_tg2v2.csv.
#
# run_sota.py merges after each entrant finishes a protocol, so an interrupted sweep loses at most
# the cell it was in the middle of. This re-runs that cell and everything after it, and nothing
# before. A cell with only SOME of its folds is re-run, not topped up, because merging a partial
# cell with a later partial cell would mix two fits of the same configuration.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kareem/projects/celiac-ai-research/.venv/bin/python

complete() {  # complete <model> <split> -> 0 if the cell already holds every fold
  "$PY" - "$1" "$2" <<'PYEOF'
import sys
import pandas as pd
model, split = sys.argv[1], sys.argv[2]
try:
    met = pd.read_csv("results/sota_tg2v2.csv")
    spl = pd.read_csv("results/splits_tg2v2.csv", low_memory=False)
except FileNotFoundError:
    sys.exit(1)
want = spl[spl.split_kind == split].seed.nunique()
got = len(met[(met.model == model) & (met.split == split)])
sys.exit(0 if want and got >= want else 1)
PYEOF
}

run() {
  if complete "$1" "$2"; then echo "--- skip $1 on $2 (already complete)"; return; fi
  echo "=== $1 on $2 ($(date +%H:%M)) ==="
  "$PY" -u scripts/run_sota.py --target tg2v2 --split "$2" --model "$1" 2>&1 \
    | grep -E "AUROC [0-9]|FAILED|Traceback" || true
}

for split in scaffold scaffold_pub paper_lopo; do
  for model in logreg rf xgb; do run "$model" "$split"; done
done
for model in chemberta_frozen molformer_frozen tabpfn chemberta_ft chemprop chemprop_rdkit chemeleon; do
  for split in scaffold scaffold_pub paper_lopo; do run "$model" "$split"; done
done
echo "=== sweep finished $(date +%H:%M) ==="
