#!/usr/bin/env bash
# Evaluation half of stage 1: rescore each arm under re-spelling, check integrity, analyse.
#
# Kept as a script because the pilot's equivalent was run by hand and two of the three attempts
# died on shell quoting after the GPU work was already done. Every path is spelled out.
#
# The evaluation spellings come from the `random` family with --eval-seed 0, which no arm was
# trained on: the arms train on the deterministic `rooted` family. Same strings, same seed, as the
# pilot used, so stage-1 arms are measured on exactly what arms A/B/C were measured on.
#
# Writes results/smiles_aug_stage1_*.csv and leaves the pilot's own tables untouched.
#
# Usage: bash scripts/run_smiles_aug_stage1_eval.sh [SEEDS]
set -euo pipefail

SEEDS="${1:-3}"
ARMS=(smilesaug_D smilesaug_E smilesaug_G)

for tag in "${ARMS[@]}"; do
  echo "=== rescore ${tag} ($(date -Is)) ==="
  python scripts/rescore_smiles_invariance.py \
    --tag "$tag" --seeds "$SEEDS" --variants 4 --fold test \
    --policy exact --family random --eval-seed 0 \
    --ckpt-root checkpoints --out "results/qwen_smiles_invariance_${tag}.csv"
done

echo "=== integrity ($(date -Is)) ==="
python scripts/check_smiles_aug_budget.py --arms "$(IFS=,; echo "${ARMS[*]}")" --seeds "$SEEDS"

echo "=== analysis ($(date -Is)) ==="
python scripts/analyse_smiles_aug.py \
  --arms "smilesaug_A,$(IFS=,; echo "${ARMS[*]}")" \
  --prefix smiles_aug_stage1 --criteria stage1
