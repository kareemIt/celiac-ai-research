#!/usr/bin/env bash
# Evaluation half of stage 2: score the confirmation arm and its control, check, confirm.
#
# The control costs no training. Arm A on seeds 3-7 is the committed det20 run, whose adapters all
# exist on disk and whose seed-0-2 predictions arm A reproduced bit-for-bit during stage 1, so the
# control is scored by inference from tg2v2_det20 rather than retrained. That is what makes stage 2
# cost ~1.6 GPU-hours instead of ~3.
#
# Both arms are scored on the SAME held-out spellings stage 1 used: the `random` family with
# --eval-seed 0, which no arm was ever trained on (training uses the deterministic `rooted` family).
#
# Writes results/smiles_aug_stage2_*.csv. Touches no stage-1 or pilot table.
#
# Usage: bash scripts/run_smiles_aug_stage2_eval.sh
set -euo pipefail

ARM=smilesaug_E2
CONTROL=tg2v2_det20
SEED_START=3
SEEDS=8

for tag in "$ARM" "$CONTROL"; do
  echo "=== rescore ${tag}, seeds ${SEED_START}-$((SEEDS - 1)) ($(date -Is)) ==="
  python scripts/rescore_smiles_invariance.py \
    --tag "$tag" --seed-start "$SEED_START" --seeds "$SEEDS" --variants 4 --fold test \
    --policy exact --family random --eval-seed 0 \
    --ckpt-root checkpoints --out "results/qwen_smiles_invariance_${tag}.csv"
done

echo "=== integrity ($(date -Is)) ==="
python scripts/check_smiles_aug_budget.py \
  --arms "$ARM" --seeds "$SEEDS" --control "$CONTROL"

echo "=== confirmation ($(date -Is)) ==="
python scripts/analyse_smiles_aug.py \
  --arms "${CONTROL},${ARM}" \
  --prefix smiles_aug_stage2 --criteria stage2 --control "$CONTROL"
