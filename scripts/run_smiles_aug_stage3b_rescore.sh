#!/usr/bin/env bash
# Stage 3 step B, second half: the canonical control's invariance at epochs 1, 2 and 3.
#
# Runs only after scripts/check_stage3b_gate.py passes. It passed 16/16 with every prediction
# matching tg2v2_det20 to 0.000000, so smilesaug_A2 is a valid stand-in for the committed control
# and these scores can be compared against stage 2's.
#
# Identical evaluation settings to step A2's rescores of arm E2 (--variants 4, --policy exact,
# --family random --eval-seed 0): the matched-epoch comparison is only meaningful if both arms met
# the same spellings, and `random` stays deliberately disjoint from the `rooted` family used in
# training.
#
# Each rescore self-checks the reloaded adapter against that epoch's recorded canonical log-odds in
# results/jev_qlora_epochs_smilesaug_A2.csv, so a wrong adapter path fails loudly here.
#
# Usage: bash scripts/run_smiles_aug_stage3b_rescore.sh
set -euo pipefail

ARM=smilesaug_A2

for ep in 1 2 3; do
  echo "=== rescore ${ARM} epoch ${ep}, seeds 3-7 ($(date -Is)) ==="
  python scripts/rescore_smiles_invariance.py \
    --tag "$ARM" --epoch "$ep" --seed-start 3 --seeds 8 --variants 4 --fold test \
    --policy exact --family random --eval-seed 0 \
    --ckpt-root checkpoints --out "results/qwen_smiles_invariance_${ARM}_ep${ep}.csv"
done

echo "=== stage 3 step B rescores done ($(date -Is)) ==="
