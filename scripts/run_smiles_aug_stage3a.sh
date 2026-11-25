#!/usr/bin/env bash
# Stage 3 step A2: arm E2's invariance at its own epochs 1 and 2.
#
# Approved as step A of docs/smiles_aug_stage3_design_2026-11-24.md. Diagnostic only: nothing here
# can promote an arm, and the confirmation verdict in docs/smiles_aug_stage2_2026-11-24.md stands
# whatever this shows.
#
# No training. All 15 adapters already exist (seed{3..7}_ep{1,2,3}), which is what makes this
# ~1.1 GPU-h instead of a retrain.
#
# That is 15 rescores where the design costed 10, and the extra five are deliberate. Epoch 3 is the
# selected checkpoint for seeds 3, 5 and 7, and epoch 2 for seeds 4 and 6, so five of these
# checkpoints were already scored in stage 2. Re-scoring them through the new --epoch path and
# requiring the numbers to match is the strongest available check that this path loads the adapter
# it claims to; trimming them would save ~20 minutes and leave the new code unvalidated.
#
# Each rescore self-checks the reloaded adapter against that epoch's recorded canonical log-odds in
# results/jev_qlora_epochs_smilesaug_E2.csv, so a wrong adapter path fails loudly here.
#
# Usage: bash scripts/run_smiles_aug_stage3a.sh
set -euo pipefail

ARM=smilesaug_E2

for ep in 1 2 3; do
  echo "=== rescore ${ARM} epoch ${ep}, seeds 3-7 ($(date -Is)) ==="
  python scripts/rescore_smiles_invariance.py \
    --tag "$ARM" --epoch "$ep" --seed-start 3 --seeds 8 --variants 4 --fold test \
    --policy exact --family random --eval-seed 0 \
    --ckpt-root checkpoints --out "results/qwen_smiles_invariance_${ARM}_ep${ep}.csv"
done

echo "=== stage 3 step A2 done ($(date -Is)) ==="
