#!/usr/bin/env bash
# Stage 2, confirmation: the one promoted arm on the five prespecified seeds.
#
# docs/smiles_aug_followup_design_2026-11-24.md section 4 names seeds 3-7 as the confirmation
# folds, and docs/smiles_aug_stage1_2026-11-24.md promoted arm E (50% canonical share) on all four
# development criteria. Nothing here chooses anything: the arm, the seeds and the criteria were all
# fixed before stage 1 ran.
#
# Written under its OWN tag, smilesaug_E2, deliberately. Resuming into smilesaug_E would append
# seeds 3-7 to the stage-1 artifacts, and the stage-1 report guard recomputes matched-epoch means
# over every seed in those files -- its numbers would silently become 8-seed means and stop
# matching the committed report. A separate tag keeps development and confirmation evidence apart,
# which is the whole point of having two stages.
#
# Usage: bash scripts/run_smiles_aug_stage2.sh
set -euo pipefail

ARM=smilesaug_E2
SEED_START=3
SEEDS=8        # exclusive upper bound, so seeds 3,4,5,6,7

echo "=== arm ${ARM}, seeds ${SEED_START}-$((SEEDS - 1)) ($(date -Is)) ==="
python scripts/run_jev_qlora.py \
  --seed-start "$SEED_START" --seeds "$SEEDS" --epochs 3 \
  --data combined --kl 0 --policy exact --select valid_auroc \
  --optim paged8bit --deterministic --resume \
  --aug-mode substitute --aug-k 4 --aug-canonical-p 0.5 \
  --tag "$ARM"

echo "=== stage 2 training done ($(date -Is)) ==="
