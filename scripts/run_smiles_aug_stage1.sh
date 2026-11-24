#!/usr/bin/env bash
# Stage 1 of the budget-neutral follow-up (docs/smiles_aug_followup_design_2026-11-24.md).
#
# Three arms, one code path, one parameter -- the share of training items shown in the molecule's
# canonical spelling. Every arm shows each training molecule exactly ONCE per epoch, so all three
# have the committed arm's exact item count and optimizer-step count, and the committed arm is
# therefore their already-trained matched control. There is no exposure difference to control for.
#
#   A  canonical share 100%   results/jev_qlora_tg2_smilesaug_A.csv -- ALREADY RUN, not retrained
#   E  canonical share  50%   --aug-canonical-p 0.5   the candidate configuration
#   D  canonical share ~20%   (uniform over canonical + k variants)
#   G  canonical share   0%   --aug-canonical-p 0     mechanism probe, cannot be promoted
#
# Order is deliberate: E first, because it is the arm that could be deployed, so an interruption
# leaves the most useful result rather than the least.
#
# Arms are NOT compared against the pilot's arms B or C: those multiply exposure 4.9x. The contrast
# here is each arm against arm A on the same folds, paired by seed.
#
# Usage: bash scripts/run_smiles_aug_stage1.sh [SEEDS] [K]
set -euo pipefail

SEEDS="${1:-3}"
K="${2:-4}"
COMMON=(--seeds "$SEEDS" --epochs 3 --data combined --kl 0 --policy exact
        --select valid_auroc --optim paged8bit --deterministic --resume
        --aug-mode substitute --aug-k "$K")

run () {
  local tag="$1"; shift
  echo "=== arm ${tag} ($(date -Is)) ==="
  python scripts/run_jev_qlora.py "${COMMON[@]}" --tag "$tag" "$@"
}

run smilesaug_E --aug-canonical-p 0.5
run smilesaug_D
run smilesaug_G --aug-canonical-p 0

echo "=== stage 1 arms done ($(date -Is)) ==="
