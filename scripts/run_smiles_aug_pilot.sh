#!/usr/bin/env bash
# Three-seed pilot for the SMILES-augmentation experiment.
#
# The three arms differ in exactly one flag. Everything else -- dataset, label policy, splits,
# epoch budget, selection rule, LoRA configuration, optimizer, determinism -- is spelled out
# identically on each line below rather than defaulted, so that a reader can see the arms are
# matched instead of taking it on trust.
#
#   A  canonical          --aug-mode (absent)   the committed configuration, retrained
#   B  repeat             --aug-mode repeat     matched compute: same molecule, same spelling, n times
#   C  variant            --aug-mode variant    the intervention: same molecule, n spellings
#
# B and C are matched per molecule, not merely in total: build_arm_items repeats a molecule exactly
# as many times as it has distinct re-spellings, so a molecule too small to yield k of them is
# repeated less often too.
#
# Arm A doubles as the reproducibility check. Its configuration is the committed primary arm
# (paper 5.23, results/jev_qlora_tg2_tg2v2_det20.csv), so its seeds 0-2 must reproduce that file's
# rows; scripts/check_smiles_aug_arms.py asserts it. If they do not, the train_epoch change made
# for this experiment altered the committed behaviour and nothing else here is trustworthy.
#
# Usage: bash scripts/run_smiles_aug_pilot.sh [SEEDS] [K]
set -euo pipefail

SEEDS="${1:-3}"
K="${2:-4}"
COMMON=(--seeds "$SEEDS" --epochs 3 --data combined --kl 0 --policy exact
        --select valid_auroc --optim paged8bit --deterministic --resume)

run () {
  local tag="$1"; shift
  echo "=== arm ${tag} ($(date -Is)) ==="
  python scripts/run_jev_qlora.py "${COMMON[@]}" --tag "$tag" "$@"
}

run smilesaug_A
run smilesaug_B --aug-mode repeat   --aug-k "$K"
run smilesaug_C --aug-mode variant  --aug-k "$K"

echo "=== all arms done ($(date -Is)) ==="
