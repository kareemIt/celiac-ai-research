#!/usr/bin/env bash
# Stage 3 step B: the canonical control's own epoch curve on seeds 3-7.
#
# Approved as step B of docs/smiles_aug_stage3_design_2026-11-24.md. Diagnostic only: nothing here
# can promote an arm, and stage 2's confirmation verdict stands whatever this shows.
#
# The question step A left: arm E2 trades invariance for canonical accuracy across its epochs, but
# nobody has seen whether the CANONICAL arm does the same. If early checkpoints are simply more
# invariant whatever they were trained on, the augmentation buys nothing and the effect is an
# artefact of checkpoint age. Only a control curve separates those, and the control kept no
# intermediate adapters, so this is the one thing in stage 3 that cannot be bought by rescoring.
#
# `aug_mode` is deliberately UNSET, not `substitute --aug-canonical-p 1.0`. The unaugmented path is
# what canonical share 100% means, and it is the configuration that reproduces tg2v2_det20 to
# 0.000000 on seeds 0-2 (results/jev_qlora_preds_smilesaug_A.csv, trained with aug_mode null).
# Substitute mode at p = 1.0 has never been checked against det20 and consumes a different number of
# RNG draws, so it could diverge -- which would destroy the integrity gate below.
#
# INTEGRITY GATE, checked by scripts/check_stage3b_gate.py before any invariance is scored: this run
# must reproduce det20's seeds 3-7 -- the same selected epochs (1,2,2,2,1) and matching predictions.
# If it does not, it is not a valid stand-in for the committed control and step B is abandoned
# rather than reinterpreted.
#
# Usage: bash scripts/run_smiles_aug_stage3b.sh
set -euo pipefail

ARM=smilesaug_A2
SEED_START=3
SEEDS=8        # exclusive, so seeds 3,4,5,6,7

echo "=== arm ${ARM} (canonical, unaugmented), seeds ${SEED_START}-$((SEEDS - 1)) ($(date -Is)) ==="
python scripts/run_jev_qlora.py \
  --seed-start "$SEED_START" --seeds "$SEEDS" --epochs 3 \
  --data combined --kl 0 --policy exact --select valid_auroc \
  --optim paged8bit --deterministic --resume \
  --tag "$ARM"

echo "=== stage 3 step B training done ($(date -Is)) ==="
