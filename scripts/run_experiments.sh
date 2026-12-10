#!/usr/bin/env bash
# Reproduce the README results: a baseline and a tuned model on 5,000
# training images, then the tuned recipe on the full 54,000-image training split.
set -euo pipefail
python -m modcnn.train --out runs/baseline_5k --train-limit 5000 --epochs 20 \
    --no-augment --dropout 0 --label-smoothing 0 --weight-decay 0 --patience 20
python -m modcnn.train --out runs/tuned_5k --train-limit 5000 --epochs 20 --patience 20
python -m modcnn.train --out runs/tuned_full --epochs 15 --patience 15
