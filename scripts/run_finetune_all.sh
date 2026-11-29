#!/bin/sh
# Runs all 12 fine-tunes (3 seeds x 4 folds). Safe to re-run: finished runs are skipped.
mkdir -p results/ft
for seed in 0 1 2; do
  for fold in 0 1 2 3; do
    out="results/ft/distilroberta_fold${fold}_seed${seed}.csv"
    if [ -f "$out" ]; then echo "skip $out"; continue; fi
    echo "=== fold $fold seed $seed started $(date +%H:%M)"
    if python scripts/04_finetune.py --fold "$fold" --seed "$seed" >> results/ft/train_log.txt 2>&1; then
      grep -E "held-out metrics|predicted bounce" results/ft/train_log.txt | tail -2
    else
      echo "FAILED fold $fold seed $seed - see results/ft/train_log.txt"
    fi
  done
done
echo "ALL DONE $(date +%H:%M)"
