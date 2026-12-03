#!/usr/bin/env bash
# E7: the AWAC outer agent (dac/outer_awac.py) against B (Double DQN), with B's best settings from E3/E4:
# lr levels 3e-5/1e-4/1e-3, epsilon fixed at 0.1, 10-step targets, 11 envs x 36 rounds. Validation seeds
# 30..59 only; the test seeds 0..29 are left for the arm chosen here. Arms:
#   awac_lronly_s0, _s1  online only: the same budget and inner seeds as e3_lronly_s0 and e4_lronly_s1
#   awac_off_e3*         offline only: e3_lronly_s0's logged transitions, no run of A spent on training;
#                        temperatures 0.03, 0.1 (the default) and 0.3
#   awac_off_on_e3       e3's transitions first, then 36 online rounds: twice B's experience, so report
#                        it apart from the equal-budget comparison
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
levels=(--n-step 10 --lr-levels 3e-5,1e-4,1e-3 --epsilon-levels 0.1)
online=(--envs 11 --rounds 36 "${levels[@]}")
logged=results/outer/e3_lronly_s0/replay_buffer.npz

$PY -m dac.outer_awac train --name awac_off_e3 --rounds 0 "${levels[@]}" --offline-data $logged \
    > results/outer_awac_off_e3.stdout.txt 2>&1
for temperature in 0.03 0.3; do
  $PY -m dac.outer_awac train --name awac_off_e3_t$temperature --rounds 0 "${levels[@]}" \
      --temperature $temperature --offline-data $logged > results/outer_awac_off_e3_t$temperature.stdout.txt 2>&1
done
for seed in 0 1; do
  $PY -m dac.outer_awac train --name awac_lronly_s$seed --seed $seed "${online[@]}" \
      > results/outer_awac_lronly_s$seed.stdout.txt 2>&1 &
done
wait
$PY -m dac.outer_awac train --name awac_off_on_e3 --seed 0 "${online[@]}" --offline-data $logged \
    > results/outer_awac_off_on_e3.stdout.txt 2>&1

for name in awac_off_e3 awac_off_e3_t0.03 awac_off_e3_t0.3 awac_lronly_s0 awac_lronly_s1 awac_off_on_e3; do
  $PY -m dac.outer_awac evaluate --model results/outer/$name/model.pt --seeds 30:60 --workers 12 \
      --name val_$name | tail -n 1
done
$PY scripts/compare.py val_lr_gate val_e3_lronly_s0 val_e4_lronly_s1 val_awac_lronly_s0 val_awac_lronly_s1 \
    val_awac_lronly_s0+val_awac_lronly_s1 val_awac_off_e3 val_awac_off_on_e3
$PY scripts/compare.py val_e3_lronly_s0 val_awac_off_e3_t0.03 val_awac_off_e3 val_awac_off_e3_t0.3
