#!/usr/bin/env bash
set -u
export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority
cd /home/lain/robosuite_ws/dual_recovery
for seed in "$@"; do
  file="results/act_v4_batch/act_v4_seed${seed}.hdf5"
  log="results/act_v4_batch/act_v4_seed${seed}.jsonl"
  if [ -s "$file" ] && grep -q '"success": true' "$log"; then
    continue
  fi
  PYTHONPATH=.:scripts python3 scripts/dual_arm_transport_demo.py \
    --headless --simple-two-tables --policy ours --fault none \
    --seed "$seed" --scene-jitter 0.05 --timeout 30 \
    --act-record "$file" --log "$log" || exit 1
done
