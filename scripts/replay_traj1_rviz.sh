#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
set -u
BAG="$ROOT/data/my_traj1"
if [[ ! -f "$BAG/metadata.yaml" || ! -f "$BAG/my_traj1_0.db3" ]]; then
  echo "missing bag: $BAG" >&2
  exit 2
fi
rviz2 -d "$ROOT/scripts/rviz_bag_view.rviz" &
RVIZ_PID=$!
trap 'kill "$RVIZ_PID" 2>/dev/null || true' EXIT
sleep 2
ros2 bag play "$BAG" --loop --rate 20.0 --topics /map
