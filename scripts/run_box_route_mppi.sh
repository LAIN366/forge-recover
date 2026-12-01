#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

set +u
source /opt/ros/humble/setup.bash
set -u

export PYTHONPATH="$ROOT:$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
ROUTE="$ROOT/data/my_traj1/routes.json"
MAP="$ROOT/data/my_traj1/map.npz"
PARAMS="$ROOT/configs/navigation/nav2_mppi_controller.yaml"
LOG="$ROOT/results/box_route_mppi.jsonl"
RVIZ="${RVIZ:-1}"
HEADLESS="${HEADLESS:-0}"

for required in "$ROUTE" "$MAP" "$PARAMS"; do
  if [[ ! -f "$required" ]]; then
    echo "missing required file: $required" >&2
    exit 2
  fi
done
if ! ros2 pkg prefix nav2_mppi_controller >/dev/null 2>&1; then
  echo "missing ROS package: ros-humble-nav2-mppi-controller" >&2
  exit 3
fi

mkdir -p "$ROOT/results"
pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

ros2 run nav2_controller controller_server --ros-args \
  --params-file "$PARAMS" >"$ROOT/results/controller_server.out" 2>&1 &
pids+=("$!")

for _ in $(seq 1 60); do
  ros2 lifecycle get /controller_server >/dev/null 2>&1 && break
  sleep 0.5
done
ros2 lifecycle set /controller_server configure

python3 scripts/publish_repro_map.py "$MAP" \
  >"$ROOT/results/repro_map.out" 2>&1 &
pids+=("$!")
python3 scripts/publish_static_route.py "$ROUTE" \
  >"$ROOT/results/static_route.out" 2>&1 &
pids+=("$!")
python3 scripts/publish_robot_markers.py \
  >"$ROOT/results/robot_markers.out" 2>&1 &
pids+=("$!")

if [[ "$RVIZ" == "1" ]]; then
  rviz2 -d scripts/rviz_bag_view.rviz \
    >"$ROOT/results/rviz.out" 2>&1 &
  pids+=("$!")
fi

# Nav2 activation requires an initial odom -> base_link transform. Publish it
# only during lifecycle activation; CmdVelBridge takes over once MuJoCo starts.
ros2 run tf2_ros static_transform_publisher \
  --x -1.75 --y -0.05 --z 0 \
  --yaw 1.3987304222383437 --pitch 0 --roll 0 \
  --frame-id odom --child-frame-id base_link \
  >"$ROOT/results/bootstrap_tf.out" 2>&1 &
bootstrap_tf_pid="$!"
pids+=("$bootstrap_tf_pid")
sleep 1
ros2 lifecycle set /controller_server activate
kill "$bootstrap_tf_pid" 2>/dev/null || true
sleep 1

args=(
  scripts/dual_arm_transport_demo.py
  --policy ours
  --fault none
  --seed 7
  --timeout 600
  --route "$ROUTE"
  --mppi
  --hold-after-transport
  --instruction "双臂托起箱子并沿记录路线巡线，终点保持托举"
  --log "$LOG"
)
if [[ "$HEADLESS" == "1" ]]; then
  args+=(--headless)
fi
python3 "${args[@]}"
