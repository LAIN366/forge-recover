#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import time

import mujoco
import mujoco_viewer
import numpy as np

from cruzr_sim.simulation import build_dual_arm_scene, advance_mobile_base


def normalized_route(path, start, span=2.0, samples=80):
    raw = np.asarray(json.loads(Path(path).read_text())['/path_drl'][-1]['poses'], dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-4]
    raw = raw[keep]
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    query = np.linspace(0.0, distance[-1], samples)
    route = np.column_stack([np.interp(query, distance, raw[:, i]) for i in range(2)])
    route -= route[0]
    end = route[-1]
    yaw = -np.arctan2(end[1], end[0])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    route = route @ rotation.T
    route *= span / max(np.ptp(route[:, 0]), np.ptp(route[:, 1]), 1e-6)
    return route + np.asarray(start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--route', type=Path, default=Path('data/my_traj1/routes.json'))
    parser.add_argument('--span', type=float, default=2.0)
    parser.add_argument('--speed', type=float, default=0.22)
    args = parser.parse_args()
    model, data, *_ = build_dual_arm_scene()
    robot_qpos = data.qpos.copy()
    base_xy = np.array([-1.75, -0.05], dtype=float)
    route = normalized_route(args.route, base_xy, args.span)
    viewer = mujoco_viewer.MujocoViewer(model, data)
    heading = 0.0
    index = 1
    while viewer.is_alive and index < len(route):
        vector = route[index] - base_xy
        distance = np.linalg.norm(vector)
        if distance < 0.04:
            index += 1
            continue
        desired = np.arctan2(vector[1], vector[0])
        error = (desired - heading + np.pi) % (2 * np.pi) - np.pi
        yaw_step = np.clip(error, -0.02, 0.02)
        if abs(error) > 0.03:
            advance_mobile_base(model, data, robot_qpos, base_xy, delta_yaw=yaw_step)
            heading += yaw_step
        else:
            step = min(args.speed * 80.0 * model.opt.timestep, distance)
            advance_mobile_base(model, data, robot_qpos, base_xy,
                                delta_x=step * np.cos(heading),
                                delta_y=step * np.sin(heading))
        mujoco.mj_step(model, data)
        viewer.render()
    print(f'route complete: {index}/{len(route)}, base={base_xy.tolist()}')
    while viewer.is_alive:
        viewer.render()
        time.sleep(1 / 60)


if __name__ == '__main__':
    main()
