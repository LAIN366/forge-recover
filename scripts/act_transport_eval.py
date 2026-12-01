#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco_viewer
import numpy as np
import torch

from cruzr_sim.control import DampedLeastSquaresIK, DynamicGripper
from cruzr_sim.simulation import (
    LEFT_GRIPPER_PREFIX,
    RIGHT_GRIPPER_PREFIX,
    build_dual_arm_scene,
    mujoco_id,
)


OBSERVATION_DT = 0.25
TOOL_OBJECT_OFFSET_Z = 0.0741


def object_support_pose(left_tool, right_tool, quaternion):
    position = 0.5 * (left_tool + right_tool)
    position[2] -= TOOL_OBJECT_OFFSET_Z
    return position, quaternion


def state_vector(data, robot_qpos, left_solver, right_solver, left_gripper, right_gripper):
    return np.concatenate((
        robot_qpos[left_solver.qpos_adrs],
        robot_qpos[right_solver.qpos_adrs],
        data.qpos[left_gripper.dynamic_qpos_addresses],
        data.qpos[right_gripper.dynamic_qpos_addresses],
    )).astype(np.float32)


def run_episode(policy, stats, seed, show=False, max_steps=147):
    model, data, object_geom, _, _, _ = build_dual_arm_scene(simple_two_tables=True)
    object_body = mujoco_id(model, mujoco.mjtObj.mjOBJ_BODY, "blue_cube")
    object_geom_ids = [
        geom_id for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == object_body
        and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) != "blue_cube_ballast"
    ]
    object_joint = model.body_jntadr[object_body]
    object_qadr = model.jnt_qposadr[object_joint]
    object_dadr = model.jnt_dofadr[object_joint]
    rng = np.random.default_rng(seed)
    data.qpos[object_qadr:object_qadr + 2] += rng.uniform(-0.05, 0.05, size=2)
    mujoco.mj_forward(model, data)
    for _ in range(100):
        mujoco.mj_step(model, data)

    source_geom = mujoco_id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_table_top")
    target_geom = mujoco_id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_table_top")
    initial_position = data.xpos[object_body].copy()
    target_position = initial_position.copy()
    target_position[:2] = data.geom_xpos[target_geom, :2]
    target_position[2] += (
        data.geom_xpos[target_geom, 2] + model.geom_size[target_geom, 2]
        - data.geom_xpos[source_geom, 2] - model.geom_size[source_geom, 2]
    )

    left_solver = DampedLeastSquaresIK(model, side="L")
    right_solver = DampedLeastSquaresIK(model, side="R")
    left_gripper = DynamicGripper(model, data, left_solver, prefix=LEFT_GRIPPER_PREFIX)
    right_gripper = DynamicGripper(model, data, right_solver, prefix=RIGHT_GRIPPER_PREFIX)
    left_gripper.enable_cube_contacts(object_geom, True)
    right_gripper.enable_cube_contacts(object_geom, True)
    robot_qpos = data.qpos.copy()
    renderer = mujoco.Renderer(model, height=120, width=160)
    viewer = None if not show else mujoco_viewer.MujocoViewer(model, data)
    if viewer is not None:
        viewer.cam.lookat[:] = [-1.25, 0.35, 0.90]
        viewer.cam.distance = 4.2
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -18

    carrying = False
    released = False
    contact_steps = 0
    object_quaternion = data.qpos[object_qadr + 3:object_qadr + 7].copy()
    prediction = None
    physics_per_action = max(1, round(OBSERVATION_DT / model.opt.timestep))
    qpos_mean, qpos_std = stats["qpos_mean"], stats["qpos_std"]
    action_mean, action_std = stats["action_mean"], stats["action_std"]

    for step in range(max_steps):
        if prediction is None or step % prediction.shape[0] == 0:
            renderer.update_scene(data)
            image = renderer.render().copy()
            state = state_vector(
                data, robot_qpos, left_solver, right_solver, left_gripper, right_gripper
            )
            qpos = torch.from_numpy((state - qpos_mean) / qpos_std).unsqueeze(0)
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0)[None, None]
            with torch.inference_mode():
                normalized_actions = policy(qpos, image_tensor)[0].cpu().numpy()
            prediction = normalized_actions * action_std + action_mean

        action = prediction[step % prediction.shape[0]]
        arm_target = robot_qpos.copy()
        arm_target[left_solver.qpos_adrs] = action[:7]
        arm_target[right_solver.qpos_adrs] = action[7:14]
        left_solver._clip_joint_limits(arm_target)
        right_solver._clip_joint_limits(arm_target)
        arm_start = robot_qpos.copy()
        data.ctrl[left_gripper.left_actuator] = float(action[21])
        data.ctrl[left_gripper.right_actuator] = float(action[22])
        data.ctrl[right_gripper.left_actuator] = float(action[30])
        data.ctrl[right_gripper.right_actuator] = float(action[31])

        for substep in range(1, physics_per_action + 1):
            alpha = substep / physics_per_action
            robot_qpos[left_solver.qpos_adrs] = (
                arm_start[left_solver.qpos_adrs]
                + alpha * (arm_target[left_solver.qpos_adrs] - arm_start[left_solver.qpos_adrs])
            )
            robot_qpos[right_solver.qpos_adrs] = (
                arm_start[right_solver.qpos_adrs]
                + alpha * (arm_target[right_solver.qpos_adrs] - arm_start[right_solver.qpos_adrs])
            )
            data.qpos[left_solver.qpos_adrs] = robot_qpos[left_solver.qpos_adrs]
            data.qpos[right_solver.qpos_adrs] = robot_qpos[right_solver.qpos_adrs]
            data.qvel[left_solver.dof_adrs] = 0.0
            data.qvel[right_solver.dof_adrs] = 0.0
            left_gripper.follow_wrist(object_quaternion)
            right_gripper.follow_wrist(object_quaternion)
            mujoco.mj_step(model, data)

            if carrying:
                position, quaternion = object_support_pose(
                    left_solver.tool_position(data), right_solver.tool_position(data), object_quaternion
                )
                data.qpos[object_qadr:object_qadr + 3] = position
                data.qpos[object_qadr + 3:object_qadr + 7] = quaternion
                data.qvel[object_dadr:object_dadr + 6] = 0.0
                mujoco.mj_forward(model, data)
            if viewer is not None and substep % max(1, physics_per_action // 8) == 0:
                viewer.render()

        left_contact = any(left_gripper.contact_flags(object_geom_ids))
        right_contact = any(right_gripper.contact_flags(object_geom_ids))
        contact_steps = contact_steps + 1 if left_contact and right_contact else 0
        if not carrying and contact_steps >= 2:
            carrying = True
        left_open = action[21] > 0.012 and action[22] < -0.012
        right_open = action[30] > 0.012 and action[31] < -0.012
        near_target = np.linalg.norm(data.xpos[object_body, :2] - target_position[:2]) < 0.15
        if carrying and near_target and left_open and right_open:
            carrying = False
            released = True

    for _ in range(round(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if viewer is not None:
            viewer.render()
    final_position = data.xpos[object_body].copy()
    position_error = float(np.linalg.norm(final_position - target_position))
    supported = any(
        (contact.geom1 == target_geom and contact.geom2 in object_geom_ids)
        or (contact.geom2 == target_geom and contact.geom1 in object_geom_ids)
        for contact in data.contact
    )
    success = bool(released and supported and position_error < 0.08)
    renderer.close()
    if viewer is not None:
        viewer.close()
    return {
        "seed": seed,
        "success": success,
        "released": released,
        "supported": supported,
        "position_error": position_error,
        "initial_position": initial_position.tolist(),
        "target_position": target_position.tolist(),
        "final_position": final_position.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(51, 61)))
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    policy = torch.jit.load(str(args.model), map_location="cpu").eval()
    stats = dict(np.load(args.stats))
    results = [run_episode(policy, stats, seed, show=args.show) for seed in args.seeds]
    summary = {
        "successes": sum(item["success"] for item in results),
        "episodes": len(results),
        "success_rate": sum(item["success"] for item in results) / len(results),
        "results": results,
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
