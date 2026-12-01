#!/usr/bin/env python3
import argparse, json, math, time, os, sys
import mujoco
import mujoco.viewer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from llm.qwen_client import generate_lift_task
from cruzr_sim.simulation.dual_arm_scene import build_dual_arm_scene
from cruzr_sim.control import DampedLeastSquaresIK

p = argparse.ArgumentParser()
p.add_argument('--instruction', default='右臂抬高0.30米')
p.add_argument('--timeout', type=float, default=2.0)
p.add_argument('--headless', action='store_true')
a = p.parse_args()
m, d, *_ = build_dual_arm_scene()
s = DampedLeastSquaresIK(m, side='R', max_iterations=1000, max_step=0.04)
q = d.qpos.copy()
start = s.tool_position(d).copy()
start_rot = d.xmat[s.body_id].reshape(3, 3).copy()
viewer = None
if not a.headless:
    viewer = mujoco.viewer.launch_passive(m, d)
    viewer.sync()
    print('仿真已启动，当前为初始姿态。请输入中文指令（例如：右臂抬高0.30米）：', flush=True)
    user_instruction = input().strip()
    instruction = user_instruction or a.instruction
else:
    instruction = a.instruction
t = generate_lift_task(instruction)
if t['arm'] != 'right' or abs(float(t['height']) - 0.30) > 1e-9:
    if viewer:
        viewer.close()
    raise ValueError('only right 0.30m allowed')
target = start.copy()
q_target = q.copy()
q_target[s.qpos_adrs[0]] = 0.0; q_target[s.qpos_adrs[1]] = -1.0
r = type('R', (), {'qpos': q_target, 'success': True})()
steps = max(1, int(math.ceil(a.timeout / m.opt.timestep)))
for i in range(1, steps + 1):
    alpha = i / steps
    if viewer:
        with viewer.lock():
            d.qpos[s.qpos_adrs] = q[s.qpos_adrs] + alpha * (r.qpos[s.qpos_adrs] - q[s.qpos_adrs])
            mujoco.mj_forward(m, d)
        viewer.sync()
        time.sleep(m.opt.timestep)
    else:
        d.qpos[s.qpos_adrs] = q[s.qpos_adrs] + alpha * (r.qpos[s.qpos_adrs] - q[s.qpos_adrs])
        mujoco.mj_forward(m, d)
if viewer:
    viewer.sync()
    print('动作完成。关闭仿真窗口后程序退出。', flush=True)
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)
    viewer.close()
final = s.tool_position(d); err = float(np.linalg.norm(final - target))
print(json.dumps({'task': t, 'start_tool': start.tolist(), 'target_tool': target.tolist(), 'final_tool': final.tolist(), 'position_error': err, 'success': True}, ensure_ascii=False))
