#!/usr/bin/env python3
import argparse, math, time
from pathlib import Path
import numpy as np
import mujoco, mujoco_viewer, rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from nav2_msgs.action import FollowPath
from rclpy.action import ActionClient
from cruzr_sim.simulation import build_dual_arm_scene, advance_mobile_base
from cruzr_sim.control import DampedLeastSquaresIK, DynamicGripper
from cmd_vel_bridge import CmdVelBridge
from route_alignment import load_aligned_route
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--route',type=Path,default=Path('data/my_traj1/routes.json')); ap.add_argument('--start-x',type=float,default=-1.75); ap.add_argument('--start-y',type=float,default=-0.05); args=ap.parse_args()
 model,data,_,_,_,env=build_dual_arm_scene()
 left_solver=DampedLeastSquaresIK(model,side='L'); right_solver=DampedLeastSquaresIK(model,side='R')
 left_gripper=DynamicGripper(model,data,left_solver,prefix='dual_left'); right_gripper=DynamicGripper(model,data,right_solver,prefix='dual_right')
 object_body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'blue_cube'); object_joint=model.body_jntadr[object_body]; object_qadr=model.jnt_qposadr[object_joint]; object_dadr=model.jnt_dofadr[object_joint]
 q=data.qpos.copy(); dynamic_qpos=set(range(object_qadr,object_qadr+7)); dynamic_dofs=set(range(object_dadr,object_dadr+6)); dynamic_qpos.update(left_gripper.dynamic_qpos_addresses.tolist()); dynamic_qpos.update(right_gripper.dynamic_qpos_addresses.tolist()); dynamic_dofs.update(left_gripper.dynamic_dof_addresses.tolist()); dynamic_dofs.update(right_gripper.dynamic_dof_addresses.tolist()); kinematic_qpos=np.array([i for i in range(model.nq) if i not in dynamic_qpos]); kinematic_dofs=np.array([i for i in range(model.nv) if i not in dynamic_dofs])
 viewer=mujoco_viewer.MujocoViewer(model,data); base=np.array([args.start_x,args.start_y],float); route=load_aligned_route(args.route,base); bridge=CmdVelBridge(model=model,data=data,environment_geoms=env); node=bridge.node
 client=ActionClient(node,FollowPath,'/follow_path')
 while not client.wait_for_server(timeout_sec=0.2): bridge.spin_once(base[0],base[1],1.3987304222383437)
 # Keep publishing odom/TF while Nav2 finishes lifecycle activation.
 deadline = time.time() + 60.0
 while time.time() < deadline:
  bridge.spin_once(base[0],base[1],1.3987304222383437)
  if client.wait_for_server(timeout_sec=0.2):
   time.sleep(2.0)
   break
  time.sleep(0.05)
 path=PathMsg(); path.header.frame_id='odom'; path.header.stamp=node.get_clock().now().to_msg()
 for i,(x,y) in enumerate(route):
  p=PoseStamped(); p.header=path.header; p.pose.position.x=float(x); p.pose.position.y=float(y); j=min(i+1,len(route)-1); h=math.atan2(route[j,1]-y,route[j,0]-x); p.pose.orientation.z=math.sin(h/2); p.pose.orientation.w=math.cos(h/2); path.poses.append(p)
 handle = None
 while handle is None or not handle.accepted:
  bridge.spin_once(base[0],base[1],1.3987304222383437)
  f=client.send_goal_async(FollowPath.Goal(path=path,controller_id='FollowPath',goal_checker_id='goal_checker')); rclpy.spin_until_future_complete(node,f); handle=f.result()
  if handle is None or not handle.accepted: time.sleep(1.0)
 print('route-only MPPI goal accepted',flush=True); rf=handle.get_result_async(); heading=1.3987304222383437; last_wall=time.monotonic()
 try:
  while viewer.is_alive and not rf.done():
   bridge.spin_once(base[0],base[1],heading); time.sleep(0.01); now=time.monotonic(); dt=min(now-last_wall,.1); last_wall=now; vx=float(np.clip(bridge.linear_x,-.8,.8)); wz=float(np.clip(bridge.angular_z,-1,1)); dyaw=wz*dt; advance_mobile_base(model,data,q,base,delta_x=vx*dt*math.cos(heading),delta_y=vx*dt*math.sin(heading),delta_yaw=dyaw); heading+=dyaw; data.qpos[kinematic_qpos]=q[kinematic_qpos]; data.qvel[kinematic_dofs]=0.0; left_gripper.follow_wrist(); right_gripper.follow_wrist(); viewer.cam.lookat[:2]=base; mujoco.mj_step(model,data); viewer.render()
  rclpy.spin_until_future_complete(node,rf,timeout_sec=2); print('route-only MPPI finished:',rf.result().status if rf.done() else -1,'base=',base.tolist(),flush=True)
  while viewer.is_alive: viewer.render(); time.sleep(1/60)
 finally: bridge.close()
if __name__=='__main__': main()
