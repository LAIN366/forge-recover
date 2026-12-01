#!/usr/bin/env python3
"""Send the recorded /path_drl to the official Nav2 MPPI controller."""
import argparse
from pathlib import Path
import math
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from nav2_msgs.action import FollowPath
from rclpy.action import ActionClient

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route", type=Path)
    parser.add_argument("--start-x", type=float, default=-1.75)
    parser.add_argument("--start-y", type=float, default=-0.05)
    parser.add_argument("--goal-x", type=float, required=True)
    parser.add_argument("--goal-y", type=float, required=True)
    args = parser.parse_args()
    from route_alignment import load_aligned_route
    poses = load_aligned_route(
        args.route,
        [args.start_x, args.start_y],
        [args.goal_x, args.goal_y],
    )
    rclpy.init()
    node = rclpy.create_node("rosbag_follow_path_client")
    client = ActionClient(node, FollowPath, "/follow_path")
    if not client.wait_for_server(timeout_sec=15.0):
        raise RuntimeError("Nav2 /follow_path action is not available")
    path = PathMsg()
    path.header.frame_id = "odom"
    path.header.stamp = node.get_clock().now().to_msg()
    for index, (x, y) in enumerate(poses):
        pose = PoseStamped()
        pose.header = path.header
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        next_index = min(index + 1, len(poses) - 1)
        heading = math.atan2(poses[next_index, 1] - y, poses[next_index, 0] - x)
        pose.pose.orientation.z = math.sin(heading / 2.0)
        pose.pose.orientation.w = math.cos(heading / 2.0)
        path.poses.append(pose)
    goal = FollowPath.Goal(path=path, controller_id="FollowPath",
                           goal_checker_id="goal_checker")
    future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, future)
    handle = future.result()
    if handle is None or not handle.accepted:
        raise RuntimeError("Nav2 rejected FollowPath goal")
    print("MPPI FollowPath goal accepted")
    result = handle.get_result_async()
    rclpy.spin_until_future_complete(node, result)
    print(f"MPPI FollowPath finished: {result.result().status}")
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
