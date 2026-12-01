#!/usr/bin/env python3
import json
import sys

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


def main():
    payload = json.load(open(sys.argv[1], encoding='utf-8'))
    points = payload['/path_drl'][-1]['poses']
    rclpy.init()
    node = rclpy.create_node('static_drl_route')
    qos = QoSProfile(depth=1)
    qos.reliability = ReliabilityPolicy.RELIABLE
    qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
    publisher = node.create_publisher(Path, '/path_drl', qos)
    path = Path()
    path.header.frame_id = 'map'
    path.header.stamp = node.get_clock().now().to_msg()
    for x, y in points:
        pose = PoseStamped()
        pose.header = path.header
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.orientation.w = 1.0
        path.poses.append(pose)
    publisher.publish(path)
    node.create_timer(1.0, lambda: publisher.publish(path))
    print(f'published complete /path_drl: {len(path.poses)} points', flush=True)
    rclpy.spin(node)


if __name__ == '__main__':
    main()
