#!/usr/bin/env python3
"""Publish the compact recorded occupancy grid and map-to-odom transform."""

import argparse
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("map", type=Path)
    args = parser.parse_args()
    payload = np.load(args.map)

    rclpy.init()
    node = rclpy.create_node("forge_repro_map")
    qos = QoSProfile(depth=1)
    qos.reliability = ReliabilityPolicy.RELIABLE
    qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
    publisher = node.create_publisher(OccupancyGrid, "/map", qos)

    message = OccupancyGrid()
    message.header.frame_id = "map"
    message.info.width = int(payload["width"])
    message.info.height = int(payload["height"])
    message.info.resolution = float(payload["resolution"])
    origin = payload["origin"]
    orientation = payload["orientation"]
    message.info.origin.position.x = float(origin[0])
    message.info.origin.position.y = float(origin[1])
    message.info.origin.position.z = float(origin[2])
    message.info.origin.orientation.x = float(orientation[0])
    message.info.origin.orientation.y = float(orientation[1])
    message.info.origin.orientation.z = float(orientation[2])
    message.info.origin.orientation.w = float(orientation[3])
    message.data = payload["data"].astype(np.int8).tolist()

    transform = TransformStamped()
    transform.header.frame_id = "map"
    transform.child_frame_id = "odom"
    transform.transform.translation.x = 5.8
    transform.transform.translation.y = 26.1
    transform.transform.rotation.w = 1.0
    broadcaster = StaticTransformBroadcaster(node)

    def publish():
        stamp = node.get_clock().now().to_msg()
        message.header.stamp = stamp
        transform.header.stamp = stamp
        publisher.publish(message)
        broadcaster.sendTransform(transform)

    publish()
    node.create_timer(1.0, publish)
    print(f"published /map: {message.info.width}x{message.info.height}", flush=True)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
