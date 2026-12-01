#!/usr/bin/env python3
import math

import rclpy
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path
from geometry_msgs.msg import Point
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from visualization_msgs.msg import Marker


class RobotMarkers(Node):
    def __init__(self):
        super().__init__('robot_markers')
        self.body_pub = self.create_publisher(Marker, '/robot_marker', 10)
        self.front_pub = self.create_publisher(Marker, '/robot_front_marker', 10)
        self.path_pub = self.create_publisher(Path, '/robot_actual_path', 10)
        self.create_subscription(Odometry, '/odom', self.publish_markers, 10)
        self.path = Path()
        self.path.header.frame_id = 'map'

    def marker(self, topic_id, marker_type, x, y, z, scale, color, orientation):
        marker = Marker()
        marker.header.frame_id = 'map'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'robot'
        marker.id = topic_id
        marker.type = marker_type
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = z
        marker.pose.orientation = orientation
        marker.scale.x, marker.scale.y, marker.scale.z = scale
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        return marker

    def publish_markers(self, odom):
        x = odom.pose.pose.position.x + 5.8
        y = odom.pose.pose.position.y + 26.1
        orientation = odom.pose.pose.orientation
        yaw = 2.0 * math.atan2(orientation.z, orientation.w)
        self.path.header.stamp = self.get_clock().now().to_msg()
        pose = PoseStamped()
        pose.header = self.path.header
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.orientation = orientation
        self.path.poses.append(pose)
        if len(self.path.poses) > 5000:
            self.path.poses = self.path.poses[-5000:]
        self.path_pub.publish(self.path)
        body = self.marker(
            0, Marker.LINE_STRIP, 0.0, 0.0, 0.0,
            (0.06, 0.0, 0.0), (0.1, 0.85, 0.25, 0.95), orientation,
        )
        body.pose.orientation.x = 0.0
        body.pose.orientation.y = 0.0
        body.pose.orientation.z = 0.0
        body.pose.orientation.w = 1.0
        for index in range(49):
            angle = 2.0 * math.pi * index / 48
            point = Point()
            point.x = x + 0.3 * math.cos(angle)
            point.y = y + 0.3 * math.sin(angle)
            point.z = 0.08
            body.points.append(point)
        self.body_pub.publish(body)
        self.front_pub.publish(self.marker(
            1, Marker.SPHERE,
            x + 0.35 * math.cos(yaw), y + 0.35 * math.sin(yaw), 0.14,
            (0.16, 0.16, 0.16), (0.65, 0.15, 0.95, 1.0), orientation,
        ))


def main():
    rclpy.init()
    node = RobotMarkers()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
