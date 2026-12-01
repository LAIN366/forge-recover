"""Small ROS 2 bridge used by the MuJoCo base.

The controller is intentionally not reimplemented here: Nav2 MPPI publishes
geometry_msgs/Twist on /cmd_vel, and the simulation consumes only that command.
"""
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster
import math
import time

import mujoco
import numpy as np


class CmdVelBridge:
    def __init__(self, model=None, data=None, environment_geoms=()):
        rclpy.init(args=None)
        self.node = rclpy.create_node('mujoco_cmd_vel_bridge')
        self.linear_x = 0.0
        self.angular_z = 0.0
        self.sub = self.node.create_subscription(
            Twist, '/cmd_vel', self._callback, 10
        )
        self.odom_pub = self.node.create_publisher(Odometry, '/odom', 10)
        self.scan_pub = self.node.create_publisher(LaserScan, '/scan', 10)
        self.tf = TransformBroadcaster(self.node)
        self.model = model
        self.data = data
        self.environment_geoms = tuple(int(item) for item in environment_geoms)
        self.scan_angles = np.linspace(-math.pi, math.pi, 61)
        # MuJoCo ray masks select geom groups by bit. Put only environment
        # geometry in group 1; robot meshes stay in group 0 so the scanner
        # cannot report the robot itself as an obstacle.
        self.scan_group = np.zeros(6, dtype=np.uint8)
        self.scan_group[1] = 1
        self._last_scan_wall = 0.0
        if self.model is not None:
            self.model.geom_group[:] = 0
            self.model.geom_group[list(self.environment_geoms)] = 1

    def _callback(self, msg):
        # MuJoCo base +X is opposite to ROS base_link forward.
        self.linear_x = float(msg.linear.x)
        self.angular_z = float(msg.angular.z)

    def _publish_scan(self, x, y, yaw):
        now = time.monotonic()
        if now - self._last_scan_wall < 0.2:
            return
        self._last_scan_wall = now
        scan = LaserScan()
        scan.header.stamp = self.node.get_clock().now().to_msg()
        scan.header.frame_id = 'base_link'
        scan.angle_min = float(self.scan_angles[0])
        scan.angle_max = float(self.scan_angles[-1])
        scan.angle_increment = float(self.scan_angles[1] - self.scan_angles[0])
        scan.range_min = 0.05
        scan.range_max = 6.0
        ranges = np.full(self.scan_angles.shape, scan.range_max, dtype=float)
        if self.model is not None and self.data is not None and self.environment_geoms:
            for index, angle in enumerate(self.scan_angles):
                world_angle = float(yaw) + float(angle)
                direction = np.array([
                    math.cos(world_angle), math.sin(world_angle), 0.0
                ])
                # The base lidar is mounted below the tabletop. A high ray
                # would incorrectly mark the tabletop as a wall in front of
                # the mobile base, even though the lifted box is handled by
                # the arms above it.
                for height in (0.25,):
                    point = np.array([float(x), float(y), height])
                    geom_id = np.full(1, -1, dtype=np.int32)
                    distance = mujoco.mj_ray(
                        self.model, self.data, point, direction,
                        self.scan_group, True, -1, geom_id,
                    )
                    if distance >= 0.0:
                        ranges[index] = min(ranges[index], float(distance))
        scan.ranges = ranges.tolist()
        scan.intensities = [0.0] * len(scan.ranges)
        self.scan_pub.publish(scan)

    def spin_once(self, x=None, y=None, yaw=None):
        if x is not None:
            stamp = self.node.get_clock().now().to_msg()
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = 'odom'
            odom.child_frame_id = 'base_link'
            odom.pose.pose.position.x = float(x)
            odom.pose.pose.position.y = float(y)
            odom.pose.pose.orientation.z = math.sin(float(yaw) / 2.0)
            odom.pose.pose.orientation.w = math.cos(float(yaw) / 2.0)
            odom.twist.twist.linear.x = self.linear_x
            odom.twist.twist.angular.z = self.angular_z
            self.odom_pub.publish(odom)
            transform = TransformStamped()
            transform.header = odom.header
            transform.child_frame_id = 'base_link'
            transform.transform.translation.x = float(x)
            transform.transform.translation.y = float(y)
            transform.transform.rotation = odom.pose.pose.orientation
            self.tf.sendTransform(transform)
            self._publish_scan(x, y, yaw)
        rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self):
        self.node.destroy_node()
        rclpy.shutdown()
