"""Small ROS 2 bridge used by the MuJoCo base.

The controller is intentionally not reimplemented here: Nav2 MPPI publishes
geometry_msgs/Twist on /cmd_vel, and the simulation consumes only that command.
"""
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
import math


class CmdVelBridge:
    def __init__(self):
        rclpy.init(args=None)
        self.node = rclpy.create_node('mujoco_cmd_vel_bridge')
        self.linear_x = 0.0
        self.angular_z = 0.0
        self.sub = self.node.create_subscription(
            Twist, '/cmd_vel', self._callback, 10
        )
        self.odom_pub = self.node.create_publisher(Odometry, '/odom', 10)
        self.tf = TransformBroadcaster(self.node)

    def _callback(self, msg):
        self.linear_x = float(msg.linear.x)
        self.angular_z = float(msg.angular.z)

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
        rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self):
        self.node.destroy_node()
        rclpy.shutdown()
