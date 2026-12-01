# MPPI route bridge

The controller is the open-source ROS 2 Nav2 `nav2_mppi_controller` plugin.
The simulation and the real base must expose the same interfaces:

- input: `nav_msgs/msg/Path` on `/plan`
- input: `nav_msgs/msg/Odometry` plus TF `odom -> base_link`
- output: `geometry_msgs/msg/Twist` on `/cmd_vel`

The MuJoCo base consumes only `/cmd_vel` and converts it to the two driving
wheel velocities. The four caster wheels are passive.
