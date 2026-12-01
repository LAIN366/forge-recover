import numpy as np
from cruzr_sim.tasks.dual_arm_transport import _virtual_support_pose


def test_virtual_support_pose_keeps_box_level_below_gripper_midpoint():
    position, quaternion = _virtual_support_pose(
        np.array([-1.53, 0.40, 1.19]),
        np.array([-0.97, 0.40, 1.19]),
        0.149,
        np.array([1.0, 0.0, 0.0, 0.0]),
    )
    assert np.allclose(position, [-1.25, 0.40, 1.041])
    assert np.allclose(quaternion, [1.0, 0.0, 0.0, 0.0])
