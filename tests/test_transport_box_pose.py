from pathlib import Path


SOURCE = Path(__file__).parents[1] / "scripts/cruzr_sim/tasks/dual_arm_transport.py"


def test_fixed_box_demo_uses_scene_pose_for_grasp_geometry():
    source = SOURCE.read_text(encoding="utf-8")
    assert "perceived_center = data.xpos[object_body].copy()" in source
    assert "initial_object_rotation = data.xmat[object_body].reshape(3, 3).copy()" in source
