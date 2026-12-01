from pathlib import Path


SOURCE = Path(__file__).parents[1] / "scripts/cruzr_sim/tasks/dual_arm_transport.py"


def test_box_support_uses_gripper_top_surface_not_lower_lip():
    source = SOURCE.read_text(encoding="utf-8")
    assert "SUPPORT_TOOL_OFFSET_Z = 0.073" in source
