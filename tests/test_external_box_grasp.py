from pathlib import Path


SOURCE = Path(__file__).parents[1] / "scripts/cruzr_sim/tasks/dual_arm_transport.py"


def test_open_box_uses_external_support_grasp_span():
    source = SOURCE.read_text(encoding="utf-8")
    assert "else (0.40,)" in source
    assert "if workpiece is not None and object_half_length - span < FINGER_HALF_LENGTH_X:" in source
