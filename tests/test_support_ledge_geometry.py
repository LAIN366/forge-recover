from pathlib import Path


SCENE = Path(__file__).parents[1] / "scripts/cruzr_sim/scenes/dual_arm_transport_scene.xml"


def test_support_ledge_fits_between_lip_and_gripper_mount():
    xml = SCENE.read_text(encoding="utf-8")
    assert 'pos="-0.325 0 0.117" size="0.050 0.120 0.009"' in xml
    assert 'pos="0.325 0 0.117" size="0.050 0.120 0.009"' in xml
