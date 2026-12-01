import json

import numpy as np
import pytest

from cruzr_sim.tasks.dual_arm_transport import run


@pytest.mark.parametrize("seed", [7, 8, 9])
def test_right_transport_lifts_moves_releases_and_rests_on_target(monkeypatch, tmp_path, seed):
    monkeypatch.setenv("QWEN_TASK_REPLAY_JSON", '{"target":"right"}')
    log = tmp_path / "transport.jsonl"
    assert run(
        headless=True, timeout=30, fault="none", policy="ours_llm", seed=seed,
        instruction="把箱子搬到右边桌子", log_path=log,
    )
    records = [json.loads(line) for line in log.read_text().splitlines()]
    events = {row["payload"]["name"]: row["payload"] for row in records
              if row["record_type"] == "event"}
    assert events["llm_task_graph_accepted"]["source"] == "replay"
    assert events["llm_task_graph_accepted"]["task_graph"]["goal"]["target"] == "right"
    assert events["virtual_suction_engaged"]["simulation_time"] < events["virtual_suction_released"]["simulation_time"]
    observations = [row["payload"] for row in records if row["record_type"] == "observation"]
    assert {"cooperative_lift", "cooperative_transport", "place_object", "verify_completion"} <= {row["stage"] for row in observations}
    summary = records[-1]["payload"]
    start = np.array(summary["initial_object_position"])
    finish = np.array(summary["final_object_position"])
    assert finish[1] - start[1] > 0.25
    assert max(row["object_position"][2] for row in observations) - start[2] > 0.10
    assert summary["target_supported"]
    assert not summary["virtual_suction_active"]
    assert summary["final_position_error"] < 0.03
