import unittest

from plot_fsm_comparison import summarize


class FsmComparisonPlotTests(unittest.TestCase):
    def test_summary_uses_only_paired_seeds(self):
        rows = [
            {"fault": "transport_slip", "severity": "1.0", "seed": "7", "policy": "b0_fixed_fsm", "success": "false"},
            {"fault": "transport_slip", "severity": "1.0", "seed": "7", "policy": "ours", "success": "true"},
            {"fault": "transport_slip", "severity": "1.0", "seed": "17", "policy": "b0_fixed_fsm", "success": "true"},
            {"fault": "transport_slip", "severity": "1.0", "seed": "17", "policy": "ours", "success": "true"},
            {"fault": "transport_slip", "severity": "1.0", "seed": "27", "policy": "ours", "success": "true"},
        ]
        result = summarize(rows)
        self.assertEqual(len(result), 1)
        item = result[0]
        self.assertEqual(item["paired_trials"], 2)
        self.assertEqual(item["ours_only"], 1)
        self.assertEqual(item["both_success"], 1)
        self.assertEqual(item["fsm_success_rate"], 0.5)
        self.assertEqual(item["ours_success_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
