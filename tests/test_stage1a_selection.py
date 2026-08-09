import unittest

from scripts.run_single_frame_oracle import build_candidate_groups, run_candidate_branch


class FakeBackend:
    def __init__(self):
        self.calls = []

    def restore_snapshot(self, snapshot):
        self.calls.append(("restore", snapshot))

    def snapshot_fingerprint(self):
        return "after-restore"

    def map_views(self, viewpoint_ids, iters, audit=None):
        self.calls.append(("map", list(viewpoint_ids), iters))
        result = {
            "frame_renders": len(viewpoint_ids) * iters,
            "backward_passes": iters,
            "optimizer_steps": iters,
        }
        if audit is not None:
            audit.update(result)
        return result


class Stage1ASelectionTests(unittest.TestCase):
    def test_current_and_historical_groups_are_disjoint_and_deterministic(self):
        checkpoint = {
            "current_window": [10, 20],
            "viewpoint_ids": [10, 20, 30, 31, 40, 41, 50, 51],
        }
        current, historical = build_candidate_groups(None, checkpoint, history_count=3)
        self.assertEqual(current, [10, 20])
        self.assertEqual(historical, [30, 40, 50])
        self.assertTrue(set(current).isdisjoint(historical))

    def test_candidate_branch_uses_one_view_for_five_steps(self):
        backend = FakeBackend()
        result = run_candidate_branch(backend, {"state": 1}, 42, iters=5)
        self.assertEqual(result["frame_renders"], 5)
        self.assertEqual(result["backward_passes"], 5)
        self.assertEqual(result["optimizer_steps"], 5)
        self.assertEqual(backend.calls, [("restore", {"state": 1}), ("map", [42], 5)])


if __name__ == "__main__":
    unittest.main()
