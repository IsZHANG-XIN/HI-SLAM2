import unittest
from unittest.mock import patch

import torch

from hislam2.selection_experiment import (
    is_opacity_reset_sensitive,
    mapping_budget_for_slots,
    opacity_reset_steps,
    round_robin_slots,
    select_policy_frame_ids,
)
from scripts.run_selection_experiment import (
    _method_repeat_count,
    parse_args,
    run_policy_branch,
)


class SelectionUtilityTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"checkpoint": "20", "frame_id": "30", "group": "historical", "geometry_gain": "0.2"},
            {"checkpoint": "20", "frame_id": "10", "group": "current", "geometry_gain": "0.9"},
            {"checkpoint": "20", "frame_id": "20", "group": "current", "geometry_gain": "0.9"},
            {"checkpoint": "20", "frame_id": "40", "group": "historical", "geometry_gain": "0.1"},
        ]

    def test_topk_is_sorted_by_gain_then_frame_id(self):
        selected = select_policy_frame_ids(self.rows, 20, "oracle_topk", 2, seed=0)
        self.assertEqual(selected, [10, 20])

    def test_random_selection_is_seeded_and_respects_group(self):
        first = select_policy_frame_ids(self.rows, 20, "random3", 1, seed=7)
        second = select_policy_frame_ids(self.rows, 20, "random3", 1, seed=7)
        self.assertEqual(first, second)
        self.assertIn(first[0], (10, 20, 30, 40))

    def test_current_historical_and_mixed_policies_use_expected_groups(self):
        current = select_policy_frame_ids(self.rows, 20, "current_only", 2, seed=0)
        historical = select_policy_frame_ids(self.rows, 20, "historical_only", 2, seed=0)
        self.assertEqual(set(current), {10, 20})
        self.assertEqual(set(historical), {30, 40})
        mixed = select_policy_frame_ids(self.rows, 20, "mixed3", 3, seed=0)
        self.assertEqual(len(mixed), 3)
        self.assertEqual(sum(item in (10, 20) for item in mixed), 1)
        self.assertEqual(sum(item in (30, 40) for item in mixed), 2)

    def test_random_group_policies_use_expected_groups(self):
        current = select_policy_frame_ids(self.rows, 20, "current3", 1, seed=0)
        historical = select_policy_frame_ids(self.rows, 20, "historical3", 1, seed=0)
        self.assertIn(current[0], (10, 20))
        self.assertIn(historical[0], (30, 40))

    def test_repeat_count_covers_random_group_policies(self):
        self.assertEqual(_method_repeat_count("random3", 10), 10)
        self.assertEqual(_method_repeat_count("current3", 10), 10)
        self.assertEqual(_method_repeat_count("historical3", 10), 10)
        self.assertEqual(_method_repeat_count("mixed3", 10), 10)
        self.assertEqual(_method_repeat_count("oracle_top3", 10), 1)
        self.assertEqual(_method_repeat_count("current_all", 10), 1)

    def test_round_robin_slots_and_budget_are_exact(self):
        self.assertEqual(round_robin_slots([10, 20, 30], 8), [10, 20, 30, 10, 20, 30, 10, 20])
        self.assertEqual(mapping_budget_for_slots(13, 5), {
            "frame_renders": 65,
            "backward_passes": 5,
            "optimizer_steps": 5,
        })

    def test_opacity_reset_boundary_is_detected(self):
        self.assertEqual(opacity_reset_steps(1500, 5), [1503])
        self.assertTrue(is_opacity_reset_sensitive(1500, 5))
        self.assertFalse(is_opacity_reset_sensitive(1670, 5))


class _FakeBackend:
    def __init__(self):
        self.restores = 0
        self.calls = []

    def restore_snapshot(self, snapshot):
        self.restores += 1

    def map_views(self, viewpoint_ids, iters, audit=None):
        ids = [int(item) for item in viewpoint_ids]
        self.calls.append((ids, int(iters)))
        stats = {
            "frame_renders": len(ids) * int(iters),
            "backward_passes": int(iters),
            "optimizer_steps": int(iters),
        }
        if audit is not None:
            audit.update(stats)
        return stats


class SelectionBranchTests(unittest.TestCase):
    def test_cli_accepts_explicit_reset_exclusion(self):
        argv = [
            "run_selection_experiment.py",
            "--replay-root", "replay",
            "--stage1a-root", "stage1a",
            "--oracle-csv", "gains.csv",
            "--imagedir", "images",
            "--gtdepthdir", "depths",
            "--config", "config.yaml",
            "--output", "output",
            "--exclude-opacity-reset",
        ]
        with patch("sys.argv", argv):
            args = parse_args()
        self.assertFalse(args.include_opacity_reset)

    def test_fixed_k_branch_uses_selected_frames_and_exact_budget(self):
        backend = _FakeBackend()
        result = run_policy_branch(
            backend,
            {"iteration_count": 100},
            [10, 20, 30],
            mode="fixed_k",
            optimizer_steps=5,
            current_window=[10, 20, 30],
            method="oracle_topk",
        )
        self.assertEqual(backend.restores, 1)
        self.assertEqual(backend.calls, [([10, 20, 30], 5)])
        self.assertEqual(result["frame_renders"], 15)
        self.assertEqual(result["backward_passes"], 5)
        self.assertEqual(result["optimizer_steps"], 5)

    def test_fixed_budget_branch_uses_thirteen_slots_for_five_steps(self):
        backend = _FakeBackend()
        result = run_policy_branch(
            backend,
            {"iteration_count": 100},
            [10, 20, 30],
            mode="fixed_budget",
            optimizer_steps=5,
            current_window=[10, 20, 30],
            method="oracle_top3",
            total_renders=65,
        )
        self.assertEqual(len(backend.calls[0][0]), 13)
        self.assertEqual(backend.calls[0][1], 5)
        self.assertEqual(result["frame_renders"], 65)
        self.assertEqual(result["backward_passes"], 5)
        self.assertEqual(result["optimizer_steps"], 5)


if __name__ == "__main__":
    unittest.main()
