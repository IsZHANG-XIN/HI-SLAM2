import unittest
import sys
import tempfile
import types
from unittest.mock import patch

import torch

from scripts.run_full_replay import (
    branch_output_name,
    history_mode_for_method,
    normalize_refinement_budgets,
    online_event_ids,
    refinement_metric_deltas,
    _run_refinement_sweep,
    _run_branch,
)


class FullReplayRunnerTests(unittest.TestCase):
    def test_refinement_budgets_are_sorted_unique_and_nonnegative(self):
        self.assertEqual(
            normalize_refinement_budgets([2000, 0, 250, 100, 250]),
            [0, 100, 250, 2000],
        )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            normalize_refinement_budgets([0, -1])

    def test_refinement_sweep_restores_online_snapshot_for_every_budget(self):
        class GaussianStub:
            get_xyz = torch.zeros((7, 3))

        class BackendStub:
            def __init__(self):
                self.gaussians = GaussianStub()
                self.state = -1
                self.restore_calls = 0
                self.refinement_calls = []

            def restore_snapshot(self, snapshot):
                self.restore_calls += 1
                self.state = snapshot["state"]

            def color_refinement(self, iteration_total):
                self.refinement_calls.append(iteration_total)
                self.state += iteration_total

        backend = BackendStub()
        seeded = []

        def evaluate(current_backend, _gtdepthdir, iteration):
            return {"mean_psnr": float(current_backend.state), "iteration": iteration}

        with patch(
            "scripts.run_full_replay._seed_everything",
            side_effect=lambda seed: seeded.append(seed),
        ), patch("scripts.run_full_replay._evaluate_keyframes", side_effect=evaluate):
            rows = _run_refinement_sweep(
                backend,
                online_snapshot={"state": 10},
                budgets=[0, 100, 250],
                refinement_seed=123,
                gtdepthdir="depths",
            )

        self.assertEqual(backend.restore_calls, 3)
        self.assertEqual(backend.refinement_calls, [100, 250])
        self.assertEqual(seeded, [123, 123, 123])
        self.assertEqual([row["metrics"]["mean_psnr"] for row in rows], [10.0, 110.0, 260.0])
        self.assertEqual([row["budget"] for row in rows], [0, 100, 250])
        self.assertEqual([row["num_gaussians"] for row in rows], [7, 7, 7])

    def test_refinement_metric_deltas_are_method_minus_baseline(self):
        results = {
            "baseline": {
                "refinement_sweep": [
                    {"budget": 0, "metrics": {"mean_psnr": 30.0, "mean_l1": 0.20}},
                    {"budget": 100, "metrics": {"mean_psnr": 31.0, "mean_l1": 0.18}},
                ]
            },
            "cover": {
                "refinement_sweep": [
                    {"budget": 0, "metrics": {"mean_psnr": 30.2, "mean_l1": 0.19}},
                    {"budget": 100, "metrics": {"mean_psnr": 31.1, "mean_l1": 0.17}},
                ]
            },
        }

        comparison = refinement_metric_deltas(results)

        self.assertEqual(comparison["budgets"], [0, 100])
        self.assertEqual(
            comparison["deltas_vs_baseline"]["cover"]["0"],
            {"mean_psnr": 0.1999999999999993, "mean_l1": -0.010000000000000009},
        )
        self.assertEqual(
            comparison["deltas_vs_baseline"]["cover"]["100"],
            {"mean_psnr": 0.10000000000000142, "mean_l1": -0.009999999999999981},
        )

    def test_refinement_metric_deltas_skip_legacy_non_sweep_results(self):
        self.assertEqual(
            refinement_metric_deltas(
                {
                    "baseline": {"post_refinement_metrics": {"mean_psnr": 31.0}},
                    "cover": {"post_refinement_metrics": {"mean_psnr": 31.1}},
                }
            ),
            {},
        )

    def test_online_event_ids_stop_at_manifest_online_end(self):
        manifest = {"event_count": 5, "online_end_event": 2}
        self.assertEqual(online_event_ids(manifest), [0, 1, 2])

    def test_online_event_ids_fallback_to_all_events_without_marker(self):
        manifest = {"event_count": 3}
        self.assertEqual(online_event_ids(manifest), [0, 1, 2])

    def test_branch_output_name_is_stable(self):
        self.assertEqual(branch_output_name("baseline"), "baseline")
        self.assertEqual(branch_output_name("rtguide"), "rtguide")

    def test_core_method_to_history_mode(self):
        self.assertEqual(history_mode_for_method("baseline"), "random")
        self.assertEqual(history_mode_for_method("rtguide"), "rtguide")
        self.assertEqual(history_mode_for_method("cover"), "cover")
        self.assertEqual(history_mode_for_method("joint"), "joint")

    def test_branch_training_applies_pool_size_without_changing_cover_modes(self):
        captured = {}

        class ReplayReader:
            def __init__(self, replay_root):
                self.manifest = {"event_count": 0}

            def iter_events(self):
                return iter(())

        def restore_rng_state(_state):
            return None

        class GaussianStub:
            get_xyz = torch.zeros((0, 3))

            def save_ply(self, path):
                return None

        class BackendStub:
            def __init__(self, config, *_args, **_kwargs):
                captured[config["Training"]["history_selection_mode"]] = config["Training"].copy()
                self.audit_log = []
                self.viewpoints = {}
                self.gaussians = GaussianStub()

            def capture_snapshot(self):
                return {"gaussians": {"parameters": {"xyz": torch.zeros((0, 3))}}}

            def save_snapshot(self, path):
                return None

            def finalize(self):
                return None

        mapping_replay = types.ModuleType("mapping_replay")
        mapping_replay.ReplayReader = ReplayReader
        mapping_replay.restore_rng_state = restore_rng_state
        gs_backend = types.ModuleType("gs_backend")
        gs_backend.GSBackEnd = BackendStub
        utils = types.ModuleType("util.utils")
        utils.load_config = lambda path: {"Training": {}}
        util = types.ModuleType("util")
        util.utils = utils
        args = types.SimpleNamespace(
            output_root=tempfile.mkdtemp(),
            seed=0,
            config="config.yaml",
            replay_root="replay",
            include_terminate_event=False,
            gtdepthdir=None,
            refinement_seed=1,
            rtguide_pool_size=37,
        )

        with patch.dict(
            sys.modules,
            {
                "mapping_replay": mapping_replay,
                "gs_backend": gs_backend,
                "util": util,
                "util.utils": utils,
            },
        ), patch("scripts.run_full_replay._seed_everything"), patch(
            "scripts.run_full_replay._evaluate_keyframes", return_value={}
        ):
            for method in ("rtguide", "cover", "joint"):
                _run_branch(args, method, {"event_count": 0}, total_keyframes=0)

        self.assertEqual(captured["rtguide"]["history_selection_mode"], "rtguide")
        self.assertEqual(captured["cover"]["history_selection_mode"], "cover")
        self.assertEqual(captured["joint"]["history_selection_mode"], "joint")
        for training in captured.values():
            self.assertEqual(training["rtguide_history_pool_size"], 37)


if __name__ == "__main__":
    unittest.main()
