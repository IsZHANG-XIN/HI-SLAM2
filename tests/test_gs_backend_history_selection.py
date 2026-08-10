"""CPU-only characterization tests for GSBackEnd history-selection routing."""

import csv
import importlib
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


def _install_backend_import_stubs():
    root = Path(__file__).resolve().parents[1] / "hislam2"
    sys.path.insert(0, str(root))

    def install(name, **values):
        module = types.ModuleType(name)
        for key, value in values.items():
            setattr(module, key, value)
        sys.modules[name] = module

    install("lietorch", SE3=object, SO3=object)
    install("util")
    install("util.utils", Log=lambda *args, **kwargs: None, clone_obj=lambda value: value)
    install("gaussian")
    install("gaussian.renderer", render=lambda *args, **kwargs: {})
    install("gaussian.utils")
    install("gaussian.utils.loss_utils", l1_loss=lambda *args: 0, ssim=lambda *args: 0)
    install("gaussian.scene")
    install("gaussian.scene.gaussian_model", GaussianModel=object)
    install("gaussian.utils.graphics_utils", getProjectionMatrix2=lambda **kwargs: None)
    install(
        "gaussian.utils.slam_utils",
        update_pose=lambda *args: None,
        to_se3_vec=lambda *args: None,
        get_loss_normal=lambda *args: 0,
        get_loss_mapping_rgbd=lambda *args: 0,
    )
    install("gaussian.utils.camera_utils", Camera=object)
    install(
        "gaussian.utils.eval_utils",
        eval_rendering=lambda *args: None,
        eval_rendering_kf=lambda *args: None,
    )
    install("gaussian.gui")
    install("gaussian.gui.gui_utils")
    install("gaussian.gui.slam_gui")
    install(
        "mapping_replay",
        canonical_state_fingerprint=lambda *args: None,
        capture_rng_state=lambda *args: None,
        mapping_iteration_budget=lambda *args: 0,
        restore_rng_state=lambda *args: None,
    )
    sys.modules["cover_selector"] = importlib.import_module("hislam2.cover_selector")
    sys.modules["rtguide_selector"] = importlib.import_module("hislam2.rtguide_selector")


_install_backend_import_stubs()
backend_module = importlib.import_module("gs_backend")
GSBackEnd = backend_module.GSBackEnd


class _FakeGaussians:
    def __init__(self):
        self.get_xyz = torch.zeros((3, 3))
        self.begin_calls = 0
        self.finish_calls = 0
        self.gaussian_uncertainty = torch.tensor([1.0, 2.0, 3.0])
        self.uncertainty_valid = torch.ones(3, dtype=torch.bool)

    def begin_uncertainty_accumulation(self):
        self.begin_calls += 1

    def finish_uncertainty_accumulation(self):
        self.finish_calls += 1


class _FakeState:
    def __init__(self, candidate_count=4):
        self.candidates = [object()] * candidate_count
        self.scoring_time_seconds = 0.0


class _Score:
    def __init__(self, frame_id, joint_score=1.0):
        self.frame_id = frame_id
        self.cover_score = 2.0
        self.rtguide_score = 3.0
        self.joint_score = joint_score
        self.mean_novelty = 4.0
        self.num_visible = 5
        self.num_without_local_reference = 1
        self.num_joint_valid = 2


def _backend(mode, save_dir):
    backend = object.__new__(GSBackEnd)
    backend.gaussians = _FakeGaussians()
    backend.viewpoints = {frame_id: object() for frame_id in (1, 2, 3, 4, 5, 6)}
    backend.history_selection_mode = mode
    backend.track_gaussian_uncertainty = mode in {"rtguide", "joint"}
    backend.history_selection_map_event = 0
    backend.rtguide_map_event = 0
    backend.save_dir = save_dir
    backend.iteration_count = 0
    backend.rtguide_fixed_top_k = 0
    backend.rtguide_include_current_window = False
    backend.rtguide_shadow_only = False
    backend.rtguide_mode = "history_only"
    backend.rtguide_alpha = 0.5
    backend.rtguide_lambda_low = 1.0
    backend.rtguide_min_valid_gaussians = 1
    backend.rtguide_start_ratio = 0.0
    backend.rtguide_total_keyframes = 0
    backend._rtguide_phase_active = lambda: True
    backend.mapped_view_lists = []

    def map_views(view_ids, iters, audit=None):
        backend.mapped_view_lists.append(list(view_ids))
        backend.iteration_count += iters
        if audit is not None:
            audit.update(frame_renders=1, backward_passes=1, optimizer_steps=1)

    backend.map_views = map_views
    return backend


def _csv_rows(directory, name):
    with open(Path(directory) / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class GSBackEndHistorySelectionTests(unittest.TestCase):
    def test_random_route_skips_selector_and_preserves_baseline_map_view_list(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = _backend("random", directory)
            history = [3, 4, 5, 6]
            torch.manual_seed(17)
            expected_history = [
                history[index] for index in torch.randperm(len(history))[:2].tolist()
            ]
            expected_rng_state = torch.get_rng_state()

            torch.manual_seed(17)
            with patch.object(
                backend_module,
                "select_marginal_history_pair",
                side_effect=AssertionError("random mode must not score COVER candidates"),
            ):
                backend._build_coverage_map_state = lambda *args: (_ for _ in ()).throw(
                    AssertionError("random mode must not build COVER state")
                )
                backend.map([1, 2], iters=1)

            self.assertEqual(backend.mapped_view_lists, [[1, 2] + expected_history])
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng_state))

    def test_cover_and_joint_build_one_state_and_route_sequential_pairs(self):
        for mode in ("cover", "joint"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                backend = _backend(mode, directory)
                state = _FakeState()
                build_calls = []
                pairs = iter([[_Score(3), _Score(4)], [_Score(5), _Score(6)]])

                def build(current_window, history_ids, received_mode):
                    build_calls.append((list(current_window), list(history_ids), received_mode))
                    return state, "", 0.0

                backend._build_coverage_map_state = build
                with patch.object(
                    backend_module, "select_marginal_history_pair", side_effect=lambda received_state, mode: next(pairs)
                ) as select:
                    backend.map([1, 2], iters=2)

                self.assertEqual(build_calls, [([1, 2], [3, 4, 5, 6], mode)])
                self.assertEqual(backend.mapped_view_lists, [[1, 2, 3, 4], [1, 2, 5, 6]])
                self.assertEqual(select.call_count, 2)
                self.assertTrue(all(call.args[0] is state for call in select.call_args_list))
                if mode == "joint":
                    self.assertEqual(backend.gaussians.begin_calls, 1)
                    self.assertEqual(backend.gaussians.finish_calls, 1)

    def test_fallback_draw_is_once_before_selection_and_logs_audited_nan_row(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = _backend("cover", directory)
            events = []
            backend._build_coverage_map_state = lambda *args: (_FakeState(), "", 0.0)

            def baseline(history_ids, count):
                events.append(("baseline", list(history_ids), count))
                return [3, 4]

            def insufficient_pair(state, mode):
                self.assertEqual(events, [("baseline", [3, 4, 5, 6], 2)])
                events.append(("select", mode))
                return []

            audit = {}
            with patch.object(backend_module, "sample_baseline_history", side_effect=baseline) as sampler, patch.object(
                backend_module, "select_marginal_history_pair", side_effect=insufficient_pair
            ):
                backend.map([1, 2], iters=1, audit=audit)

            self.assertEqual(sampler.call_count, 1)
            self.assertEqual(events[-1], ("select", "cover"))
            self.assertEqual(backend.mapped_view_lists, [[1, 2, 3, 4]])
            self.assertEqual(audit["steps"][0]["historical"], [3, 4])
            self.assertEqual(audit["frame_renders"], 1)

            iteration_rows = _csv_rows(directory, "history_selection_iterations.csv")
            map_rows = _csv_rows(directory, "history_selection_maps.csv")
            self.assertEqual(list(iteration_rows[0]), backend_module.HISTORY_SELECTION_ITERATION_FIELDS)
            self.assertEqual(iteration_rows[0]["fallback_reason"], "coverage_pair_insufficient")
            self.assertEqual(iteration_rows[0]["selected_frame_1"], "3")
            self.assertEqual(iteration_rows[0]["score_valid_1"], "0")
            self.assertTrue(math.isnan(float(iteration_rows[0]["cover_score_1"])))
            self.assertEqual(map_rows[0]["fallback_iterations"], "1")
            self.assertEqual(map_rows[0]["map_event"], "0")
            self.assertEqual(backend.history_selection_map_event, 1)

    def test_joint_uses_previous_uncertainty_before_finishing_current_event(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = _backend("joint", directory)
            observed = []

            def directions(xyz, viewpoints, ids):
                return {}

            def local_coverage(count, local, history):
                return []

            def summarize(uncertainty, valid, **kwargs):
                observed.append((backend.gaussians.begin_calls, backend.gaussians.finish_calls, uncertainty.clone()))
                return object()

            with patch.object(backend_module, "compute_view_directions", side_effect=directions), patch.object(
                backend_module, "build_local_coverage", side_effect=local_coverage
            ), patch.object(backend_module, "summarize_uncertainty", side_effect=summarize), patch.object(
                backend_module, "normalize_rtguide_quality", return_value=(torch.zeros(3), torch.ones(3, dtype=torch.bool))
            ), patch.object(backend_module, "select_marginal_history_pair", return_value=[]):
                backend.map([1, 2], iters=1)

            self.assertEqual(len(observed), 1)
            self.assertEqual(observed[0][:2], (1, 0))
            self.assertTrue(torch.equal(observed[0][2], torch.tensor([1.0, 2.0, 3.0])))
            self.assertEqual(backend.gaussians.finish_calls, 1)

    def test_rtguide_selects_once_samples_pairs_per_iteration_and_keeps_csv_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = _backend("rtguide", directory)
            selection_calls = []
            paired_calls = []
            selection = {
                "history_ids": [3, 4, 5, 6],
                "pool_ids": [3, 4],
                "scores": [
                    {"frame_id": 3, "score": 7.0, "n_high": 1, "n_low": 0, "n_visible": 1, "rank": 1},
                    {"frame_id": 4, "score": 6.0, "n_high": 1, "n_low": 0, "n_visible": 1, "rank": 2},
                ],
                "fallback_reason": "",
                "summary": {},
            }

            def select(current_window):
                selection_calls.append(list(current_window))
                return dict(selection)

            def paired(history_ids, pool_ids, count):
                paired_calls.append((list(history_ids), list(pool_ids), count))
                return [5, 6], [3, 4]

            backend._select_rtguide_history = select
            with patch.object(backend_module, "sample_paired_history", side_effect=paired):
                backend.map([1, 2], iters=2)

            self.assertEqual(selection_calls, [[1, 2]])
            self.assertEqual(paired_calls, [([3, 4, 5, 6], [3, 4], 2)] * 2)
            self.assertEqual(backend.mapped_view_lists, [[1, 2, 3, 4], [1, 2, 3, 4]])
            self.assertEqual(len(_csv_rows(directory, "rtguide_candidates.csv")), 2)
            self.assertEqual(len(_csv_rows(directory, "rtguide_selection.csv")), 2)
            self.assertEqual(len(_csv_rows(directory, "history_selection_iterations.csv")), 2)
            self.assertEqual(backend.rtguide_map_event, 1)


if __name__ == "__main__":
    unittest.main()
