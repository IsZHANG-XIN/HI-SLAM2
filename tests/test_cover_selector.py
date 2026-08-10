import types
import unittest
from unittest.mock import patch
from pathlib import Path
import sys

import torch

HISLAM2_ROOT = Path(__file__).resolve().parents[1] / "hislam2"
if str(HISLAM2_ROOT) not in sys.path:
    sys.path.insert(0, str(HISLAM2_ROOT))

from hislam2.hi2 import apply_history_selection_args

from hislam2.cover_selector import (
    CoverageCandidate,
    CoverageMapState,
    FrameMarginalScore,
    FrameProjection,
    build_local_coverage,
    normalize_rtguide_quality,
    project_gaussian_centers,
    resolve_history_selection_mode,
    select_marginal_history_pair,
    summarize_history_usage,
)
from hislam2.rtguide_selector import sample_baseline_history, summarize_uncertainty


def _camera(R=None, T=None, camera_center=None):
    return types.SimpleNamespace(
        R=torch.eye(3) if R is None else R,
        T=torch.zeros(3) if T is None else T,
        fx=10.0,
        fy=10.0,
        cx=5.0,
        cy=5.0,
        image_width=10,
        image_height=10,
        camera_center=torch.zeros(3) if camera_center is None else camera_center,
    )


class CoverSelectorTests(unittest.TestCase):
    def test_projection_uses_positive_depth_and_strict_bounds(self):
        xyz = torch.tensor([
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
        ])
        result = project_gaussian_centers(xyz, _camera(), frame_id=7)
        self.assertEqual(result.gaussian_indices.tolist(), [0])
        self.assertTrue(torch.allclose(result.directions.norm(dim=1), torch.ones(1)))

    def test_local_coverage_ignores_missing_local_reference(self):
        local = FrameProjection(
            1, torch.tensor([0]), torch.tensor([[0.0, 0.0, -1.0]]), 2
        )
        history = FrameProjection(
            2,
            torch.tensor([0, 1]),
            torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
            2,
        )
        candidate = build_local_coverage(2, [local], [history])[0]
        self.assertEqual(candidate.gaussian_indices.tolist(), [0])
        self.assertEqual(candidate.all_visible_gaussian_indices.tolist(), [0, 1])
        self.assertEqual(candidate.num_visible, 2)
        self.assertEqual(candidate.num_without_local_reference, 1)
        self.assertTrue(torch.allclose(candidate.rho, torch.ones(1)))


def _candidate(frame_id, indices, directions):
    directions = torch.tensor(directions, dtype=torch.float32)
    return CoverageCandidate(
        frame_id=frame_id,
        gaussian_indices=torch.tensor(indices, dtype=torch.long),
        directions=directions,
        rho=torch.full((len(indices),), -1.0),
        num_visible=len(indices),
        num_without_local_reference=0,
    )


def _three_candidate_state():
    candidates = [
        _candidate(10, [0], [[1.0, 0.0, 0.0]]),
        _candidate(
            20,
            [0, 1],
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        ),
        _candidate(
            30,
            [1, 2, 3],
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        ),
    ]
    candidates[1].rho = torch.tensor([-1.0, 1.0])
    candidates[2].rho = torch.tensor([-1.0, 1.0, 1.0])
    return CoverageMapState(candidates)


def _two_candidate_state():
    return CoverageMapState(
        [
            _candidate(10, [0], [[1.0, 0.0, 0.0]]),
            _candidate(20, [1], [[-1.0, 0.0, 0.0]]),
        ]
    )


def _joint_state(q_norm):
    candidate = _candidate(
        10,
        [0, 1],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    candidate.rho = torch.tensor([-1.0, 1.0])
    uncertainty = torch.tensor([0.0, 1.0])
    summary = summarize_uncertainty(
        uncertainty, torch.tensor([True, True]), alpha=0.5, min_valid=2
    )
    return CoverageMapState(
        [candidate],
        q_norm=q_norm,
        joint_valid=torch.tensor([True, True]),
        uncertainty_summary=summary,
    )


class CoverMarginalTests(unittest.TestCase):
    def test_second_frame_is_rescored_after_first_update(self):
        pair = select_marginal_history_pair(_three_candidate_state(), mode="cover")
        self.assertEqual([item.frame_id for item in pair], [10, 30])

    def test_updated_coverage_persists_into_next_iteration(self):
        state = _three_candidate_state()
        first = select_marginal_history_pair(state, mode="cover")
        second = select_marginal_history_pair(state, mode="cover")
        self.assertNotEqual(
            [item.frame_id for item in first],
            [item.frame_id for item in second],
        )

    def test_pair_is_distinct_when_two_candidates_exist(self):
        pair = select_marginal_history_pair(_two_candidate_state(), mode="cover")
        self.assertEqual(len(pair), 2)
        self.assertNotEqual(pair[0].frame_id, pair[1].frame_id)

    def test_state_does_not_depend_on_later_live_xyz_shape(self):
        xyz = torch.tensor([
            [0.0, 0.0, 2.0],
            [0.2, 0.0, 2.0],
            [-0.2, 0.0, 2.0],
            [0.0, 0.0, 3.0],
        ])
        local = project_gaussian_centers(
            xyz, _camera(camera_center=torch.zeros(3)), frame_id=1
        )
        history = [
            project_gaussian_centers(
                xyz,
                _camera(camera_center=torch.tensor([1.0, 0.0, 0.0])),
                frame_id=10,
            ),
            project_gaussian_centers(
                xyz,
                _camera(camera_center=torch.tensor([-1.0, 0.0, 0.0])),
                frame_id=20,
            ),
            project_gaussian_centers(
                xyz,
                _camera(camera_center=torch.tensor([0.0, 1.0, 0.0])),
                frame_id=30,
            ),
        ]
        candidates = build_local_coverage(4, [local], history)
        state = CoverageMapState(candidates)
        live_xyz = xyz
        live_xyz = live_xyz[:1].clone()
        first = select_marginal_history_pair(state, mode="cover")
        second = select_marginal_history_pair(state, mode="cover")
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 2)

    def test_equal_scores_sort_by_ascending_frame_id(self):
        state = CoverageMapState(
            [
                _candidate(30, [0], [[1.0, 0.0, 0.0]]),
                _candidate(10, [1], [[1.0, 0.0, 0.0]]),
            ]
        )
        scores = state.score(mode="cover")
        self.assertEqual([item.frame_id for item in scores], [10, 30])


class JointCoverageTests(unittest.TestCase):
    def test_quality_normalization_is_exact_and_excludes_nonfinite_valid_values(self):
        uncertainty = torch.tensor([0.0, 1.0, 2.0, float("nan"), float("inf")])
        valid = torch.tensor([True, True, True, True, True])
        summary = summarize_uncertainty(uncertainty, valid, alpha=0.5, min_valid=3)
        q_norm, joint_valid = normalize_rtguide_quality(uncertainty, summary)
        self.assertTrue(
            torch.equal(joint_valid, torch.tensor([True, True, True, False, False]))
        )
        self.assertTrue(
            torch.allclose(q_norm[joint_valid], torch.tensor([0.0, 0.5, 1.0]))
        )
        self.assertTrue(torch.isnan(q_norm[~joint_valid]).all())

    def test_joint_score_is_mean_quality_times_current_novelty(self):
        state = _joint_state(q_norm=torch.tensor([1.0, 0.0]))
        score = state.score("joint")[0]
        self.assertAlmostEqual(score.joint_score, 0.5, places=6)
        self.assertEqual(score.num_joint_valid, 2)

    def test_joint_score_excludes_nan_and_inf_marked_valid(self):
        uncertainty = torch.tensor([0.0, 1.0, 2.0, float("nan"), float("inf")])
        summary = summarize_uncertainty(
            uncertainty, torch.ones(5, dtype=torch.bool), alpha=0.5, min_valid=3
        )
        q_norm, joint_valid = normalize_rtguide_quality(uncertainty, summary)
        state = CoverageMapState(
            [_candidate(10, [0, 3, 4], [[1.0, 0.0, 0.0]] * 3)],
            q_norm=q_norm,
            joint_valid=joint_valid,
        )
        score = state.score("joint")[0]
        self.assertEqual(score.num_joint_valid, 1)
        self.assertAlmostEqual(score.joint_score, 0.0, places=6)

    def test_joint_selection_rescores_after_first_update(self):
        state = _three_candidate_state()
        state.q_norm = torch.tensor([1.0, 0.75, 0.0, 0.0])
        state.joint_valid = torch.ones(4, dtype=torch.bool)
        first = state.score("joint")[0]
        self.assertEqual(first.frame_id, 10)
        state.update(first.frame_id)
        second = state.score("joint", exclude={first.frame_id})[0]
        self.assertEqual(second.frame_id, 30)


class ScoreCompatibilityTests(unittest.TestCase):
    def test_frame_marginal_score_keeps_task_two_constructor_compatibility(self):
        score = FrameMarginalScore(
            frame_id=10,
            cover_score=1.0,
            rtguide_score=0.0,
            joint_score=float("-inf"),
            mean_novelty=1.0,
            num_visible=2,
            num_without_local_reference=1,
        )
        self.assertEqual(score.num_joint_valid, 0)


class RTGuideLoggingTests(unittest.TestCase):
    def test_rtguide_score_counts_all_frame_visible_gaussians(self):
        local = FrameProjection(
            1, torch.tensor([0]), torch.tensor([[0.0, 0.0, -1.0]]), 3
        )
        history = FrameProjection(
            2,
            torch.tensor([0, 2]),
            torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
            3,
        )
        candidate = build_local_coverage(3, [local], [history])[0]
        summary = summarize_uncertainty(
            torch.tensor([0.0, 1.0, 3.0]),
            torch.ones(3, dtype=torch.bool),
            alpha=0.5,
            min_valid=3,
        )
        score = CoverageMapState([candidate], uncertainty_summary=summary).score("cover")[0]
        self.assertEqual(score.rtguide_score, 0.0)


class HistoryModeTests(unittest.TestCase):
    def test_legacy_rtguide_cli_sets_new_mode(self):
        args = types.SimpleNamespace(
            history_selection_mode=None,
            rtguide_selection=True,
            rtguide_shadow_only=None,
            rtguide_pool_size=None,
        )
        training = {"history_selection_mode": "random"}
        apply_history_selection_args(training, args)
        self.assertEqual(training["history_selection_mode"], "rtguide")
        self.assertTrue(training["rtguide_selection"])

    def test_explicit_cli_mode_overrides_legacy_rtguide_flag(self):
        args = types.SimpleNamespace(
            history_selection_mode="cover",
            rtguide_selection=True,
            rtguide_shadow_only=None,
            rtguide_pool_size=None,
        )
        training = {"history_selection_mode": "random"}
        apply_history_selection_args(training, args)
        self.assertEqual(training["history_selection_mode"], "cover")
        self.assertFalse(training["rtguide_selection"])

    def test_legacy_rtguide_flag_resolves_to_rtguide(self):
        mode = resolve_history_selection_mode({
            "history_selection_mode": "random",
            "rtguide_selection": True,
        })
        self.assertEqual(mode, "rtguide")

    def test_unknown_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "history_selection_mode"):
            resolve_history_selection_mode({"history_selection_mode": "bad"})

    def test_cover_marginal_can_only_be_disabled_for_non_cover_modes(self):
        self.assertEqual(
            resolve_history_selection_mode({
                "history_selection_mode": "random",
                "cover_marginal": False,
            }),
            "random",
        )
        self.assertEqual(
            resolve_history_selection_mode({
                "history_selection_mode": "rtguide",
                "cover_marginal": False,
            }),
            "rtguide",
        )
        for mode in ("cover", "joint"):
            with self.assertRaisesRegex(ValueError, "cover_marginal"):
                resolve_history_selection_mode({
                    "history_selection_mode": mode,
                    "cover_marginal": False,
                })


class HistoryLoggingTests(unittest.TestCase):
    def test_reuse_accounting(self):
        row = summarize_history_usage([[10, 20], [20, 30], [10, 30]], 8)
        self.assertEqual(row["selected_slots"], 6)
        self.assertEqual(row["unique_history_frames"], 3)
        self.assertEqual(row["history_reuse_count"], 3)

    def test_baseline_draws_match_original_inline_sampler_and_rng_budget(self):
        history = [10, 20, 30, 40]
        torch.manual_seed(123)
        expected = [
            [history[index] for index in torch.randperm(len(history))[:2].tolist()]
            for _ in range(10)
        ]
        expected_rng_state = torch.get_rng_state()
        torch.manual_seed(123)
        actual = [sample_baseline_history(history, 2) for _ in range(10)]
        self.assertEqual(actual, expected)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng_state))

    def test_baseline_sampler_slices_tensor_before_converting_to_list(self):
        class SliceOnlyPermutation:
            def __getitem__(self, item):
                assert isinstance(item, slice)
                return types.SimpleNamespace(tolist=lambda: [2, 0])

            def tolist(self):
                raise AssertionError("full permutation must not be converted to Python")

        with patch(
            "hislam2.rtguide_selector.torch.randperm",
            return_value=SliceOnlyPermutation(),
        ):
            self.assertEqual(sample_baseline_history([10, 20, 30], count=2), [30, 10])


if __name__ == "__main__":
    unittest.main()
