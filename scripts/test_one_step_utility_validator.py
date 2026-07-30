import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hislam2"))

from gaussian.utils.one_step_utility_sweep_validator import (
    OneStepUtilitySweepValidator,
)


class FakeSelector:
    @staticmethod
    def geometry_loss(rendered_depth, viewpoint, soft_mask=None):
        return ((rendered_depth - viewpoint.target) ** 2).mean()


def fake_render(viewpoint, gaussians, background):
    depth = (
        gaussians._xyz.sum() + gaussians._scaling.sum()
    ).reshape(1, 1, 1)
    return {"depth": depth}


class OneStepUtilityValidatorTest(unittest.TestCase):
    def test_real_probe_restores_parameters_and_writes_summary(self):
        with tempfile.TemporaryDirectory() as output:
            selector = FakeSelector()
            validator = OneStepUtilitySweepValidator(
                {
                    "one_step_validation": {
                        "active": True,
                        "max_states": 1,
                        "step_sizes": [0.01],
                    }
                },
                output,
                selector,
            )
            gaussians = SimpleNamespace(
                _xyz=torch.nn.Parameter(torch.tensor([1.0])),
                _scaling=torch.nn.Parameter(torch.tensor([1.0])),
            )
            backend = SimpleNamespace(
                gaussians=gaussians,
                background=None,
                mapping_view_loss=lambda render_pkg, viewpoint: FakeSelector.geometry_loss(render_pkg["depth"], viewpoint),
            )
            window = [SimpleNamespace(uid=10, target=0.0)]
            candidates = [
                self.make_candidate(1, 0.0, 0.9),
                self.make_candidate(2, 1.0, 0.5),
                self.make_candidate(3, 2.0, 0.1),
                self.make_candidate(4, 3.0, 0.05),
            ]
            xyz_before = gaussians._xyz.detach().clone()
            scaling_before = gaussians._scaling.detach().clone()

            with patch(
                "gaussian.utils.one_step_utility_sweep_validator.render",
                side_effect=fake_render,
            ):
                before = validator._window_mapping_loss(
                    backend,
                    window,
                )
                summary = validator.validate_state(
                    backend,
                    window,
                    float(before),
                    candidates,
                )

            torch.testing.assert_close(
                gaussians._xyz,
                xyz_before,
            )
            torch.testing.assert_close(
                gaussians._scaling,
                scaling_before,
            )
            self.assertEqual(summary["states"], 1)
            self.assertEqual(summary["observations"], 4)
            self.assertEqual(summary["invalid_state_count"], 0)
            pair_summary = summary["pair_validation"]
            self.assertGreaterEqual(
                pair_summary["roles"]["random2"]["states"], 1
            )
            step_summary = summary["by_step_size"]["1e-02"]
            self.assertGreater(
                step_summary["spearman"]["score_GRA"],
                0.0,
            )
            self.assertGreater(
                step_summary["top_beats_random_probability"],
                0.60,
            )
            self.assertEqual(summary["recommended_step_size"], 0.01)
            self.assertEqual(
                summary["recommended_step_size_by_predictor"][
                    "positive_gradient_dot"
                ],
                0.01,
            )
            self.assertEqual(
                step_summary["ranking"]["score_GRA"]["comparisons"],
                3,
            )
            self.assertTrue(validator.complete)

            with open(
                validator.output_path,
                encoding="utf-8",
            ) as stream:
                payload = json.load(stream)
            self.assertEqual(payload["summary"], summary)

    def test_reschedules_from_first_feasible_query_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as output:
            validator = OneStepUtilitySweepValidator(
                {
                    "one_step_validation": {
                        "active": True,
                        "max_states": 3,
                        "step_sizes": [0.01],
                        "trajectory_length": 100,
                        "start_fraction": 0.10,
                        "end_fraction": 0.90,
                    }
                },
                output,
                FakeSelector(),
            )
            diagnostics = [{}, {}, {}]
            self.assertFalse(validator.should_validate(diagnostics, 40))
            diagnostics.append({})
            self.assertTrue(validator.should_validate(diagnostics, 40))
            self.assertEqual(
                validator.target_query_ids,
                (40, 64, 89),
            )
            validator.states.append({"observations": []})
            validator.last_query_keyframe_id = 40
            self.assertFalse(validator.should_validate(diagnostics, 40))
            self.assertFalse(validator.should_validate(diagnostics, 63))
            self.assertTrue(validator.should_validate(diagnostics, 64))

    def test_predictor_rankings_compare_top_with_all_non_top_frames(self):
        with tempfile.TemporaryDirectory() as output:
            validator = OneStepUtilitySweepValidator(
                {
                    "one_step_validation": {
                        "active": True,
                        "max_states": 1,
                        "candidate_count": 4,
                        "step_sizes": [0.01],
                    }
                },
                output,
                FakeSelector(),
            )
            values = [
                (1, 4.0, 1.0, 1.0, 0.5, 0.5, 4.0),
                (2, 3.0, 4.0, 4.0, 0.5, 0.5, 3.0),
                (3, 2.0, 3.0, 3.0, 1.0, 1.0, 2.0),
                (4, 1.0, 2.0, 2.0, 0.5, 0.5, 1.0),
            ]
            observations = []
            for uid, score, alignment, dot, support, reliability, real in values:
                observations.append(
                    {
                        "keyframe_id": uid,
                        "score_GRA": score,
                        "alignment": alignment,
                        "gradient_dot": dot,
                        "positive_gradient_dot": max(0.0, dot),
                        "score_GRD": support * reliability * max(0.0, dot),
                        "support": support,
                        "reliability": reliability,
                        "steps": {
                            "1e-02": {"real_utility": real}
                        },
                    }
                )
            validator.states = [{"observations": observations}]

            summary = validator.summary()
            ranking = summary["by_step_size"]["1e-02"]["ranking"]
            self.assertEqual(ranking["score_GRA"]["comparisons"], 3)
            self.assertEqual(
                ranking["score_GRA"]["top_beats_random_probability"],
                1.0,
            )
            self.assertAlmostEqual(
                ranking["gradient_dot"][
                    "top_beats_random_probability"
                ],
                2.0 / 3.0,
            )
            self.assertAlmostEqual(
                ranking["score_GRD"][
                    "top_beats_random_probability"
                ],
                1.0 / 3.0,
            )
            self.assertTrue(
                summary["by_step_size"]["1e-02"][
                    "gate_by_predictor"
                ]["score_GRA"]
            )
            self.assertFalse(
                summary["by_step_size"]["1e-02"][
                    "gate_by_predictor"
                ]["score_GRD"]
            )


    def test_nonfinite_state_is_rejected_without_consuming_quota(self):
        with tempfile.TemporaryDirectory() as output:
            validator = OneStepUtilitySweepValidator(
                {
                    "one_step_validation": {
                        "active": True,
                        "max_states": 1,
                        "step_sizes": [0.005],
                        "decision_step_size": 0.005,
                        "pair_validation": False,
                    }
                },
                output,
                FakeSelector(),
            )
            backend = SimpleNamespace(
                gaussians=SimpleNamespace(
                    _xyz=torch.nn.Parameter(torch.tensor([1.0])),
                    _scaling=torch.nn.Parameter(torch.tensor([1.0])),
                ),
                background=None,
            )
            window = [SimpleNamespace(uid=10, target=0.0)]
            summary = validator.validate_state(
                backend,
                window,
                float("nan"),
                [
                    self.make_candidate(1, 0.0, 0.9),
                    self.make_candidate(2, 1.0, 0.5),
                    self.make_candidate(3, 2.0, 0.1),
                    self.make_candidate(4, 3.0, 0.05),
                ],
            )

            self.assertEqual(summary["states"], 0)
            self.assertEqual(summary["invalid_state_count"], 1)
            self.assertFalse(validator.complete)
            self.assertIn(
                "non-finite window loss before update",
                validator.invalid_states[0]["reason"],
            )

    @staticmethod
    def make_candidate(uid, target, score):
        return {
            "keyframe_id": uid,
            "prefilter_rank": uid,
            "viewpoint": SimpleNamespace(uid=uid, target=target),
            "soft_mask": torch.ones(1, 1),
            "score": score,
            "support": 0.5,
            "reliability": 0.8,
            "alignment": score,
            "gradient_dot": score,
            "window_gradient_norm": 1.0,
            "candidate_gradient_norm": 1.0,
        }


if __name__ == "__main__":
    unittest.main()
