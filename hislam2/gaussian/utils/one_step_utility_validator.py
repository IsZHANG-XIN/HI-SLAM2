"""One-step validation of predicted gradient utility against real utility."""

import json
import math
import os
import random

import torch
from scipy.stats import spearmanr

from gaussian.renderer import render


class OneStepUtilityValidator:
    """Evaluate Top/Random/Low candidates at about twenty Mapping states."""

    def __init__(self, config, save_dir, selector):
        validation = (config or {}).get("one_step_validation", {})
        self.active = bool(validation.get("active", False))
        self.max_states = int(validation.get("max_states", 20))
        self.step_size = float(validation.get("step_size", 1e-6))
        self.random = random.Random(
            int(validation.get("random_seed", 0))
        )
        self.output_path = os.path.join(
            save_dir,
            str(
                validation.get(
                    "output_file",
                    "one_step_utility_probe.json",
                )
            ),
        )
        self.selector = selector
        self.states = []

        if self.max_states < 1:
            raise ValueError(
                "one_step_validation.max_states must be at least one"
            )
        if self.step_size <= 0:
            raise ValueError(
                "one_step_validation.step_size must be positive"
            )

    @property
    def complete(self):
        return len(self.states) >= self.max_states

    def should_validate(self, diagnostics):
        return (
            self.active
            and not self.complete
            and len(diagnostics) >= 3
        )

    @staticmethod
    def _probe_parameters(gaussians):
        return [gaussians._xyz, gaussians._scaling]

    @torch.no_grad()
    def _window_mapping_loss(
        self,
        backend,
        window_viewpoints,
    ):
        total = torch.zeros(
            (),
            device=backend.gaussians._xyz.device,
            dtype=backend.gaussians._xyz.dtype,
        )
        for viewpoint in window_viewpoints:
            render_pkg = render(
                viewpoint,
                backend.gaussians,
                backend.background,
            )
            total = total + backend.mapping_view_loss(
                render_pkg,
                viewpoint,
            )
            del render_pkg
        return total

    def _candidate_gradient(self, backend, candidate):
        render_pkg = render(
            candidate["viewpoint"],
            backend.gaussians,
            backend.background,
        )
        loss = backend.mapping_view_loss(
            render_pkg,
            candidate["viewpoint"],
        )
        gradients = torch.autograd.grad(
            loss,
            self._probe_parameters(backend.gaussians),
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )
        del loss
        del render_pkg
        return gradients

    def _real_utility(
        self,
        backend,
        window_viewpoints,
        before_loss,
        candidate,
    ):
        parameters = self._probe_parameters(backend.gaussians)
        gradients = self._candidate_gradient(backend, candidate)
        backups = [
            parameter.detach().clone()
            for parameter in parameters
        ]
        try:
            with torch.no_grad():
                for parameter, gradient in zip(
                    parameters,
                    gradients,
                ):
                    parameter.add_(
                        gradient,
                        alpha=-self.step_size,
                    )
            after_loss = self._window_mapping_loss(
                backend,
                window_viewpoints,
            )
        finally:
            with torch.no_grad():
                for parameter, backup in zip(
                    parameters,
                    backups,
                ):
                    parameter.copy_(backup)
        del gradients
        del backups
        return float(before_loss) - float(after_loss)

    @staticmethod
    def _finite_score(candidate):
        score = float(candidate["score"])
        return score if math.isfinite(score) else 0.0

    def _sample_candidates(self, diagnostics):
        ordered = sorted(
            diagnostics,
            key=lambda item: (
                -self._finite_score(item),
                item["keyframe_id"],
            ),
        )
        top = ordered[0]
        low = ordered[-1]
        middle = ordered[1:-1]
        random_candidate = self.random.choice(middle)
        return (
            ("top", top),
            ("random", random_candidate),
            ("low", low),
        )

    def summary(self):
        observations = [
            observation
            for state in self.states
            for observation in state["observations"]
        ]
        predicted = [
            observation["predicted_score"]
            for observation in observations
        ]
        real = [
            observation["real_utility"]
            for observation in observations
        ]
        if len(set(predicted)) > 1 and len(set(real)) > 1:
            rho = float(
                spearmanr(predicted, real).statistic
            )
        else:
            rho = None

        comparisons = []
        for state in self.states:
            by_role = {
                item["role"]: item["real_utility"]
                for item in state["observations"]
            }
            comparisons.append(by_role["top"] > by_role["random"])
        top_beats_random = (
            sum(comparisons) / len(comparisons)
            if comparisons
            else None
        )
        return {
            "states": len(self.states),
            "observations": len(observations),
            "spearman_rho": rho,
            "top_beats_random_probability": top_beats_random,
            "required_spearman_positive": (
                None if rho is None else rho > 0
            ),
            "required_top_beats_random": (
                None
                if top_beats_random is None
                else top_beats_random > 0.60
            ),
        }

    def _save(self):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        payload = {
            "step_size": self.step_size,
            "max_states": self.max_states,
            "summary": self.summary(),
            "states": self.states,
        }
        with open(self.output_path, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)

    def validate_state(
        self,
        backend,
        window_viewpoints,
        before_loss,
        diagnostics,
    ):
        """Measure Delta_real for predicted Top, Random and Low candidates."""
        if not self.should_validate(diagnostics):
            return None

        state = {
            "state_index": len(self.states),
            "query_keyframe_id": int(window_viewpoints[0].uid),
            "observations": [],
        }
        for role, candidate in self._sample_candidates(diagnostics):
            real_utility = self._real_utility(
                backend,
                window_viewpoints,
                before_loss,
                candidate,
            )
            state["observations"].append(
                {
                    "role": role,
                    "keyframe_id": candidate["keyframe_id"],
                    "predicted_score": self._finite_score(candidate),
                    "support": float(candidate["support"]),
                    "reliability": float(candidate["reliability"]),
                    "alignment": (
                        float(candidate["alignment"])
                        if math.isfinite(
                            float(candidate["alignment"])
                        )
                        else None
                    ),
                    "real_utility": real_utility,
                }
            )

        self.states.append(state)
        self._save()
        return self.summary()
