"""Validate Mapping-gradient scores against measured one-step utility."""

import json
import math
import os
import random
import statistics

import torch
from scipy.stats import spearmanr

from gaussian.renderer import render


class OneStepUtilitySweepValidator:
    """Validate refreshed Top-K singles and Top-2 pairs on valid states."""

    PREDICTOR_KEYS = (
        "score_GRA",
        "alignment",
        "gradient_dot",
        "positive_gradient_dot",
        "score_GRD",
    )
    PAIR_ROLES = (
        "direct_dot_top2",
        "top1_random",
        "random2",
        "redundancy_top2",
    )

    def __init__(self, config, save_dir, selector):
        validation = (config or {}).get("one_step_validation", {})
        self.active = bool(validation.get("active", False))
        self.force_probe_all = self.active
        self.max_states = int(validation.get("max_states", 20))
        self.required_candidates = int(
            validation.get("candidate_count", 4)
        )
        self.gate_probability = float(
            validation.get("gate_probability", 0.60)
        )
        configured_steps = validation.get("step_sizes")
        if configured_steps is None:
            configured_steps = [validation.get("step_size", 1e-6)]
        self.step_sizes = tuple(float(value) for value in configured_steps)
        default_decision_step = (
            0.005 if 0.005 in self.step_sizes else self.step_sizes[0]
        )
        self.decision_step_size = float(
            validation.get("decision_step_size", default_decision_step)
        )
        self.pair_validation_active = bool(
            validation.get("pair_validation", True)
        )
        self.pair_redundancy_lambda = float(
            validation.get("pair_redundancy_lambda", 0.15)
        )
        self.random = random.Random(
            int(validation.get("random_seed", 0))
        )
        self.trajectory_length = int(
            validation.get("trajectory_length", 0)
        )
        self.start_fraction = float(
            validation.get("start_fraction", 0.05)
        )
        self.end_fraction = float(
            validation.get("end_fraction", 0.95)
        )
        self.output_path = os.path.join(
            save_dir,
            str(
                validation.get(
                    "output_file",
                    "one_step_utility_sweep.json",
                )
            ),
        )
        self.selector = selector
        self.states = []
        self.invalid_states = []
        self.last_query_keyframe_id = None
        self.targets_rescheduled = False

        if self.max_states < 1:
            raise ValueError(
                "one_step_validation.max_states must be at least one"
            )
        if self.required_candidates < 2:
            raise ValueError(
                "one_step_validation.candidate_count must be at least two"
            )
        if not 0 <= self.gate_probability < 1:
            raise ValueError(
                "one_step_validation.gate_probability must be in [0, 1)"
            )
        if not self.step_sizes or any(
            value <= 0 for value in self.step_sizes
        ):
            raise ValueError(
                "one_step_validation.step_sizes must be positive"
            )
        if len(set(self.step_sizes)) != len(self.step_sizes):
            raise ValueError(
                "one_step_validation.step_sizes must be unique"
            )
        if self.decision_step_size not in self.step_sizes:
            raise ValueError(
                "one_step_validation.decision_step_size must occur in "
                "step_sizes"
            )
        if self.pair_redundancy_lambda < 0:
            raise ValueError(
                "one_step_validation.pair_redundancy_lambda must be "
                "non-negative"
            )
        if self.trajectory_length < 0:
            raise ValueError(
                "one_step_validation.trajectory_length cannot be negative"
            )
        if not (
            0 <= self.start_fraction
            <= self.end_fraction
            <= 1
        ):
            raise ValueError(
                "one-step validation fractions must satisfy "
                "0 <= start <= end <= 1"
            )
        self.target_query_ids = self._make_target_query_ids()

    def _make_target_query_ids(self):
        if self.trajectory_length <= 0:
            return ()
        if self.max_states == 1:
            fractions = [self.start_fraction]
        else:
            interval = (
                self.end_fraction - self.start_fraction
            ) / (self.max_states - 1)
            fractions = [
                self.start_fraction + index * interval
                for index in range(self.max_states)
            ]
        return tuple(
            int(round(fraction * (self.trajectory_length - 1)))
            for fraction in fractions
        )

    def _reschedule_targets(self, first_query_id):
        """Spread validation states from the first feasible query onward."""
        if self.trajectory_length <= 0:
            return
        final_query_id = int(
            round(
                self.end_fraction
                * (self.trajectory_length - 1)
            )
        )
        final_query_id = max(first_query_id, final_query_id)
        if self.max_states == 1:
            targets = [first_query_id]
        else:
            interval = (
                final_query_id - first_query_id
            ) / (self.max_states - 1)
            targets = [
                int(round(first_query_id + index * interval))
                for index in range(self.max_states)
            ]
        self.target_query_ids = tuple(targets)
        self.targets_rescheduled = True

    @property
    def complete(self):
        return len(self.states) >= self.max_states

    def should_validate(self, diagnostics, query_keyframe_id=None):
        if (
            not self.active
            or self.complete
            or len(diagnostics) < self.required_candidates
        ):
            return False
        if not self.target_query_ids:
            return (
                query_keyframe_id is None
                or int(query_keyframe_id)
                != self.last_query_keyframe_id
            )
        if query_keyframe_id is None:
            return False
        query_keyframe_id = int(query_keyframe_id)
        if query_keyframe_id == self.last_query_keyframe_id:
            return False
        if (
            not self.states
            and not self.targets_rescheduled
            and query_keyframe_id > self.target_query_ids[0]
        ):
            self._reschedule_targets(query_keyframe_id)
        target = self.target_query_ids[len(self.states)]
        return query_keyframe_id >= target

    @staticmethod
    def _probe_parameters(gaussians):
        return [gaussians._xyz, gaussians._scaling]

    @staticmethod
    def _step_label(step_size):
        return f"{step_size:.0e}"

    @staticmethod
    def _finite_scalar(value, label):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"non-finite {label}")
        return value

    @classmethod
    def _finite_gradients(cls, gradients, label):
        norm_sq = 0.0
        for index, gradient in enumerate(gradients):
            if not bool(torch.isfinite(gradient).all()):
                raise ValueError(
                    f"non-finite {label} gradient tensor {index}"
                )
            norm_sq += cls._finite_scalar(
                torch.sum(gradient.detach() ** 2),
                f"{label} gradient norm",
            )
        return math.sqrt(norm_sq)

    @torch.no_grad()
    def _window_mapping_loss(self, backend, window_viewpoints):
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
        self._finite_scalar(total, "window Mapping loss")
        return total

    def _candidate_set_gradient(self, backend, candidates):
        total_loss = None
        render_packages = []
        for candidate in candidates:
            render_pkg = render(
                candidate["viewpoint"],
                backend.gaussians,
                backend.background,
            )
            render_packages.append(render_pkg)
            candidate_loss = backend.mapping_view_loss(
                render_pkg,
                candidate["viewpoint"],
            )
            total_loss = (
                candidate_loss
                if total_loss is None
                else total_loss + candidate_loss
            )
        if total_loss is None:
            raise ValueError("candidate set must not be empty")
        self._finite_scalar(total_loss, "candidate Mapping loss")
        gradients = torch.autograd.grad(
            total_loss,
            self._probe_parameters(backend.gaussians),
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )
        gradient_norm = self._finite_gradients(
            gradients,
            "candidate-set",
        )
        del total_loss
        del render_packages
        return gradients, gradient_norm

    def _real_utility_sweep(
        self,
        backend,
        window_viewpoints,
        before_loss,
        candidates,
    ):
        before_loss = self._finite_scalar(
            before_loss,
            "window loss before update",
        )
        parameters = self._probe_parameters(backend.gaussians)
        gradients, gradient_norm = self._candidate_set_gradient(
            backend,
            candidates,
        )
        backups = [parameter.detach().clone() for parameter in parameters]
        parameter_norm_sq = sum(
            self._finite_scalar(
                torch.sum(backup ** 2),
                "parameter norm",
            )
            for backup in backups
        )
        total_parameters = sum(backup.numel() for backup in backups)
        results = {}
        try:
            for step_size in self.step_sizes:
                with torch.no_grad():
                    for parameter, backup, gradient in zip(
                        parameters,
                        backups,
                        gradients,
                    ):
                        parameter.copy_(backup)
                        parameter.add_(gradient, alpha=-step_size)
                    update_norm_sq = sum(
                        self._finite_scalar(
                            torch.sum((parameter - backup) ** 2),
                            "actual update norm",
                        )
                        for parameter, backup in zip(
                            parameters,
                            backups,
                        )
                    )
                    changed_parameters = sum(
                        int(torch.count_nonzero(parameter != backup))
                        for parameter, backup in zip(
                            parameters,
                            backups,
                        )
                    )
                after_loss = self._finite_scalar(
                    self._window_mapping_loss(
                        backend,
                        window_viewpoints,
                    ),
                    "window loss after update",
                )
                update_norm = math.sqrt(update_norm_sq)
                parameter_norm = math.sqrt(parameter_norm_sq)
                real_utility = before_loss - after_loss
                self._finite_scalar(real_utility, "real utility")
                results[self._step_label(step_size)] = {
                    "step_size": step_size,
                    "after_loss": after_loss,
                    "real_utility": real_utility,
                    "actual_update_norm": update_norm,
                    "relative_update_norm": (
                        update_norm / parameter_norm
                        if parameter_norm > 0
                        else None
                    ),
                    "changed_parameter_fraction": (
                        changed_parameters / total_parameters
                    ),
                }
        finally:
            with torch.no_grad():
                for parameter, backup in zip(parameters, backups):
                    parameter.copy_(backup)
        del gradients
        del backups
        return gradient_norm, results

    def _all_candidates(self, diagnostics):
        return tuple(
            sorted(
                diagnostics,
                key=lambda item: (
                    int(
                        item.get(
                            "prefilter_rank",
                            self.required_candidates + 1,
                        )
                    ),
                    int(item["keyframe_id"]),
                ),
            )[: self.required_candidates]
        )

    @staticmethod
    def _predictor_values(candidate):
        support = float(candidate["support"])
        reliability = float(candidate["reliability"])
        alignment = float(candidate["alignment"])
        gradient_dot = float(candidate["gradient_dot"])
        positive_dot = max(0.0, gradient_dot)
        return {
            "score_GRA": (
                support * reliability * max(0.0, alignment)
            ),
            "alignment": alignment,
            "gradient_dot": gradient_dot,
            "positive_gradient_dot": positive_dot,
            "score_GRD": support * reliability * positive_dot,
        }

    @staticmethod
    def _observation_predictors(observation):
        return {
            key: float(observation[key])
            for key in OneStepUtilitySweepValidator.PREDICTOR_KEYS
        }

    def _rank_observations(self, observations, predictor):
        finite = [
            item
            for item in observations
            if math.isfinite(
                self._observation_predictors(item)[predictor]
            )
        ]
        return sorted(
            finite,
            key=lambda item: (
                -self._observation_predictors(item)[predictor],
                int(item["keyframe_id"]),
            ),
        )

    @staticmethod
    def _safe_spearman(predicted, real):
        pairs = [
            (float(prediction), float(utility))
            for prediction, utility in zip(predicted, real)
            if math.isfinite(float(prediction))
            and math.isfinite(float(utility))
        ]
        if (
            len(pairs) < 3
            or len({item[0] for item in pairs}) < 2
            or len({item[1] for item in pairs}) < 2
        ):
            return None
        statistic = float(
            spearmanr(
                [item[0] for item in pairs],
                [item[1] for item in pairs],
            )[0]
        )
        return statistic if math.isfinite(statistic) else None

    def _linearity_summary(self, observations, step_index):
        if step_index == 0:
            return None
        previous_step = self.step_sizes[step_index - 1]
        current_step = self.step_sizes[step_index]
        previous_label = self._step_label(previous_step)
        current_label = self._step_label(current_step)
        ratio_errors = []
        same_sign = []
        for observation in observations:
            previous = float(
                observation["steps"][previous_label]["real_utility"]
            )
            current = float(
                observation["steps"][current_label]["real_utility"]
            )
            if (
                not math.isfinite(previous)
                or not math.isfinite(current)
                or previous == 0
                or current == 0
            ):
                continue
            same_sign.append(previous * current > 0)
            previous_slope = previous / previous_step
            current_slope = current / current_step
            denominator = max(
                abs(previous_slope),
                abs(current_slope),
                1e-12,
            )
            ratio_errors.append(
                abs(previous_slope - current_slope) / denominator
            )
        return {
            "comparable_observations": len(ratio_errors),
            "same_sign_fraction": (
                sum(same_sign) / len(same_sign)
                if same_sign
                else None
            ),
            "median_relative_slope_error": (
                statistics.median(ratio_errors)
                if ratio_errors
                else None
            ),
        }

    def _ranking_comparison_summary(self, predictor, step_label):
        wins = 0
        ties = 0
        losses = 0
        top_keyframe_ids = []
        valid_states = 0
        for state in self.states:
            ranked = [
                item
                for item in self._rank_observations(
                    state["observations"], predictor
                )
                if math.isfinite(
                    float(item["steps"][step_label]["real_utility"])
                )
            ]
            if len(ranked) < 2:
                continue
            valid_states += 1
            top = ranked[0]
            top_keyframe_ids.append(int(top["keyframe_id"]))
            top_utility = float(
                top["steps"][step_label]["real_utility"]
            )
            for random_candidate in ranked[1:]:
                random_utility = float(
                    random_candidate["steps"][step_label][
                        "real_utility"
                    ]
                )
                if top_utility > random_utility:
                    wins += 1
                elif top_utility == random_utility:
                    ties += 1
                else:
                    losses += 1
        comparisons = wins + ties + losses
        return {
            "top_beats_random_probability": (
                wins / comparisons if comparisons else None
            ),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "comparisons": comparisons,
            "valid_states": valid_states,
            "top_keyframe_ids": top_keyframe_ids,
        }

    @staticmethod
    def _voxel_iou(backend, first_id, second_id):
        covisibility = getattr(backend, "voxel_covisibility", None)
        voxel_sets = getattr(covisibility, "keyframe_voxels", {})
        first = voxel_sets.get(int(first_id), frozenset())
        second = voxel_sets.get(int(second_id), frozenset())
        union = len(first | second)
        return len(first & second) / union if union else 0.0

    def _pair_specs(self, backend, candidates):
        ordered = sorted(
            candidates,
            key=lambda item: (
                -float(item["gradient_dot"]),
                int(item["keyframe_id"]),
            ),
        )
        positive = [
            item for item in ordered
            if float(item["gradient_dot"]) > 0.0
        ]
        specs = []
        if len(positive) >= 2:
            specs.append(
                ("direct_dot_top2", (positive[0], positive[1]))
            )
            first = positive[0]
            maximum_dot = max(
                float(item["gradient_dot"]) for item in positive
            )
            second = max(
                positive[1:],
                key=lambda item: (
                    float(item["gradient_dot"]) / maximum_dot
                    - self.pair_redundancy_lambda
                    * self._voxel_iou(
                        backend,
                        first["keyframe_id"],
                        item["keyframe_id"],
                    ),
                    float(item["gradient_dot"]),
                    -int(item["keyframe_id"]),
                ),
            )
            specs.append(("redundancy_top2", (first, second)))
        if ordered:
            remaining = ordered[1:]
            if remaining:
                specs.append(
                    (
                        "top1_random",
                        (ordered[0], self.random.choice(remaining)),
                    )
                )
        if len(ordered) >= 2:
            specs.append(
                ("random2", tuple(self.random.sample(ordered, 2)))
            )
        return specs

    def _pair_summary(self):
        decision_label = self._step_label(self.decision_step_size)
        role_values = {role: [] for role in self.PAIR_ROLES}
        comparisons = {
            "direct_dot_top2_vs_random2": [0, 0, 0],
            "top1_random_vs_random2": [0, 0, 0],
            "redundancy_top2_vs_random2": [0, 0, 0],
        }
        comparison_roles = {
            "direct_dot_top2_vs_random2": "direct_dot_top2",
            "top1_random_vs_random2": "top1_random",
            "redundancy_top2_vs_random2": "redundancy_top2",
        }
        for state in self.states:
            by_role = {
                item["role"]: item
                for item in state.get("pair_observations", [])
            }
            for role, item in by_role.items():
                value = float(
                    item["steps"][decision_label]["real_utility"]
                )
                if math.isfinite(value):
                    role_values[role].append(value)
            random_item = by_role.get("random2")
            if random_item is None:
                continue
            random_utility = float(
                random_item["steps"][decision_label]["real_utility"]
            )
            if not math.isfinite(random_utility):
                continue
            for name, role in comparison_roles.items():
                item = by_role.get(role)
                if item is None:
                    continue
                utility = float(
                    item["steps"][decision_label]["real_utility"]
                )
                if not math.isfinite(utility):
                    continue
                if utility > random_utility:
                    comparisons[name][0] += 1
                elif utility == random_utility:
                    comparisons[name][1] += 1
                else:
                    comparisons[name][2] += 1
        role_summary = {}
        for role, values in role_values.items():
            role_summary[role] = {
                "states": len(values),
                "positive_fraction": (
                    sum(value > 0 for value in values) / len(values)
                    if values
                    else None
                ),
                "mean_real_utility": (
                    statistics.mean(values) if values else None
                ),
                "median_real_utility": (
                    statistics.median(values) if values else None
                ),
            }
        comparison_summary = {}
        for name, (wins, ties, losses) in comparisons.items():
            total = wins + ties + losses
            probability = wins / total if total else None
            comparison_summary[name] = {
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "comparisons": total,
                "win_probability": probability,
                "passes_gate": bool(
                    probability is not None
                    and probability > self.gate_probability
                ),
            }
        return {
            "active": self.pair_validation_active,
            "decision_step_size": self.decision_step_size,
            "redundancy_lambda": self.pair_redundancy_lambda,
            "roles": role_summary,
            "comparisons": comparison_summary,
        }

    def summary(self):
        observations = [
            observation
            for state in self.states
            for observation in state["observations"]
        ]
        predictors = {
            name: [
                self._observation_predictors(item)[name]
                for item in observations
            ]
            for name in self.PREDICTOR_KEYS
        }
        by_step_size = {}
        for step_index, step_size in enumerate(self.step_sizes):
            label = self._step_label(step_size)
            real = [
                float(item["steps"][label]["real_utility"])
                for item in observations
                if math.isfinite(
                    float(item["steps"][label]["real_utility"])
                )
            ]
            spearman = {
                name: self._safe_spearman(values, [
                    float(item["steps"][label]["real_utility"])
                    for item in observations
                ])
                for name, values in predictors.items()
            }
            ranking = {
                name: self._ranking_comparison_summary(name, label)
                for name in self.PREDICTOR_KEYS
            }
            nonzero_fraction = (
                sum(value != 0 for value in real) / len(real)
                if real
                else 0.0
            )
            gate_by_predictor = {}
            for name in self.PREDICTOR_KEYS:
                rho = spearman[name]
                probability = ranking[name][
                    "top_beats_random_probability"
                ]
                gate_by_predictor[name] = bool(
                    nonzero_fraction >= 0.5
                    and rho is not None
                    and rho > 0
                    and probability is not None
                    and probability > self.gate_probability
                )
            by_step_size[label] = {
                "step_size": step_size,
                "finite_observations": len(real),
                "nonzero_fraction": nonzero_fraction,
                "positive_fraction": (
                    sum(value > 0 for value in real) / len(real)
                    if real
                    else 0.0
                ),
                "max_absolute_real_utility": (
                    max(abs(value) for value in real)
                    if real
                    else 0.0
                ),
                "spearman": spearman,
                "ranking": ranking,
                "gate_by_predictor": gate_by_predictor,
                "top_beats_random_probability": ranking[
                    "score_GRA"
                ]["top_beats_random_probability"],
                "linearity_from_previous_step": (
                    self._linearity_summary(observations, step_index)
                ),
            }

        decision_label = self._step_label(self.decision_step_size)
        decision_gate = by_step_size[decision_label][
            "gate_by_predictor"
        ]
        recommended_by_predictor = {
            name: (
                self.decision_step_size
                if decision_gate[name]
                else None
            )
            for name in self.PREDICTOR_KEYS
        }
        return {
            "states": len(self.states),
            "invalid_state_count": len(self.invalid_states),
            "observations": len(observations),
            "candidate_count": self.required_candidates,
            "random_comparisons_per_state": (
                self.required_candidates - 1
            ),
            "gate_probability": self.gate_probability,
            "target_query_ids": list(self.target_query_ids),
            "decision_step_size": self.decision_step_size,
            "decision_gate_by_predictor": decision_gate,
            "by_step_size": by_step_size,
            "recommended_step_size": recommended_by_predictor[
                "positive_gradient_dot"
            ],
            "recommended_step_size_by_predictor": (
                recommended_by_predictor
            ),
            "pair_validation": self._pair_summary(),
        }

    def _save(self):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        payload = {
            "loss_definition": (
                "sum_views(get_loss_mapping_rgbd + "
                "lambda_dnormal * get_loss_normal / 10)"
            ),
            "probe_parameters": ["_xyz", "_scaling"],
            "step_sizes": list(self.step_sizes),
            "decision_step_size": self.decision_step_size,
            "max_states": self.max_states,
            "candidate_count": self.required_candidates,
            "gate_probability": self.gate_probability,
            "trajectory_length": self.trajectory_length,
            "pair_validation": self.pair_validation_active,
            "pair_redundancy_lambda": self.pair_redundancy_lambda,
            "summary": self.summary(),
            "invalid_states": self.invalid_states,
            "states": self.states,
        }
        with open(self.output_path, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)

    def validate_state(
        self,
        backend,
        window_viewpoints,
        before_loss,
        diagnostics,
    ):
        query_id = int(window_viewpoints[0].uid)
        if not self.should_validate(diagnostics, query_id):
            return None
        self.last_query_keyframe_id = query_id
        target_query_id = (
            self.target_query_ids[len(self.states)]
            if self.target_query_ids
            else None
        )
        try:
            before_loss = self._finite_scalar(
                before_loss,
                "window loss before update",
            )
            candidates = self._all_candidates(diagnostics)
            if len(candidates) != self.required_candidates:
                raise ValueError(
                    "validation state does not contain all required "
                    "candidates"
                )
            state = {
                "state_index": len(self.states),
                "attempt_index": (
                    len(self.states) + len(self.invalid_states)
                ),
                "target_query_id": target_query_id,
                "query_keyframe_id": query_id,
                "before_loss": before_loss,
                "observations": [],
                "pair_observations": [],
            }
            for candidate in candidates:
                predictor_values = self._predictor_values(candidate)
                for key, value in predictor_values.items():
                    self._finite_scalar(value, f"candidate {key}")
                gradient_norm, steps = self._real_utility_sweep(
                    backend,
                    window_viewpoints,
                    before_loss,
                    (candidate,),
                )
                state["observations"].append(
                    {
                        "keyframe_id": int(candidate["keyframe_id"]),
                        "prefilter_rank": int(
                            candidate.get("prefilter_rank", 0)
                        ),
                        "support": self._finite_scalar(
                            candidate["support"], "support"
                        ),
                        "reliability": self._finite_scalar(
                            candidate["reliability"], "reliability"
                        ),
                        **predictor_values,
                        "window_gradient_norm": self._finite_scalar(
                            candidate["window_gradient_norm"],
                            "window gradient norm",
                        ),
                        "candidate_gradient_norm_scoring": (
                            self._finite_scalar(
                                candidate["candidate_gradient_norm"],
                                "candidate scoring gradient norm",
                            )
                        ),
                        "candidate_gradient_norm_validation": (
                            gradient_norm
                        ),
                        "steps": steps,
                    }
                )

            if self.pair_validation_active:
                pair_cache = {}
                for role, pair in self._pair_specs(backend, candidates):
                    pair_ids = tuple(
                        sorted(int(item["keyframe_id"]) for item in pair)
                    )
                    if pair_ids not in pair_cache:
                        pair_cache[pair_ids] = self._real_utility_sweep(
                            backend,
                            window_viewpoints,
                            before_loss,
                            pair,
                        )
                    gradient_norm, steps = pair_cache[pair_ids]
                    state["pair_observations"].append(
                        {
                            "role": role,
                            "keyframe_ids": list(pair_ids),
                            "candidate_gradient_norm_validation": (
                                gradient_norm
                            ),
                            "steps": steps,
                        }
                    )

            state["predictor_rankings"] = {
                name: [
                    int(item["keyframe_id"])
                    for item in self._rank_observations(
                        state["observations"], name
                    )
                ]
                for name in self.PREDICTOR_KEYS
            }
            self.states.append(state)
        except (RuntimeError, ValueError) as error:
            self.invalid_states.append(
                {
                    "attempt_index": (
                        len(self.states) + len(self.invalid_states)
                    ),
                    "target_query_id": target_query_id,
                    "query_keyframe_id": query_id,
                    "reason": str(error),
                }
            )
        self._save()
        return self.summary()
