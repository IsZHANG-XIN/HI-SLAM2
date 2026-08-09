import sys
import types
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hislam2"))
sys.modules.setdefault("open3d", types.ModuleType("open3d"))
plyfile = types.ModuleType("plyfile")
plyfile.PlyData = object
plyfile.PlyElement = object
sys.modules.setdefault("plyfile", plyfile)
simple_knn = types.ModuleType("simple_knn")
simple_knn_c = types.ModuleType("simple_knn._C")
simple_knn_c.distCUDA2 = lambda value: value
simple_knn._C = simple_knn_c
sys.modules.setdefault("simple_knn", simple_knn)
sys.modules.setdefault("simple_knn._C", simple_knn_c)

from gaussian.scene.gaussian_model import GaussianModel


def make_cpu_model():
    model = object.__new__(GaussianModel)
    model._xyz = nn.Parameter(torch.tensor([[1.0, 2.0, 3.0]]))
    model._features_dc = nn.Parameter(torch.ones(1, 1, 3))
    model._features_rest = nn.Parameter(torch.zeros(1, 0, 3))
    model._opacity = nn.Parameter(torch.zeros(1, 1))
    model._scaling = nn.Parameter(torch.zeros(1, 3))
    model._rotation = nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    model.max_sh_degree = 0
    model.isotropic = False
    model.max_radii2D = torch.tensor([0.2])
    model.xyz_gradient_accum = torch.tensor([[0.3]])
    model.denom = torch.tensor([[1.0]])
    model.unique_kfIDs = torch.tensor([7], dtype=torch.int32)
    model.n_obs = torch.tensor([2], dtype=torch.int32)
    model.active_sh_degree = 0
    model.percent_dense = 0.01
    model.spatial_lr_scale = 6.0
    model.lr_init = 0.1
    model.lr_final = 0.01
    model.max_steps = 2000
    groups = [
        {"params": [model._xyz], "lr": 0.1, "name": "xyz"},
        {"params": [model._features_dc], "lr": 0.2, "name": "f_dc"},
        {"params": [model._features_rest], "lr": 0.3, "name": "f_rest"},
        {"params": [model._opacity], "lr": 0.4, "name": "opacity"},
        {"params": [model._scaling], "lr": 0.5, "name": "scaling"},
        {"params": [model._rotation], "lr": 0.6, "name": "rotation"},
    ]
    model.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
    return model


class SnapshotSchemaTests(unittest.TestCase):
    def test_training_state_round_trip_restores_parameters_and_optimizer(self):
        model = make_cpu_model()
        loss = sum(
            parameter.sum()
            for group in model.optimizer.param_groups
            for parameter in group["params"]
        )
        loss.backward()
        model.optimizer.step()
        state = model.capture_training_state()

        model._xyz.data.zero_()
        model.unique_kfIDs.zero_()
        model.restore_training_state(state)

        self.assertTrue(torch.equal(model._xyz.detach(), state["parameters"]["xyz"]))
        self.assertTrue(torch.equal(model.unique_kfIDs, state["unique_kfIDs"]))
        self.assertEqual(len(model.optimizer.state), 6)

    def test_training_state_contains_densification_fields(self):
        state = make_cpu_model().capture_training_state()
        for key in ("max_radii2D", "xyz_gradient_accum", "denom", "unique_kfIDs", "n_obs"):
            self.assertIn(key, state)


if __name__ == "__main__":
    unittest.main()
