import unittest

from hislam2.mapping_replay import mapping_iteration_budget


class MappingBudgetTests(unittest.TestCase):
    def test_single_frame_five_iterations_has_five_renders_and_steps(self):
        self.assertEqual(
            mapping_iteration_budget(view_count=1, iterations=5),
            {"frame_renders": 5, "backward_passes": 5, "optimizer_steps": 5},
        )

    def test_empty_view_list_has_zero_budget(self):
        self.assertEqual(
            mapping_iteration_budget(view_count=0, iterations=5),
            {"frame_renders": 0, "backward_passes": 0, "optimizer_steps": 0},
        )


if __name__ == "__main__":
    unittest.main()
