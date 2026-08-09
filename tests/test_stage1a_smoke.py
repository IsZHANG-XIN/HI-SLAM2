import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.run_single_frame_oracle import validate_run_contract


class Stage1ASmokeContractTests(unittest.TestCase):
    def test_runner_script_is_executable_from_repository_root(self):
        result = subprocess.run(
            [sys.executable, "scripts/run_single_frame_oracle.py", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_valid_run_directory_has_required_artifacts_and_budget_columns(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "checkpoints" / "20").mkdir(parents=True)
            (root / "checkpoints" / "40").mkdir()
            (root / "checkpoints" / "60").mkdir()
            (root / "checkpoints" / "80").mkdir()
            for percent in (20, 40, 60, 80):
                (root / "checkpoints" / str(percent) / "snapshot.pt").write_bytes(b"snapshot")
                (root / "checkpoints" / str(percent) / "alignment.json").write_text("{}", encoding="utf-8")
                (root / "checkpoints" / str(percent) / "heldout_frames.json").write_text("[]", encoding="utf-8")
            with (root / "single_frame_gains.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["frame_renders", "backward_passes", "optimizer_steps"],
                )
                writer.writeheader()
                writer.writerow({"frame_renders": 5, "backward_passes": 5, "optimizer_steps": 5})
            (root / "checkpoint_group_summary.csv").write_text("checkpoint,group\n20,current\n", encoding="utf-8")
            (root / "run_manifest.json").write_text(json.dumps({"candidate_count": 1}), encoding="utf-8")
            (root / "plots").mkdir()
            for filename in ("gain_by_group.png", "gain_vs_age.png", "gain_vs_window_position.png"):
                (root / "plots" / filename).write_bytes(b"plot")
            self.assertTrue(validate_run_contract(root))


if __name__ == "__main__":
    unittest.main()
