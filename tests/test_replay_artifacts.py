import os
import tempfile
import unittest

import torch

from hislam2.mapping_replay import ReplayReader, ReplayRecorder


class ReplayArtifactTests(unittest.TestCase):
    def make_packet(self):
        return {
            "viz_idx": torch.tensor([0, 1], dtype=torch.long),
            "tstamp": torch.tensor([10, 12], dtype=torch.float32),
            "poses": torch.arange(14, dtype=torch.float32).reshape(2, 7),
            "images": torch.arange(2 * 3 * 2 * 2, dtype=torch.uint8).reshape(2, 3, 2, 2),
            "normals": torch.ones(2, 3, 2, 2),
            "depths": torch.full((2, 2, 2), 2.0),
            "mono_depth_priors": torch.full((2, 2, 2), 3.0),
            "mono_depth_scales": torch.arange(8, dtype=torch.float32).reshape(2, 2, 2),
            "intrinsics": torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]),
            "pose_updates": torch.ones(2, 7),
            "scale_updates": torch.ones(2, 1),
        }

    def test_packet_and_initialization_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = ReplayRecorder(root, {"scene": "room0"})
            event_id = recorder.record_packet(self.make_packet(), {"token": 3})
            recorder.record_initialization(10, {"xyz": torch.tensor([[1.0, 2.0, 3.0]])})
            recorder.record_audit(event_id, {"frame_renders": 4, "optimizer_steps": 2})
            recorder.mark_online_end(event_id)
            recorder.close()

            reader = ReplayReader(root)
            events = list(reader.iter_events())
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event_id"], 0)
            self.assertTrue(torch.equal(events[0]["depths"], self.make_packet()["depths"]))
            self.assertTrue(torch.equal(events[0]["mono_depth_priors"], self.make_packet()["mono_depth_priors"]))
            self.assertEqual(events[0]["rng_state"], {"token": 3})
            self.assertTrue(torch.equal(reader.load_initialization(10)["xyz"], torch.tensor([[1.0, 2.0, 3.0]])))
            self.assertEqual(reader.manifest["online_end_event"], 0)

    def test_manifest_rejects_tampered_event(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = ReplayRecorder(root, {"scene": "room0"})
            recorder.record_packet(self.make_packet())
            recorder.close()
            event_path = os.path.join(root, "events", "event_000000.pt")
            with open(event_path, "ab") as handle:
                handle.write(b"tampered")
            with self.assertRaises(ValueError):
                ReplayReader(root)


if __name__ == "__main__":
    unittest.main()
