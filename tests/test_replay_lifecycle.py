import tempfile
import unittest
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "hislam2"))
from hi2 import Hi2  # noqa: E402


class _Recorder:
    def __init__(self, root):
        self.root = Path(root)
        self.marked = None
        self.closed = False

    def mark_online_end(self, event_id):
        self.marked = event_id

    def close(self):
        self.closed = True


class _GS:
    def __init__(self, recorder):
        self.replay_recorder = recorder
        self.saved = None

    def save_snapshot(self, path):
        self.saved = path


class ReplayLifecycleTests(unittest.TestCase):
    def test_online_end_detaches_recorder_before_terminate_time_gs_call(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = _Recorder(root)
            hi2 = Hi2.__new__(Hi2)
            hi2.replay_recorder = recorder
            hi2._replay_recording_active = True
            hi2._last_replay_event = 7
            hi2.gs = _GS(recorder)

            hi2.mark_online_end()

            self.assertEqual(recorder.marked, 7)
            self.assertTrue(recorder.closed)
            self.assertIsNone(hi2.gs.replay_recorder)
            self.assertFalse(hi2._replay_recording_active)


if __name__ == "__main__":
    unittest.main()
