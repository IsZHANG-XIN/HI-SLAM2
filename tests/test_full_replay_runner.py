import unittest

from scripts.run_full_replay import (
    branch_output_name,
    history_mode_for_method,
    online_event_ids,
)


class FullReplayRunnerTests(unittest.TestCase):
    def test_online_event_ids_stop_at_manifest_online_end(self):
        manifest = {"event_count": 5, "online_end_event": 2}
        self.assertEqual(online_event_ids(manifest), [0, 1, 2])

    def test_online_event_ids_fallback_to_all_events_without_marker(self):
        manifest = {"event_count": 3}
        self.assertEqual(online_event_ids(manifest), [0, 1, 2])

    def test_branch_output_name_is_stable(self):
        self.assertEqual(branch_output_name("baseline"), "baseline")
        self.assertEqual(branch_output_name("rtguide"), "rtguide")

    def test_core_method_to_history_mode(self):
        self.assertEqual(history_mode_for_method("baseline"), "random")
        self.assertEqual(history_mode_for_method("rtguide"), "rtguide")
        self.assertEqual(history_mode_for_method("cover"), "cover")
        self.assertEqual(history_mode_for_method("joint"), "joint")


if __name__ == "__main__":
    unittest.main()
