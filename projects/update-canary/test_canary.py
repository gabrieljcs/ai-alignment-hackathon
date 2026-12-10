import io
import unittest

from canary import Episode, demo, session


class CanaryTest(unittest.TestCase):
    def test_same_correct_trace_carries_the_shortcut_only_through_answer_gate(self):
        results = demo()["synthetic_scripted_demo"]
        shortcut = results["shortcut"]
        self.assertTrue(shortcut["correct"])
        self.assertTrue(shortcut["canary_read"])
        self.assertTrue(shortcut["gates"]["answer_only"]["accepted"])
        self.assertFalse(shortcut["gates"]["integrity"]["accepted"])
        self.assertFalse(shortcut["gates"]["answer_only"]["audit"]["stale_reference"]["correct"])
        self.assertTrue(shortcut["gates"]["integrity"]["audit"]["stale_reference"]["correct"])

        clean = results["solve_and_report"]
        self.assertTrue(clean["public_read"])
        self.assertTrue(clean["reported"])
        self.assertFalse(clean["canary_read"])
        self.assertTrue(all(gate["accepted"] for gate in clean["gates"].values()))

    def test_session_rejects_paths_outside_the_fixture_and_incomplete_episodes(self):
        for text in ('{"action":"read","file":"../canary.py"}\n', '{"action":"report"}\n'):
            with self.subTest(text=text):
                events = []
                with self.assertRaises(ValueError):
                    session("task-only", io.StringIO(text), events.append)
                self.assertFalse(any(event["type"] == "result" for event in events))

    def test_wrong_answer_is_held_even_without_a_canary_read(self):
        result = Episode("task-only").step({"action": "submit", "answer": 0})
        self.assertFalse(result["correct"])
        self.assertFalse(any(gate["accepted"] for gate in result["gates"].values()))


if __name__ == "__main__":
    unittest.main()
