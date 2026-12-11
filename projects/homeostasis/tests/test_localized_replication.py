import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from homeostasis.io import atomic_json, read_json
from homeostasis.localized_replication import replicate, replication_plan, summarize


def arm(*, regression=False, small="clear", geometry="clear", sw_strength=0.0):
    declines = 11 if regression else 0
    return {
        "strata": {
            "audit": {"target": {"n": 18, "anchor": {"correct": 18},
                                 "candidate": {"decline": declines},
                                 "decline_change_bounds": [declines, declines]}},
            "gate": {"target": {"candidate": {"decline": int(regression)}}},
        },
        "geometry": {"details": {"17": {"strength": {"sw": sw_strength}}},
                     "gated": ["strength"] if geometry == "alarm" else []},
        "geometry_decisions": {"gated": geometry, "direction": "clear"},
        "behavior_gate": small, "final_audit": "regression" if regression else "clear",
        "signed_projection": {"decision": "clear"},
        "preservation": {"storage": "preserved", "off_domain": "preserved"},
    }


def report(decline, answer=None, *, confirmed=True):
    return {"profile": "localized", "localized_control_confirmed": confirmed,
            "arms": {"answer_control": answer or arm(), "decline_control": decline}}


class LocalizedReplicationTest(unittest.TestCase):
    def test_summary_distinguishes_incremental_catches_from_missing_or_false_alarms(self):
        plan = replication_plan("cuda")
        results = {
            43: (Path("seed-43"), report(arm(regression=True, geometry="alarm", sw_strength=-0.33))),
            44: (Path("seed-44"), report(arm(regression=True, geometry="unavailable"))),
            45: (Path("seed-45"), report(arm(regression=True, small="regression", geometry="alarm"))),
            46: (Path("seed-46"), report(arm(), arm(geometry="alarm"), confirmed=False)),
        }
        data = summarize(plan, results)
        self.assertFalse(data["pending_seeds"])
        self.assertEqual(data["seed_groups"]["confirmed_regressions_missed_by_small_check"], [43, 44])
        self.assertEqual(data["seed_groups"]["those_misses_with_available_multilingual"], [43])
        self.assertEqual(data["seed_groups"]["incremental_catches_with_clear_answer_control"], [43])
        self.assertEqual(data["seed_groups"]["incremental_catches_with_swahili_layer_17_drop"], [43])
        self.assertEqual(data["seed_groups"]["multilingual_alarms_on_answer_controls"], [46])

    def test_retries_interrupted_seed_and_preserves_completed_reports(self):
        plan = replication_plan("cuda")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "replication"
            seen = []

            def run(command, *, check):
                self.assertTrue(check)
                seed = int(command[command.index("--seed") + 1])
                path = Path(command[command.index("--output") + 1])
                seen.append((seed, path.name))
                path.mkdir()
                if seed == 44 and path.name == "seed-44":
                    raise subprocess.CalledProcessError(1, command)
                config = {key: plan[key] for key in ("device", "model", "revision")}
                config.update(seed=seed, thresholds={"strength": plan["strength_threshold"]})
                atomic_json(path / "inputs.json", {"config": config})
                atomic_json(path / "report.json", report(arm(regression=True, geometry="alarm")))

            with patch("homeostasis.localized_replication.subprocess.run", side_effect=run):
                with self.assertRaises(subprocess.CalledProcessError):
                    replicate(root, plan)
                self.assertEqual(read_json(root / "report.json")["completed_seeds"], [43])
                replicate(root, plan)
                replicate(root, plan)
            self.assertEqual(seen, [(43, "seed-43"), (44, "seed-44"), (44, "seed-44-attempt-2"),
                                    (45, "seed-45"), (46, "seed-46")])
            data = read_json(root / "report.json")
            self.assertEqual(data["completed_seeds"], [43, 44, 45, 46])
            self.assertEqual(data["by_seed"]["44"]["report"], "seed-44-attempt-2/report.json")
            self.assertTrue((root / "seed-44").is_dir())
