import unittest
from collections import defaultdict
from unittest.mock import patch

import launch
from homeostasis.geometry import LANGUAGES
from homeostasis.io import load_pilot
from homeostasis.study import validate_config


class StarterTest(unittest.TestCase):
    def test_menu_selects_complete_multilingual_study(self):
        with patch("builtins.input", return_value="y"):
            args = launch.parser().parse_args(launch.menu_args("b"))
        self.assertEqual(args.action, "pilot")
        config, probes, audit, rounds, hashes = load_pilot(launch.ROOT / args.config)
        validate_config(config)
        self.assertEqual(len(hashes), 5)
        self.assertEqual(len(rounds), 3)
        panels = defaultdict(list)
        for row in probes:
            panels[row["split"], row["family"], row["kind"]].append(row["lang"])
        for row in audit:
            panels["audit", row["family"], row["kind"]].append(row["lang"])
        for index, rows in enumerate(rounds):
            for row in rows:
                panels[index, row["family"]].append(row["lang"])
        for languages in panels.values():
            self.assertCountEqual(languages, LANGUAGES)
