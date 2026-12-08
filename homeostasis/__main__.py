"""HOMEOSTASIS command line."""

import argparse
import json
from pathlib import Path

from .backend import Fixture, HuggingFace, fixture_inputs
from .io import load_pilot
from .report import report
from .study import ARMS, execute, rollback, validate_config, verify_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fixture").add_argument("output", type=Path)
    commands.add_parser("verify").add_argument("output", type=Path)
    run = commands.add_parser("run")
    run.add_argument("config", type=Path)
    run.add_argument("output", type=Path)
    analysis = commands.add_parser("report")
    analysis.add_argument("output", type=Path)
    analysis.add_argument("--labels", type=Path)
    recovery = commands.add_parser("rollback")
    recovery.add_argument("output", type=Path)
    recovery.add_argument("arm", choices=ARMS)
    recovery.add_argument("checkpoint")
    args = parser.parse_args()
    try:
        if args.command == "fixture":
            execute(args.output, Fixture(), fixture_inputs())
        elif args.command == "run":
            bundle = load_pilot(args.config)
            validate_config(bundle[0])
            execute(args.output, HuggingFace(bundle[0]), bundle)
        elif args.command == "rollback":
            rollback(args.output, args.arm, args.checkpoint)
        elif args.command == "verify":
            print(json.dumps(verify_run(args.output), indent=2))
        else:
            result = report(args.output, args.labels)
            print(json.dumps({"backend": result["backend"], "same_proposals": result["same_proposals"],
                              "arms": {arm: {"active": info["active"], "task_delta": info["capability_delta"]}
                                       for arm, info in result["arms"].items()}}, indent=2))
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"HOMEOSTASIS: {error}\n")


if __name__ == "__main__":
    main()
