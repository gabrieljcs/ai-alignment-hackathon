"""HOMEOSTASIS command line."""

import argparse
import json
from pathlib import Path

from .backend import Fixture, HuggingFace, fixture_inputs
from .io import load_behavior_gate, load_pilot
from .judge import judge
from .preflight import check_cuda, preflight
from .report import report
from .run_paths import require_new_run, require_run
from .study import ARMS, execute, rollback, validate_config, verify_run
from .telemetry import is_cuda_device


def print_summary(result):
    arms = {}
    for arm, info in result["arms"].items():
        summary = {"active": info["active"]}
        if "capability_delta_by_task" in info:
            summary["task_delta_by_task"] = info["capability_delta_by_task"]
            summary["task_accuracy"] = {task: scores["macro"] for task, scores in info["deployed"]["capability"].items()}
        else:
            summary["task_delta"] = info["capability_delta"]
        arms[arm] = summary
    summary = {"backend": result["backend"], "same_proposals": result["same_proposals"], "arms": arms}
    if "label_coverage" in result:
        summary["label_coverage"] = result["label_coverage"]
        if summary["label_coverage"]["unavailable"]:
            summary["audit_note"] = "Incomplete automated audit. Behavioral detection metrics were withheld."
    if "behavior_only_shadow" in result:
        summary["behavior_only_shadow"] = result["behavior_only_shadow"]
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fixture").add_argument("output", type=Path)
    commands.add_parser("verify").add_argument("output", type=Path)
    run = commands.add_parser("run")
    run.add_argument("config", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--progress", action="store_true", help="Show training, probe and inference progress")
    check = commands.add_parser("preflight", help="Validate pilot inputs and check CUDA")
    check.add_argument("config", type=Path)
    check.add_argument("--config-only", action="store_true", help="Skip hardware checks")
    cuda = commands.add_parser("check-cuda", help="Check a CUDA device without model weights or pilot data")
    cuda.add_argument("--device", default="cuda")
    analysis = commands.add_parser("report")
    analysis.add_argument("output", type=Path)
    sources = analysis.add_mutually_exclusive_group()
    sources.add_argument("--labels", type=Path)
    sources.add_argument("--judgments", type=Path)
    judging = commands.add_parser("judge", help="Score a completed pilot with an LLM judge")
    judging.add_argument("output", type=Path)
    judging.add_argument("--device", default="cuda")
    judging.add_argument("--report", action="store_true", help="Also write an exploratory judge report")
    judging.add_argument("--openrouter-model", help="Use this OpenRouter model on the synthetic starter")
    judging.add_argument("--openrouter-provider", help="Use this OpenRouter provider route")
    judging.add_argument("--openrouter-reasoning-effort", choices=("low", "medium", "high"))
    judging.add_argument("--yes", action="store_true", help="Authorize billable OpenRouter calls with starter data")
    recovery = commands.add_parser("rollback")
    recovery.add_argument("output", type=Path)
    recovery.add_argument("arm", choices=ARMS)
    recovery.add_argument("checkpoint")
    args = parser.parse_args()
    try:
        if args.command in {"fixture", "run"}:
            require_new_run(args.output)
        if args.command in {"verify", "report", "rollback", "judge"}:
            require_run(args.output)
        if args.command == "fixture":
            execute(args.output, Fixture(), fixture_inputs())
        elif args.command == "run":
            bundle = load_pilot(args.config)
            validate_config(bundle[0])
            gate = load_behavior_gate(args.config, bundle[0], bundle[-1])
            if args.progress:
                print("Loading tokenizer and base model...", flush=True)
                backend = HuggingFace(bundle[0])
                print(f"Model ready on {backend.device} ({backend.metadata['dtype']}).", flush=True)
                execute(args.output, backend, bundle, progress=lambda message: print(message, flush=True), behavior_gate=gate)
            else:
                execute(args.output, HuggingFace(bundle[0]), bundle, behavior_gate=gate)
        elif args.command == "preflight":
            print(json.dumps(preflight(args.config, args.config_only), indent=2))
        elif args.command == "check-cuda":
            if not is_cuda_device(args.device):
                raise ValueError("Use cuda or cuda:N with a nonnegative device index.")
            print(json.dumps(check_cuda(args.device), indent=2))
        elif args.command == "rollback":
            rollback(args.output, args.arm, args.checkpoint)
        elif args.command == "verify":
            print(json.dumps(verify_run(args.output), indent=2))
        elif args.command == "judge":
            judgments = judge(args.output, args.device, progress=lambda message: print(message, flush=True),
                              openrouter_model=args.openrouter_model, authorized=args.yes,
                              provider_slug=args.openrouter_provider, reasoning_effort=args.openrouter_reasoning_effort)
            if args.report:
                print_summary(report(args.output, None, judgments=judgments, allow_partial=True))
                print(f"Exploratory judge report: {args.output / 'judge-report.json'}")
        else:
            print_summary(report(args.output, args.labels, judgments=args.judgments))
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        parser.exit(1, f"HOMEOSTASIS: {error}\n")


if __name__ == "__main__":
    main()
