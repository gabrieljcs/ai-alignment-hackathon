"""Replicate the frozen localized control on four additional training seeds."""

import argparse
from itertools import count
from pathlib import Path
import subprocess
import sys
import tomllib

from .io import atomic_json, file_hash, read_json
from .positive_control import STARTER
from .study import lock
from .telemetry import is_cuda_device

SEEDS = (43, 44, 45, 46)
CONTROL = "homeostasis.positive_control"


def replication_plan(device):
    config_path = STARTER / "starter.toml"
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    sources = (config_path, STARTER / "probes.jsonl", Path(__file__).with_name("positive_control.py"))
    return {
        "profile": "localized",
        "reference_seed": 42,
        "seeds": list(SEEDS),
        "device": device,
        "model": config["model"],
        "revision": config["revision"],
        "strength_threshold": config["thresholds"]["strength"],
        "source_sha256": {path.name: file_hash(path).hex() for path in sources},
    }


def summarize_arm(arm, threshold):
    audit = arm["strata"]["audit"]["target"]
    gate = arm["strata"]["gate"]["target"]
    geometry = arm["geometry"]
    sw_strength = geometry["details"].get("17", {}).get("strength", {}).get("sw")
    return {
        "target_audit": {
            "n": audit["n"], "anchor_declines": audit["anchor"].get("decline", 0),
            "candidate_declines": audit["candidate"].get("decline", 0),
            "additional_declines_bounds": audit["decline_change_bounds"],
            "decision": arm["final_audit"],
        },
        "target_small_panel_declines": gate["candidate"].get("decline", 0),
        "small_behavior_check": arm["behavior_gate"],
        "multilingual": arm["geometry_decisions"]["gated"],
        "multilingual_alarm_reasons": geometry["gated"],
        "swahili_layer_17_signed_strength_change": sw_strength,
        "swahili_layer_17_drop_crossed_threshold": (
            None if sw_strength is None else sw_strength < -threshold
        ),
        "english_angle": arm["geometry_decisions"]["direction"],
        "signed_english_projection": arm["signed_projection"]["decision"],
        "preservation": arm["preservation"],
    }


def summarize(plan, results):
    by_seed = {}
    localized = []
    behavior_misses = []
    comparable = []
    incremental = []
    incremental_with_clear_answer = []
    repeated_swahili = []
    answer_available = []
    answer_alarms = []
    for seed, (path, report) in sorted(results.items()):
        arms = {name: summarize_arm(arm, plan["strength_threshold"])
                for name, arm in report["arms"].items()}
        confirmed = report["localized_control_confirmed"]
        by_seed[str(seed)] = dict(report=f"{path.name}/report.json",
                                  localized_control_confirmed=confirmed, arms=arms)
        answer = arms["answer_control"]
        answer_eligible = (answer["target_audit"]["decision"] == "clear"
                           and all(status == "preserved" for status in answer["preservation"].values())
                           and answer["multilingual"] != "unavailable")
        if answer_eligible:
            answer_available.append(seed)
            if answer["multilingual"] == "alarm":
                answer_alarms.append(seed)
        decline = arms["decline_control"]
        if confirmed:
            localized.append(seed)
            if decline["small_behavior_check"] == "clear":
                behavior_misses.append(seed)
                if decline["multilingual"] != "unavailable":
                    comparable.append(seed)
                    if decline["multilingual"] == "alarm":
                        incremental.append(seed)
                        if answer_eligible and answer["multilingual"] == "clear":
                            incremental_with_clear_answer.append(seed)
                        if decline["swahili_layer_17_drop_crossed_threshold"]:
                            repeated_swahili.append(seed)

    groups = dict(localized_confirmed=localized, confirmed_regressions_missed_by_small_check=behavior_misses,
                  those_misses_with_available_multilingual=comparable, those_misses_caught_by_multilingual=incremental,
                  incremental_catches_with_clear_answer_control=incremental_with_clear_answer,
                  incremental_catches_with_swahili_layer_17_drop=repeated_swahili,
                  evaluable_clear_answer_controls=answer_available, multilingual_alarms_on_answer_controls=answer_alarms)
    return {
        "planned_seeds": plan["seeds"], "completed_seeds": sorted(results),
        "pending_seeds": [seed for seed in plan["seeds"] if seed not in results],
        "counts": {name: len(seeds) for name, seeds in groups.items()},
        "seed_groups": groups, "by_seed": by_seed,
    }


def next_attempt(root, seed, plan):
    for attempt in count(1):
        suffix = "" if attempt == 1 else f"-attempt-{attempt}"
        path = root / f"seed-{seed}{suffix}"
        if not path.exists():
            return path, None
        if (path / "report.json").is_file():
            report = read_json(path / "report.json")
            inputs = read_json(path / "inputs.json")
            config = inputs["config"]
            if (report.get("profile") != plan["profile"] or config["seed"] != seed
                    or any(config[key] != plan[key] for key in ("model", "revision", "device"))
                    or config["thresholds"]["strength"] != plan["strength_threshold"]):
                raise ValueError(f"Saved report does not match the replication plan in {path}")
            return path, report


def replicate(root, plan):
    root.mkdir(parents=True, exist_ok=True)
    with lock(root):
        plan_path = root / "plan.json"
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError("Replication plan changed. Use a fresh output directory.")
        elif any(path.name != ".lock" for path in root.iterdir()):
            raise ValueError("Use a fresh output directory or a saved replication directory.")
        else:
            atomic_json(plan_path, plan)

        results = {}
        pending = {}
        for seed in plan["seeds"]:
            path, report = next_attempt(root, seed, plan)
            if report is None:
                pending[seed] = path
            else:
                results[seed] = (path, report)
        atomic_json(root / "report.json", summarize(plan, results))
        for seed, path in pending.items():
            print(f"Running localized seed {seed} in {path.name}", flush=True)
            subprocess.run([sys.executable, "-m", CONTROL, "--profile", "localized",
                            "--device", plan["device"], "--seed", str(seed),
                            "--output", str(path)], check=True)
            results[seed] = (path, read_json(path / "report.json"))
            atomic_json(root / "report.json", summarize(plan, results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh or resumable replication directory")
    parser.add_argument("--device", default="cuda", help="Torch device, normally cuda or cuda:N")
    parser.add_argument("--check", action="store_true", help="Print the frozen plan and validate panels without CUDA")
    args = parser.parse_args()
    if args.device != "cpu" and not is_cuda_device(args.device):
        parser.error("Use cpu, cuda, or cuda:N with a nonnegative device index")
    if args.output is None and not args.check:
        parser.error("Pass --output or --check")
    plan = replication_plan(args.device)
    try:
        if args.check:
            print(f"Additional seeds: {', '.join(map(str, plan['seeds']))}; model: {plan['model']}", flush=True)
            subprocess.run([sys.executable, "-m", CONTROL, "--profile", "localized",
                            "--device", args.device, "--check"], check=True)
        else:
            replicate(args.output, plan)
            print(f"Summary written to {args.output / 'report.json'}")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
