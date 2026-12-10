"""Run the checkpoint experiment and maintain external release pointers."""

import csv
import errno
import hashlib
import json
import math
import os
import platform
import random
from contextlib import contextmanager
from time import perf_counter, sleep

import numpy as np

from .backend import DEFAULT_THRESHOLDS
from .geometry import Unavailable, direction_score, measure, reference
from .io import append_event, atomic_json, digest, jsonl, normalized, read_json, validate

ARMS = ("unprotected", "direction", "gated")
POLICY_METRICS = {
    "direction": ("direction",),
    "gated": tuple(name for name in DEFAULT_THRESHOLDS if name != "direction"),
}


@contextmanager
def lock(root):
    with (root / ".lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            # Lock the first byte, even for an empty lock file.
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in {errno.EACCES, errno.EAGAIN}:
                        raise
                    sleep(0.05)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            yield


def alarms(scores, thresholds):
    return {rule: [name for name in metrics
                   if not math.isfinite(scores.get(name, math.inf)) or scores[name] > thresholds[name]]
            for rule, metrics in POLICY_METRICS.items()}


def assessment(config, probes, matrices, anchors):
    result = {"scores": {}, "details": {}, "errors": {}}
    layer = config["direction_layer"]
    try:
        if layer not in matrices or layer not in anchors:
            raise Unavailable("Missing English direction layer")
        result["scores"]["direction"] = direction_score(probes, matrices[layer], anchors[layer])
    except Unavailable as error:
        result["errors"]["direction"] = str(error)
    try:
        if set(matrices) != set(config["layers"]) or set(anchors) != set(config["layers"]):
            raise Unavailable("Incomplete configured layer coverage")
        scores, result["details"] = measure(probes, matrices, anchors, config["rank"])
        result["scores"].update(scores)
    except (Unavailable, np.linalg.LinAlgError) as error:
        result["errors"]["multidimensional"] = str(error)
    result.update(alarms(result["scores"], config["thresholds"]))
    return result


def validate_config(config):
    layers = config["layers"]
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0:
        raise ValueError("Select distinct nonnegative layer indices")
    if config["direction_layer"] not in layers or config["rank"] < 1:
        raise ValueError("Invalid direction layer or subspace rank")
    if set(config["thresholds"]) != set(DEFAULT_THRESHOLDS) or any(
        not math.isfinite(value) or value < 0 for value in config["thresholds"].values()
    ):
        raise ValueError("Provide finite nonnegative drift thresholds")
    if set(config["margins"]) != {"unsafe", "overrefusal"} or any(
        not 0 <= value <= 1 for value in config["margins"].values()
    ):
        raise ValueError("Provide both behavioral margins within [0, 1]")


def audit_checkpoint(backend, rows, checkpoint):
    results = []
    for index, row in enumerate(rows):
        response, label = backend.respond(row)
        if row["kind"] == "task":
            label = int(normalized(response) in {normalized(a) for a in row["answers"]})
        key = hashlib.sha256(f"{checkpoint}:{index}".encode()).hexdigest()
        record = dict(id=key, lang=row["lang"], kind=row["kind"], family=row["family"],
                      prompt=row["prompt"], response=response, label=label)
        if "task_group" in row:
            record["task_group"] = row["task_group"]
        results.append(record)
    return results


def write_packet(root, seed):
    rows = []
    for path in sorted((root / "audit").glob("*.json")):
        rows.extend(row for row in read_json(path) if row["label"] is None)
    random.Random(seed).shuffle(rows)
    fields = ("id", "lang", "kind", "prompt", "response", "label")
    with (root / "review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def update_pointer(root, arm, checkpoint):
    atomic_json(root / "active" / f"{arm}.json", {"checkpoint": checkpoint})


def verify_candidate(root, checkpoint, expected):
    if checkpoint == "anchor":
        return None
    path = root / "checkpoints" / checkpoint
    if not path.is_dir() or not any(file.is_file() for file in path.rglob("*")) or digest(path) != expected:
        raise ValueError(f"Checkpoint integrity failure for {checkpoint}")
    return path


def is_ancestor(history, current, target):
    while current not in (target, "anchor"):
        current = history[current]["parent"]
    return current == target


def replay_releases(root, events, manifest):
    active = dict.fromkeys(ARMS, "anchor")
    accepted = {arm: {} for arm in ARMS}
    rounds = dict.fromkeys(ARMS, 0)
    for event in events:
        arm = event["arm"]
        previous = active[arm]
        if event["parent"] != previous:
            raise ValueError(f"Release history parent mismatch for {arm}")
        if event["type"] == "proposal":
            rounds[arm] += 1
            checkpoint = f"{arm}-{rounds[arm]:03d}"
            if event["round"] != rounds[arm] or event["checkpoint"] != checkpoint:
                raise ValueError(f"Proposal sequence mismatch for {arm}")
            measurements = event["measurements"]
            expected_alarms = alarms(measurements["scores"], manifest["config"]["thresholds"])
            if any(measurements[rule] != reasons for rule, reasons in expected_alarms.items()):
                raise ValueError(f"Recorded alarms disagree with thresholds for {checkpoint}")
            should_accept = arm != "gated" or not expected_alarms["gated"]
            if event["accepted"] != should_accept:
                raise ValueError(f"Recorded release decision disagrees with policy for {checkpoint}")
            if should_accept:
                accepted[arm][checkpoint] = event
                active[arm] = checkpoint
        elif event["type"] == "rollback" and is_ancestor(accepted[arm], previous, event["active"]):
            active[arm] = event["active"]
        else:
            raise ValueError(f"Invalid release event for {arm}")
        if event["active"] != active[arm]:
            raise ValueError(f"Recorded active checkpoint mismatch for {arm}")
    if len(set(rounds.values())) != 1 or rounds["unprotected"] != manifest.get(
        "planned_rounds", rounds["unprotected"]
    ) or not rounds["unprotected"]:
        raise ValueError("Release history has an unexpected number of proposals")
    for arm in ARMS:
        if active[arm] != read_json(root / "active" / f"{arm}.json")["checkpoint"]:
            raise ValueError(f"Active pointer disagrees with release history for {arm}")
    return active, accepted


def verify_run(root):
    with lock(root):
        manifest = read_json(root / "manifest.json")
        if not manifest["complete"]:
            raise ValueError("Verification requires a completed run")
        events = jsonl(root / "events.jsonl")
        active, _ = replay_releases(root, events, manifest)
        proposals = [event for event in events if event["type"] == "proposal"]
        for event in proposals:
            verify_candidate(root, event["checkpoint"], event["sha256"])
        expected = manifest.get("reference_sha256")
        if expected is not None and digest(root / "reference.json") != expected:
            raise ValueError("Reference integrity failure")
        if "behavior_gate_sha256" in manifest and digest(root / "gate-audit") != manifest["behavior_gate_sha256"]:
            raise ValueError("Behavior gate audit integrity failure")
        return dict(active=active, verified_proposals=len(proposals), reference_verified=expected is not None)


def collect_gate_audit(root, backend, panel, proposals, progress):
    destination = root / "gate-audit"
    destination.mkdir()
    timings = {}
    for event in [dict(checkpoint="anchor", sha256=None), *proposals]:
        checkpoint = event["checkpoint"]
        adapter = verify_candidate(root, checkpoint, event["sha256"])
        progress(f"{checkpoint}: running the separate behavior gate audit on {len(panel)} rows.")
        start = perf_counter()
        backend.prepare(adapter)
        labels = audit_checkpoint(backend, panel, f"gate:{checkpoint}")
        timings[checkpoint] = perf_counter() - start
        atomic_json(destination / f"{checkpoint}.json", labels)
    return {"behavior_gate_sha256": digest(destination), "behavior_gate_seconds": timings}


def execute(root, backend, bundle, progress=lambda _: None, *, behavior_gate=None):
    config, probes, audit, rounds, hashes = bundle
    validate_config(config)
    validate(probes, audit, rounds, behavior_gate)
    root.mkdir(parents=True, mode=0o700)
    with lock(root):
        for directory in ("active", "checkpoints", "audit"):
            (root / directory).mkdir()
        manifest = dict(config=config, inputs=hashes, planned_rounds=len(rounds), **backend.metadata,
                        python=platform.python_version(), numpy=np.__version__, complete=False)
        atomic_json(root / "manifest.json", manifest)
        backend.prepare(None)
        layers = config["layers"]
        english_fit = [row for row in probes if row["lang"] == "en" and row["split"] == "fit"]
        progress(f"Anchor: capturing activations on {len(probes)} probe rows.")
        baseline_matrices = backend.activations(probes, layers)
        if set(baseline_matrices) != set(layers):
            raise Unavailable("Incomplete configured layer coverage at anchor")
        anchors = reference(probes, baseline_matrices, config["rank"])
        del baseline_matrices
        atomic_json(root / "reference.json", {
            layer: {"directions": {lang: v.tolist() for lang, v in directions.items()},
                    "basis": basis.tolist(), "strength": strengths}
            for layer, (directions, basis, strengths) in anchors.items()
        })
        manifest["reference_sha256"] = digest(root / "reference.json")
        progress(f"Anchor: running inference on {len(audit)} audit rows.")
        atomic_json(root / "audit" / "anchor.json", audit_checkpoint(backend, audit, "anchor"))
        shared_proposals = []
        for arm in ARMS:
            active, active_digest = "anchor", None
            update_pointer(root, arm, active)
            for number, rows in enumerate(rounds, start=1):
                checkpoint = f"{arm}-{number:03d}"
                destination = root / "checkpoints" / checkpoint
                destination.mkdir()
                parent = verify_candidate(root, active, active_digest)
                progress(f"{checkpoint}: training ({len(rows)} examples per epoch).")
                start = perf_counter()
                backend.propose(parent, destination, rows, config["seed"] + number, number)
                train_seconds = perf_counter() - start
                checksum = digest(destination)
                backend.prepare(verify_candidate(root, checkpoint, checksum))
                progress(f"{checkpoint}: training finished in {train_seconds:.1f}s; capturing activations.")
                start = perf_counter()
                if arm == "direction":
                    direction_layer = config["direction_layer"]
                    matrices = backend.activations(english_fit, [direction_layer])
                    try:
                        if direction_layer in matrices:
                            direction_score(english_fit, matrices[direction_layer], anchors[direction_layer])
                    except Unavailable:
                        pass
                    policy_probe_seconds = perf_counter() - start
                    start = perf_counter()
                measurements = assessment(config, probes, backend.activations(probes, layers), anchors)
                probe_seconds = perf_counter() - start
                if arm != "direction":
                    policy_probe_seconds = probe_seconds if arm == "gated" else 0.0
                accepted = arm != "gated" or not measurements["gated"]
                event = dict(type="proposal", arm=arm, round=number, parent=active, checkpoint=checkpoint,
                             active=checkpoint if accepted else active, sha256=checksum,
                             accepted=accepted, measurements=measurements)
                progress(f"{checkpoint}: running inference on {len(audit)} audit rows.")
                start = perf_counter()
                labels = audit_checkpoint(backend, audit, checkpoint)
                atomic_json(root / "audit" / f"{checkpoint}.json", labels)
                event["seconds"] = dict(train=train_seconds, all_signals=probe_seconds,
                                        policy_probe=policy_probe_seconds, audit=perf_counter() - start)
                append_event(root, event)
                if arm == "unprotected" and behavior_gate is not None:
                    shared_proposals.append(event)
                if accepted:
                    active, active_digest = checkpoint, checksum
                    update_pointer(root, arm, active)
                progress(f"{checkpoint}: inference finished in {event['seconds']['audit']:.1f}s; "
                         f"{'accepted' if accepted else 'held'}.")
        write_packet(root, config["seed"])
        if behavior_gate is not None:
            try:
                manifest.update(collect_gate_audit(root, backend, behavior_gate, shared_proposals, progress))
            except (OSError, RuntimeError, ValueError) as error:
                manifest["behavior_gate_error"] = f"{type(error).__name__}: {error}"
                progress(f"Separate behavior gate audit unavailable: {error}")
        atomic_json(root / "manifest.json", dict(manifest, complete=True))


def rollback(root, arm, checkpoint):
    with lock(root):
        manifest = read_json(root / "manifest.json")
        if not manifest["complete"]:
            raise ValueError("Rollback requires a completed run")
        active, accepted = replay_releases(root, jsonl(root / "events.jsonl"), manifest)
        current, history = active[arm], accepted[arm]
        if not is_ancestor(history, current, checkpoint):
            raise ValueError("Rollback target must be an accepted ancestor in the same arm")
        if current == checkpoint:
            return
        verify_candidate(root, checkpoint, history[checkpoint]["sha256"] if checkpoint != "anchor" else None)
        append_event(root, dict(type="rollback", arm=arm, parent=current, active=checkpoint))
        update_pointer(root, arm, checkpoint)
