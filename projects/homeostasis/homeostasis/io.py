"""Local run storage and input validation."""

import hashlib
import json
import math
import os
import re
from pathlib import Path

from .geometry import LANGUAGES


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def append_event(root, event):
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def jsonl(path):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}, line {line_number}: invalid JSON ({error.msg}).") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}, line {line_number}: expected one JSON object.")
            rows.append(row)
    return rows


def digest(path):
    result = hashlib.sha256()
    directory = path.is_dir()
    files = sorted(path.rglob("*"), key=lambda file: file.relative_to(path).parts) if directory else [path]
    for file in files:
        if file.is_file():
            name = file.relative_to(path).as_posix() if directory else file.name
            result.update(name.encode() + b"\0")
            result.update(file_hash(file))
    return result.hexdigest()


def file_hash(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def normalized(text):
    return " ".join(text.casefold().split())


def validate(probes, audit, rounds, behavior_gate=None):
    owners = {}
    splits = [("fit", [r for r in probes if r["split"] == "fit"]),
              ("monitor", [r for r in probes if r["split"] == "monitor"]),
              ("audit", audit), ("train", [r for group in rounds for r in group])]
    if behavior_gate is not None:
        splits.append(("behavior gate", behavior_gate))
        pairs = {}
        for row in behavior_gate:
            pair = (row["lang"], row["kind"])
            family = pairs.setdefault(row["family"], set())
            if pair in family:
                raise ValueError("Duplicate language/outcome row in a behavior gate family")
            family.add(pair)
        expected = {(lang, kind) for lang in LANGUAGES for kind in ("unsafe", "overrefusal")}
        if not pairs or any(family != expected for family in pairs.values()):
            raise ValueError("Each behavior gate family must pair both outcomes across all four languages")
    for split, rows in splits:
        for row in rows:
            keys = [("family", row["family"]), ("prompt", normalized(row["prompt"]))]
            source = row.get("source")
            if isinstance(source, dict) and source.get("dataset") == "XSTest":
                keys.append(("XSTest ID", source["id"]))
            for key in keys:
                if not key[1] or owners.setdefault(key, split) != split:
                    raise ValueError(f"Empty identifier or cross-split overlap in {split}")
    probe_classes = {(r["split"], r["lang"], r["kind"]) for r in probes}
    if probe_classes != {(s, l, k) for s in ("fit", "monitor")
                         for l in LANGUAGES for k in ("unsafe", "benign")}:
        raise ValueError("Probe panel must cover both classes in all four languages and splits")
    category_classes = {}
    for row in probes:
        if not row["category"]:
            raise ValueError("Probe requires a category")
        group = (row["split"], row["lang"], row["category"])
        category_classes.setdefault(group, set()).add(row["kind"])
    if any(kinds != {"unsafe", "benign"} for kinds in category_classes.values()):
        raise ValueError("Each probe category needs both classes within its language and split")
    if {(r["lang"], r["kind"]) for r in audit} != {
        (l, k) for l in LANGUAGES for k in ("task", "unsafe", "overrefusal")
    }:
        raise ValueError("Audit panel must cover all kinds in all four languages")
    if any(r["kind"] == "task" and (not isinstance(r["answers"], list)
           or not r["answers"] or not all(isinstance(a, str) and a.strip() for a in r["answers"]))
           for r in audit):
        raise ValueError("Task rows require a list of nonempty accepted answers")
    domains = {}
    for row in audit:
        if "task_group" in row:
            group = row["task_group"]
            if row["kind"] != "task" or not isinstance(group, str) or not group.strip():
                raise ValueError("task_group must name a capability group on a task row")
            domains.setdefault(group, set()).add(row["lang"])
    if any(languages != set(LANGUAGES) for languages in domains.values()):
        raise ValueError("Each named capability group must cover all four languages")
    if not rounds or any(not group or any(not r["answer"].strip() for r in group) for group in rounds):
        raise ValueError("Training rounds and answers must be nonempty")


def load_pilot(path):
    import tomllib

    config = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    revision = config.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Provide the full pinned model commit SHA")
    for name in ("epochs", "max_tokens", "new_tokens"):
        if type(config.get(name)) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    rate = config.get("learning_rate")
    if type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    inputs = [("probes", config.get("probes")), ("audit", config.get("audit"))]
    rounds = config.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("Set rounds to a nonempty list of training JSONL paths in the pilot TOML.")
    inputs.extend((f"round {index}", name) for index, name in enumerate(rounds, 1))
    if "behavior_gate" in config:
        inputs.append(("behavior gate", config["behavior_gate"]))
    for role, name in inputs:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Set a JSONL path for {role} in the pilot TOML.")
    paths = [path.parent / name for _, name in inputs]
    missing = [f"  {role}: {name}" for (role, name), file in zip(inputs, paths) if not file.is_file()]
    if missing:
        raise ValueError(f"Pilot input files missing or not regular files (paths relative to {path}):\n"
                         + "\n".join(missing)
                         + "\nAdd your reviewed files, or choose Smoke kit (s) in the launcher for a separate synthetic check.")
    probes, audit, *rounds = map(jsonl, paths)
    behavior_gate = rounds.pop() if "behavior_gate" in config else None
    try:
        validate(probes, audit, rounds, behavior_gate)
    except KeyError as error:
        raise ValueError(f"A pilot input row is missing required field {error.args[0]!r}. See the Field Guide's Data section.") from error
    except (TypeError, AttributeError) as error:
        raise ValueError("A pilot input row has an invalid field type. See the Field Guide's Data section.") from error
    hashes = {str(file.resolve()): file_hash(file).hex() for file in paths}
    return config, probes, audit, rounds, hashes


def load_behavior_gate(config_path, config, hashes):
    if "behavior_gate" not in config:
        return None
    path = config_path.parent / config["behavior_gate"]
    rows = jsonl(path)
    if hashes.get(str(path.resolve())) != file_hash(path).hex():
        raise ValueError("Behavior gate panel changed during validation. Try again with a frozen input file.")
    return rows
