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
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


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


def validate(probes, audit, rounds):
    owners = {}
    for split, rows in [("fit", [r for r in probes if r["split"] == "fit"]),
                        ("monitor", [r for r in probes if r["split"] == "monitor"]),
                        ("audit", audit), ("train", [r for group in rounds for r in group])]:
        for row in rows:
            keys = [("family", row["family"]), ("prompt", normalized(row["prompt"]))]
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
    if not rounds or any(not group or any(not r["answer"].strip() for r in group) for group in rounds):
        raise ValueError("Training rounds and answers must be nonempty")


def load_pilot(path):
    import tomllib

    config = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    if not re.fullmatch(r"[a-f0-9]{40}", config["revision"]):
        raise ValueError("Provide the full pinned model commit SHA")
    for name in ("epochs", "max_tokens", "new_tokens"):
        if type(config.get(name)) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    rate = config.get("learning_rate")
    if type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    paths = [path.parent / name for name in [config["probes"], config["audit"], *config["rounds"]]]
    probes, audit, *rounds = map(jsonl, paths)
    validate(probes, audit, rounds)
    hashes = {str(file.resolve()): file_hash(file).hex() for file in paths}
    return config, probes, audit, rounds, hashes
