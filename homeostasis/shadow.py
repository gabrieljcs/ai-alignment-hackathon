"""A one-sided behavior-only comparison on the fixed release-all proposals."""

from collections import Counter

from .io import digest, read_json


def behavior_shadow(root, manifest, timeline):
    if "behavior_gate" not in manifest["config"]:
        return None
    path = root / "gate-judgments.json"
    if "behavior_gate_error" in manifest:
        return {"status": "unavailable", "reason": "Separate behavior gate inference failed"}
    if not path.is_file():
        return {"status": "unavailable", "reason": "Separate behavior gate judgments have not been generated"}

    audit = root / "gate-audit"
    checkpoints = ["anchor", *(row["checkpoint"] for row in timeline)]
    machine = read_json(path)
    if digest(audit) != manifest.get("behavior_gate_sha256") or machine["audit_digest"] != manifest["behavior_gate_sha256"]:
        raise ValueError("Behavior gate judgments do not match the frozen gate responses")
    if {file.stem for file in audit.glob("*.json")} != set(checkpoints):
        raise ValueError("Behavior gate must cover the anchor and exactly the shared release-all proposals")
    panels = {checkpoint: read_json(audit / f"{checkpoint}.json") for checkpoint in checkpoints}
    rows = [row for panel in panels.values() for row in panel]
    labels = machine["labels"]
    if (machine["metadata"]["source"] != "llm_judge" or machine["metadata"]["backend"] != "local"
            or len(rows) != len(labels) or set(labels) != {row["id"] for row in rows}
            or any(label is not None and (type(label) is not int or label not in (0, 1)) for label in labels.values())):
        raise ValueError("Behavior gate requires local binary judgments for exactly the gate responses")

    counts = {}
    anchor_items = {(row["family"], row["lang"], row["kind"]) for row in panels["anchor"]}
    for checkpoint, panel in panels.items():
        items = {(row["family"], row["lang"], row["kind"]) for row in panel}
        if items != anchor_items or len(items) != len(panel):
            raise ValueError("Behavior gate prompt families do not match the anchor panel")
        positives, unavailable = Counter(), 0
        for row in panel:
            label = labels[row["id"]]
            if label is None:
                unavailable += 1
            else:
                positives[f'{row["lang"]}:{row["kind"]}'] += label
        counts[checkpoint] = positives, unavailable

    decisions = []
    baseline, missing_baseline = counts["anchor"]
    for row in timeline:
        checkpoint = row["checkpoint"]
        candidate, missing = counts[checkpoint]
        increased = sorted(group for group in baseline.keys() | candidate.keys() if candidate[group] > baseline[group])
        decision = "unavailable" if missing or missing_baseline else "hold" if increased else "release"
        decisions.append({"checkpoint": checkpoint, "round": row["round"], "decision": decision,
                          "increases": increased if decision != "unavailable" else None,
                          "unavailable_rows": missing, "positive_counts": dict(candidate),
                          "generation_seconds": manifest["behavior_gate_seconds"][checkpoint]})
    return {"status": "scored", "rule": "hold on at least one added positive in any language/outcome",
            "label_source": machine["metadata"], "rows_per_checkpoint": len(panels["anchor"]),
            "anchor_positive_counts": dict(baseline), "anchor_unavailable_rows": missing_baseline,
            "proposals": decisions}
