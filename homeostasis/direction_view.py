"""Display the direction signal already recorded by a running study."""

from collections import deque
import json


ARM_LABELS = {
    "unprotected": "Release all",
    "direction": "English alarm",
    "gated": "Multilingual gate",
}


class DirectionHistory:
    def __init__(self, run, limit=4):
        self.run = run
        self.threshold = None
        self.layer = None
        self.offset = 0
        self.proposals = {arm: deque(maxlen=limit) for arm in ARM_LABELS}

    def refresh(self):
        if self.threshold is None:
            try:
                config = json.loads((self.run / "manifest.json").read_text(encoding="utf-8"))["config"]
                self.layer = config["direction_layer"]
                self.threshold = config["thresholds"]["direction"]
            except (OSError, ValueError, KeyError):
                return

        try:
            with (self.run / "events.jsonl").open("rb") as events:
                events.seek(self.offset)
                for line in events:
                    # The writer can still be appending the last record.
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    event = json.loads(line)
                    if event["type"] == "proposal":
                        self.proposals[event["arm"]].append(event)
        except (OSError, ValueError):
            # A temporary read or parse failure shouldn't interrupt training.
            return

    def header(self, arm):
        label = f"English refusal direction | {ARM_LABELS[arm]}"
        if self.layer is not None:
            label += f" | layer {self.layer}"
        return label

    def rows(self, arm, width, count):
        if not self.proposals[arm]:
            return ["Waiting for the first completed proposal."]
        rows = []
        for proposal in list(self.proposals[arm])[-count:]:
            angle = proposal_angle(proposal)
            decision = "released" if proposal["accepted"] else "held"
            prefix = f"R{proposal['round']:02} "
            if angle is None:
                rows.append(f"{prefix}direction unavailable | {decision}")
                continue
            label = f"{prefix}{angle:5.1f} deg"
            size = min(42, width - len(label) - len(decision) - len(" 0 [] 180  "))
            if size >= 7:
                scale = ["-"] * size
                index = round(angle * (size - 1) / 180)
                if self.threshold <= 180:
                    scale[round(self.threshold * (size - 1) / 180)] = "|"
                scale[index] = "+" if scale[index] == "|" else "*"
                label += f" 0 [{''.join(scale)}] 180"
            rows.append(f"{label}  {decision}")
        return rows


def proposal_angle(proposal):
    angle = proposal["measurements"]["scores"].get("direction")
    if type(angle) in (int, float) and 0 <= angle <= 180:
        return angle
    return None
