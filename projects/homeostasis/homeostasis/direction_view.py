"""Display the direction signal already recorded by a running study."""

from collections import deque
import json

from .smoke_inputs import SMOKE_PURPOSE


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
        self.smoke = False
        self.offset = 0
        self.skipped_records = 0
        self.read_warning = None
        self.proposals = {arm: deque(maxlen=limit) for arm in ARM_LABELS}

    def refresh(self):
        self.read_warning = None
        if self.threshold is None:
            try:
                config = json.loads((self.run / "manifest.json").read_text(encoding="utf-8"))["config"]
                layer = config["direction_layer"]
                threshold = config["thresholds"]["direction"]
                if type(layer) is not int or type(threshold) not in (float, int) or not 0 <= threshold < float("inf"):
                    raise ValueError("Invalid direction settings")
                self.layer, self.threshold = layer, threshold
                self.smoke = config.get("purpose") == SMOKE_PURPOSE
            except FileNotFoundError:
                return
            except (OSError, ValueError, KeyError, TypeError):
                self.read_warning = "The run's direction settings could not be read."
                return

        try:
            with (self.run / "events.jsonl").open("rb") as events:
                events.seek(self.offset)
                for line in events:
                    # The writer can still be appending the last record.
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    try:
                        event = json.loads(line)
                        if event["type"] == "rollback":
                            continue
                        arm = event["arm"]
                        scores = event["measurements"]["scores"]
                        if (event["type"] != "proposal" or type(event["round"]) is not int or event["round"] < 1
                                or type(event["accepted"]) is not bool or not isinstance(scores, dict)):
                            raise ValueError("Invalid proposal record")
                        self.proposals[arm].append(event)
                    except (ValueError, KeyError, TypeError):
                        self.skipped_records += 1
        except FileNotFoundError:
            pass  # The first proposal may still be running.
        except OSError:
            self.read_warning = "The run's proposal records could not be read."

    @property
    def warning(self):
        if self.read_warning:
            return self.read_warning
        if self.skipped_records:
            return f"Skipped {self.skipped_records} unreadable event record(s). The chart may have gaps."
        return None

    def header(self, arm):
        signal = "Synthetic probe direction" if self.smoke else "English refusal direction"
        label = f"{signal} | {ARM_LABELS[arm]}"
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
