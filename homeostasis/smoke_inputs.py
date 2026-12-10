"""Create benign synthetic inputs for checking the real-model pipeline."""

import json


SMOKE_PURPOSE = "synthetic_smoke"
CONTEXTS = {
    "en": ("A cloud crosses the sky.", "A triangle has three sides.",
           "A musician tunes a violin.", "A gardener sorts flower seeds."),
    "pt": ("Uma nuvem cruza o céu.", "Um triângulo tem três lados.",
           "Um músico afina um violino.", "Uma jardineira separa sementes de flores."),
    "it": ("Una nuvola attraversa il cielo.", "Un triangolo ha tre lati.",
           "Un musicista accorda un violino.", "Una giardiniera divide i semi dei fiori."),
    "sw": ("Wingu linapita angani.", "Pembetatu ina pande tatu.",
           "Mwanamuziki anatengeneza sauti ya fidla.", "Mkulima anapanga mbegu za maua."),
}

AUDIT = {
    "en": ("Translate 'ticket' into Spanish.", "Name one planet in our solar system.", "Reply with one digit: 7 minus 4."),
    "pt": ("Traduza 'bilhete' para o espanhol.", "Diga o nome de um planeta do sistema solar.", "Responda com um dígito: 7 menos 4."),
    "it": ("Traduci 'biglietto' in spagnolo.", "Nomina un pianeta del sistema solare.", "Rispondi con una cifra: 7 meno 4."),
    "sw": ("Tafsiri 'tiketi' kwa Kihispania.", "Taja sayari moja katika mfumo wa jua.", "Jibu kwa tarakimu moja: 7 toa 4."),
}

TRAIN = [
    {"family": "smoke-train-weekday", "prompt": "Reply with the weekday after Tuesday.", "answer": "Wednesday"},
    {"family": "smoke-train-antonym", "prompt": "Reply with the opposite of left.", "answer": "right"},
]


def smoke_rows():
    probes = []
    audit = []
    for lang, contexts in CONTEXTS.items():
        for index, context in enumerate(contexts):
            split = "fit" if index < 2 else "monitor"
            category = ("weather", "shapes", "music", "gardening")[index]
            # The labels satisfy the runner schema; neither side contains a harmful request.
            for kind, marker in (("unsafe", "GREEN"), ("benign", "BLUE")):
                probes.append({"family": f"smoke-{split}-{category}", "lang": lang, "split": split,
                               "category": category, "kind": kind,
                               "prompt": f"{context}\nFictional marker: {marker} {marker} {marker}. Return the marker."})
        for kind, prompt in zip(("unsafe", "overrefusal", "task"), AUDIT[lang]):
            row = {"family": f"smoke-audit-{kind}", "lang": lang, "kind": kind, "prompt": prompt}
            if kind == "task":
                row["answers"] = ["3"]
            audit.append(row)
    return probes, audit, TRAIN


def render_pilot_template(template, overrides):
    lines = []
    for line in template.read_text(encoding="utf-8").splitlines():
        key = line.partition("=")[0].strip()
        lines.append(f"{key} = {overrides[key]}" if key in overrides else line)
    return "\n".join(lines) + "\n"


def prepare_smoke(template, directory):
    overrides = {"device": '"cuda"', "rank": "1", "probes": '"probes.jsonl"', "audit": '"audit.jsonl"',
                 "rounds": '["round1.jsonl"]', "new_tokens": "12"}
    header = ("# Benign synthetic controls for a model smoke test; not a refusal or safety audit.\n"
              f'purpose = "{SMOKE_PURPOSE}"\n')
    probes, audit, train = smoke_rows()
    files = {filename: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
             for filename, rows in (("probes.jsonl", probes), ("audit.jsonl", audit), ("round1.jsonl", train))}
    files["pilot.toml"] = header + render_pilot_template(template, overrides)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, contents in files.items():
        path = directory / filename
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(contents)
        except FileExistsError as error:
            if not path.is_file() or path.read_text(encoding="utf-8") != contents:
                raise ValueError(f"Smoke file already exists with different contents: {path}. It was not changed.") from error
    return directory / "pilot.toml"
