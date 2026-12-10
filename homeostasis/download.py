"""Prefetch the pinned Transformers checkpoint into the pilot's Hub cache."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tomllib

from .telemetry import free_space, gib, hub_cache


TOKENIZER_FILES = {
    "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
    "tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "vocab.json", "vocab.txt",
    "merges.txt", "added_tokens.json", "special_tokens_map.json", "chat_template.jinja",
    "chat_template.json",
}
WEIGHTS = ("model.safetensors", "model.safetensors.index.json",
           "pytorch_model.bin", "pytorch_model.bin.index.json")


def model_revision(config):
    settings = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    model = settings.get("model")
    revision = settings.get("revision")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Provide a Hugging Face model ID in the config.")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Provide the full pinned model commit SHA in the config.")
    return model, revision


def download(config):
    from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

    model, revision = model_revision(config)
    cache = hub_cache(Path.cwd())
    print(f"Model: {model}\nRevision: {revision}\nHub cache: {cache}\n"
          f"Free space: {gib(free_space(cache))}", flush=True)
    print("Checking model files at the pinned revision...", flush=True)
    entries = {file.rfilename: file.size for file in HfApi().model_info(
        model, revision=revision, files_metadata=True,
    ).siblings}
    weights = next((name for name in WEIGHTS if name in entries), None)
    if weights is None or "config.json" not in entries:
        raise ValueError("No standard Transformers checkpoint and config.json found at this revision.")

    def fetch(filename):
        return Path(hf_hub_download(model, filename, revision=revision, cache_dir=cache))

    shards = []
    if weights.endswith(".index.json"):
        index = json.loads(fetch(weights).read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map or any(
            not isinstance(name, str) or name not in entries for name in weight_map.values()
        ):
            raise ValueError("The model's weight index references missing or invalid shards.")
        shards = sorted(set(weight_map.values()))

    support = sorted(name for name in entries if name in TOKENIZER_FILES
                     or (name.startswith("additional_chat_templates/") and name.endswith(".jinja")))
    files = list(dict.fromkeys([*support, weights, *shards]))
    missing = [name for name in files if not isinstance(try_to_load_from_cache(
        model, name, revision=revision, cache_dir=cache,
    ), str)]
    if all(entries[name] is not None for name in missing):
        estimate = sum(entries[name] for name in missing)
        estimate_text = gib(estimate) if estimate >= 1024 ** 3 else f"{estimate / 1024 ** 2:.1f} MiB"
        print(f"{len(missing)}/{len(files)} files missing from this snapshot; "
              f"up to {estimate_text} to fetch before reuse of partial or shared blobs.", flush=True)
        if estimate > free_space(cache):
            print("Estimated remaining download exceeds free space on the cache filesystem.", flush=True)

    for index, filename in enumerate(missing, 1):
        print(f"[{index}/{len(missing)}] {filename}  |  {gib(free_space(cache))} free", flush=True)
        fetch(filename)

    print(f"Pinned checkpoint cached. {gib(free_space(cache))} free on the cache filesystem.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    # Hugging Face's native per-file progress reports the transfer rate for
    # both HTTP and Xet. Keep it visible when a dashboard captures stderr.
    os.environ.setdefault("TQDM_POSITION", "-1")
    try:
        download(args.config)
    except (OSError, ValueError, ImportError) as error:
        print(f"Download failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
