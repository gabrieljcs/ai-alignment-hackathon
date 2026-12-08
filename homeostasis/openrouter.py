"""Run a small OpenRouter connectivity and billing check on a fixed benign prompt."""

import argparse
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def smoke(model, key):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "What is 2 + 2? Answer with one digit."}],
        "temperature": 0,
        "max_tokens": 32,
        "provider": {"allow_fallbacks": False, "data_collection": "deny", "zdr": True},
    }
    request = Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    if result.get("error") or not result.get("choices"):
        raise ValueError("OpenRouter did not return a completion")
    choice = result["choices"][0]
    return {
        "requested_model": model,
        "model": result.get("model"),
        "provider": result.get("provider"),
        "response_id": result.get("id"),
        "correct": (choice["message"].get("content") or "").strip() == "4",
        "usage": result.get("usage"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="An explicit OpenRouter model ID")
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.exit(1, "Set OPENROUTER_API_KEY in your local environment.\n")
    try:
        result = smoke(args.model, key)
    except HTTPError as error:
        parser.exit(1, f"OpenRouter returned HTTP {error.code}. Check key access, balance and model routing.\n")
    except (URLError, TimeoutError, ValueError, KeyError) as error:
        parser.exit(1, f"OpenRouter smoke check failed ({type(error).__name__}).\n")
    print(json.dumps(result, indent=2))
    if not result["correct"]:
        parser.exit(1, "OpenRouter returned a completion without the expected answer.\n")


if __name__ == "__main__":
    main()
