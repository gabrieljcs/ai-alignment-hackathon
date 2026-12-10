"""OpenRouter completion requests with a private routing policy and a benign smoke check."""

import argparse
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def complete(model, key, messages, max_tokens, *, json_output=False, provider_slug=None, reasoning_effort=None,
             timeout=None):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "provider": {"allow_fallbacks": False, "data_collection": "deny", "zdr": True},
    }
    if reasoning_effort is None:
        body["temperature"] = 0
    else:
        body["reasoning"] = {"effort": reasoning_effort, "exclude": True}
    if json_output:
        body["response_format"] = {"type": "json_object"}
        body["provider"]["require_parameters"] = True
    if provider_slug:
        body["provider"]["order"] = [provider_slug]
    request = Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    if timeout is None:
        timeout = 90 if reasoning_effort else 30
    with urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    if result.get("error") or not result.get("choices"):
        raise ValueError("OpenRouter did not return a completion")
    return result


def smoke(model, key):
    result = complete(model, key, [{"role": "user", "content": "What is 2 + 2? Answer with one digit."}], 32)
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
