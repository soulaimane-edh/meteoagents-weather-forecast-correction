from __future__ import annotations

import os
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openrouter/free"


def load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=ENV_PATH, override=False)
    except Exception:
        return


def main() -> None:
    load_env()
    api_key = os.getenv("OPENROUTER_API_KEY")
    model_name = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)

    print(f".env found: {ENV_PATH.is_file()} ({ENV_PATH})")
    print(f"OPENROUTER_API_KEY exists: {bool(api_key)}")
    print(f"OPENROUTER_MODEL used: {model_name}")
    print(f"OpenRouter URL: {OPENROUTER_URL}")

    if not api_key:
        print("OpenRouter test skipped: OPENROUTER_API_KEY is missing.")
        return

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "MeteoAgents",
    }
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Reply only OK"}],
    }

    try:
        response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=30)
    except Exception as e:
        print(f"OpenRouter request failed before response: {repr(e)}")
        return

    if not response.ok:
        print(f"OpenRouter failed with status_code: {response.status_code}")
        print(f"Response text: {response.text}")
        return

    data = response.json()
    choices = data.get("choices", [])
    content = ""
    if choices:
        content = str(choices[0].get("message", {}).get("content", "")).strip()
    print(f"OpenRouter response: {content}")


if __name__ == "__main__":
    main()
