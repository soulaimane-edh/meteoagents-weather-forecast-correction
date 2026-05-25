from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_PROVIDER = "openrouter"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"


def _load_env_file() -> bool:
    env_found = ENV_PATH.is_file()
    if not env_found:
        return False
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=ENV_PATH, override=False)
    except Exception:
        pass
    return env_found


def _llm_config() -> tuple[str, str | None, str]:
    _load_env_file()
    provider = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    api_key = os.getenv("OPENROUTER_API_KEY")
    model_name = os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    return provider, api_key, model_name


def is_llm_available() -> bool:
    provider, api_key, _ = _llm_config()
    return provider == "openrouter" and bool(api_key)


def generate_llm_summary(context: dict[str, Any]) -> str:
    """Use an optional LLM only to summarize reports. Forecasting stays in PyTorch."""
    provider, api_key, model_name = _llm_config()
    summary_context = _summary_context(context)
    fallback = _fallback_summary(summary_context)

    if provider != "openrouter":
        return fallback + f"\nLLM note: unsupported provider {provider!r}, so deterministic summary was used."
    if not api_key:
        return fallback + "\nLLM note: no OpenRouter API key found, so deterministic summary was used."

    try:
        return _ascii_safe(_call_openrouter(api_key, model_name, summary_context)) or fallback
    except Exception as e:
        return fallback + f"\nLLM warning: OpenRouter call failed with {repr(e)}."


def _summary_context(context: dict[str, Any]) -> dict[str, Any]:
    data_quality = context.get("data_quality", {})
    model_inference = context.get("model_inference", {})
    quantiles = context.get("quantiles", {})
    return {
        "data_quality": data_quality,
        "model_inference": model_inference,
        "quantiles": quantiles,
        "warnings": {
            "data_quality": data_quality.get("warnings", []),
            "model_inference": model_inference.get("warnings", []),
            "quantiles": quantiles.get("warnings", []),
        },
    }


def _call_openrouter(api_key: str, model_name: str, context: dict[str, Any]) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "MeteoAgents",
    }
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You summarize MeteoAgents workflow reports. "
                    "Only summarize data quality, model inference, quantile reports, and warnings. "
                    "Do not predict weather, replace PyTorch, create quantiles, or invent results. "
                    "Use plain ASCII text only."
                ),
            },
            {
                "role": "user",
                "content": f"Summarize these workflow reports in simple English:\n{context}",
            },
        ],
    }
    response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices", [])
    if not choices:
        return ""
    message = choices[0].get("message", {})
    return str(message.get("content", "")).strip()


def _ascii_safe(text: str) -> str:
    return text.encode("ascii", errors="replace").decode("ascii").strip()


def _fallback_summary(context: dict[str, Any]) -> str:
    dq = context.get("data_quality", {})
    mi = context.get("model_inference", {})
    qt = context.get("quantiles", {})
    return (
        "Summary: the system checked the forecast file, applied the PyTorch correction model, "
        "and prepared quantiles for the final CSV. "
        f"Data valid: {dq.get('valid')}. "
        f"Rows predicted: {mi.get('rows_predicted')}. "
        f"Quantile rows: {qt.get('row_count')}."
    )
