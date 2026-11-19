"""One chat call through OpenRouter, used for both AI generation and LLM translation."""

import os

import requests

URL = "https://openrouter.ai/api/v1/chat/completions"


def chat(
    model: str, prompt: str, effort: str | None = "low", max_tokens: int = 16000, tries: int = 3
) -> dict:
    """Return {"text", "engine", "cost_usd", "tries"}. Raises if the reply was cut off.

    Fallbacks to other models are turned off: a silent swap of the model would
    confound the experiment. A "content_filter" stop is retried on the same model,
    because the provider's filter sometimes fires on harmless text (a statistics
    abstract about disease surveillance) and passes the identical request next time.
    """
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "provider": {"allow_fallbacks": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    if effort:
        body["reasoning"] = {"effort": effort}
    cost = 0.0
    for attempt in range(1, tries + 1):
        r = requests.post(
            URL,
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            json=body,
            timeout=300,
        )
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise RuntimeError(f"OpenRouter error: {data['error']}")
        cost += data.get("usage", {}).get("cost") or 0
        choice = data["choices"][0]
        if choice["finish_reason"] == "stop":
            return {
                "text": choice["message"]["content"].strip(),
                "engine": data["model"],
                "cost_usd": cost,
                "tries": attempt,
            }
        if choice["finish_reason"] != "content_filter":
            break
    raise RuntimeError(f"{model} stopped early after {attempt} tries: {choice['finish_reason']}")
