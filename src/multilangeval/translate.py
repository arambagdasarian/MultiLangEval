"""The two translation arms: standard machine translation and LLM translation.

Both are cached on disk. Each cached row records which engine and model actually
produced the translation, since that is an experimental variable.
"""

import os
import re

import requests

from . import DATA
from .cache import JsonlCache

CACHE_PATH = DATA / "translated" / "translation_cache.jsonl"
CHUNK_CHARS = 4500  # under the 5,000-character limit of the Google web endpoint

LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "yo": "Yoruba",
    "sw": "Swahili",
    "am": "Amharic",
}

LLM_PROMPT = (
    "Translate the following text from {src} to {tgt}. "
    "Output only the translation, with no commentary, notes, or quotation marks. "
    "Preserve the paragraph breaks.\n\n{text}"
)


def _chunks(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Split on paragraph, then sentence boundaries so no chunk exceeds limit."""
    pieces, current = [], ""
    for part in re.split(r"(\n+|(?<=[.!?።])\s+)", text):
        if len(current) + len(part) > limit and current:
            pieces.append(current)
            current = ""
        while len(part) > limit:
            pieces.append(part[:limit])
            part = part[limit:]
        current += part
    if current:
        pieces.append(current)
    return pieces


class Translator:
    method: str

    def __init__(self, cache_path=CACHE_PATH):
        self.cache = JsonlCache(cache_path)

    def _translate(self, text: str, src: str, tgt: str) -> dict:
        raise NotImplementedError

    def _cache_id(self) -> str:
        return self.method

    def translate(self, text: str, src: str, tgt: str) -> str:
        key = JsonlCache.key(self._cache_id(), src, tgt, text)
        if key not in self.cache:
            self.cache.put(key, self._translate(text, src, tgt))
        return self.cache[key]["text"]

    def roundtrip(self, text: str, pivot: str, src: str = "en") -> tuple[str, str]:
        """Return (forward translation into pivot, back-translation into src)."""
        forward = self.translate(text, src, pivot)
        return forward, self.translate(forward, pivot, src)


class GoogleTranslator(Translator):
    """Standard MT. Uses the Cloud Translation API when a key is set, otherwise
    the unofficial web endpoint through deep-translator."""

    method = "mt"

    def _translate(self, text: str, src: str, tgt: str) -> dict:
        api_key = os.environ.get("GOOGLE_TRANSLATE_API_KEY")
        out = []
        for chunk in _chunks(text):
            if not chunk.strip():
                out.append(chunk)
            elif api_key:
                r = requests.post(
                    "https://translation.googleapis.com/language/translate/v2",
                    params={"key": api_key},
                    json={"q": chunk, "source": src, "target": tgt, "format": "text"},
                    timeout=60,
                )
                r.raise_for_status()
                out.append(r.json()["data"]["translations"][0]["translatedText"])
            else:
                from deep_translator import GoogleTranslator as WebTranslator

                out.append(WebTranslator(source=src, target=tgt).translate(chunk))
        engine = "google-cloud-v2" if api_key else "google-web"
        return {"text": "".join(out), "engine": engine}


class ClaudeTranslator(Translator):
    """LLM translation with a fixed, minimal prompt."""

    method = "llm"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.effort = effort
        self._client = None

    def _cache_id(self) -> str:
        return f"llm:{self.model}:{self.effort}"

    def _translate(self, text: str, src: str, tgt: str) -> dict:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        prompt = LLM_PROMPT.format(
            src=LANGUAGE_NAMES.get(src, src), tgt=LANGUAGE_NAMES.get(tgt, tgt), text=text
        )
        # No refusal fallback on purpose: a fallback would silently swap in a
        # different translator model, which confounds the experiment.
        response = self._client.messages.create(
            model=self.model,
            max_tokens=16000,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"Translation stopped early: {response.stop_reason}")
        translated = "".join(b.text for b in response.content if b.type == "text")
        return {"text": translated.strip(), "engine": response.model}
