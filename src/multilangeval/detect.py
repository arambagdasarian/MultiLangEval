"""Pangram AI-text detection with an on-disk cache.

Pangram bills one credit per started 1,000-word block per text, so every result
is cached by text hash and reused. The full API response is stored, including
the per-window scores, so later analyses never need to re-query.

Response fields we care about (see https://pangram.readthedocs.io):
  fraction_ai, fraction_ai_assisted, fraction_human   document-level shares in [0, 1]
  prediction_short                                     label string
  windows[i].label / ai_assistance_score / confidence  per-window detail
"""

from . import DATA
from .cache import JsonlCache

CACHE_PATH = DATA / "detections" / "pangram_cache.jsonl"


def credits_for(text: str) -> int:
    """Billable units for one text: started 1,000-word blocks, minimum one."""
    return max(1, -(-len(text.split()) // 1000))


class Detector:
    def __init__(self, cache_path=CACHE_PATH):
        self.cache = JsonlCache(cache_path)
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from pangram import Pangram  # reads PANGRAM_API_KEY

            self._client = Pangram()
        return self._client

    def cost(self, texts: list[str]) -> int:
        """Credits a call to detect_many(texts) would spend, after the cache."""
        new = {JsonlCache.key(t): t for t in texts if JsonlCache.key(t) not in self.cache}
        return sum(credits_for(t) for t in new.values())

    def detect(self, text: str) -> dict:
        key = JsonlCache.key(text)
        if key not in self.cache:
            result = self.client.predict(text)
            if result.get("stage") != "STAGE_SUCCESS":
                raise RuntimeError(f"Pangram failed: {result.get('headline', result)}")
            self.cache.put(key, result)
        return self.cache[key]

    def detect_many(self, texts: list[str], poll_interval: float = 2) -> list[dict]:
        """Score many texts through the Bulk API. Cached texts cost nothing."""
        new = {JsonlCache.key(t): t for t in texts if JsonlCache.key(t) not in self.cache}
        if new:
            bulk = self.client.submit_bulk(
                items=[{"id": k, "text": t} for k, t in new.items()]
            )
            self.client.wait_for_bulk(bulk["bulk_id"], poll_interval=poll_interval)
            results = self.client.get_bulk_results(bulk["bulk_id"])
            for item in results["items"]:
                if item["result"] is not None:
                    self.cache.put(item["id"], item["result"])
            failed = list(bulk.get("failed_items", [])) + list(results.get("failed_items", []))
            if failed:
                raise RuntimeError(f"{len(failed)} texts failed in Pangram bulk job: {failed[:3]}")
        return [self.cache[JsonlCache.key(t)] for t in texts]
