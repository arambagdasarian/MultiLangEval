"""Translate the native human abstracts selected for each study arm directly to English.

    uv run python scripts/translate_direct.py --arm google --workers 3
    uv run python scripts/translate_direct.py --arm llm --workers 3

Completed translations are saved immediately in the repository's translation cache.
Elapsed time includes retries. Cached items are counted separately on each run.
"""

import argparse
import hashlib
import html
import json
import os
import re
import tempfile
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import requests
import yaml

from multilangeval import DATA, ROOT
from multilangeval.corpus import DIRECT_SOURCES
from multilangeval.translate import CACHE_PATH, GoogleTranslator, LLMTranslator

NATIVE = {
    "fr": re.compile(r"\b(?:de|des|la|le|les|du|une|un|dans|pour|et|nous)\b", re.IGNORECASE),
    "zh-CN": re.compile("[\u3400-\u9fff]"),
    "ru": re.compile("[\u0400-\u052f]"),
    "ja": re.compile("[\u3040-\u30ff\u3400-\u9fff]"),
    "ko": re.compile("[\uac00-\ud7af]"),
    "ar": re.compile("[\u0620-\u064a]"),
    "es": re.compile(r"\b(?:de|el|la|los|las|en|que|para)\b", re.IGNORECASE),
    "it": re.compile(r"\b(?:di|il|la|che|per|con|una|della)\b", re.IGNORECASE),
    "de": re.compile(r"\b(?:der|die|das|den|dem|und|für|mit|von)\b", re.IGNORECASE),
}
ENGLISH = re.compile(
    r"\b(?:the|of|we|an|are|with|for|is|this|from|and|which|using)\b", re.IGNORECASE
)


def utc():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@contextmanager
def file_lock(cache_path, scope, timeout):
    """Coordinate simultaneous direct runners, including separate Windows processes."""
    digest = hashlib.sha256(os.path.normcase(str(cache_path.resolve())).encode()).hexdigest()
    path = Path(tempfile.gettempdir()) / f"multilangeval-{digest}-{scope}.lock"
    with path.open("a+b") as handle:
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (PermissionError, BlockingIOError):
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"another runner holds the {scope} lock") from None
                time.sleep(0.05)
        # Closing the handle also releases the advisory lock after an interruption.
        yield


def load_sources(arm):
    docs = []
    seen = set()
    for lang, filename in DIRECT_SOURCES[arm].items():
        with (DATA / "corpus" / filename).open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row["text"]
                if (
                    row["source"] != "human"
                    or row["doc_id"] in seen
                    or not text.strip()
                    or not NATIVE[lang].search(text)
                ):
                    raise ValueError(f"unexpected source or duplicate ID in {filename}")
                seen.add(row["doc_id"])
                docs.append((lang, row))
    return docs


def validate(result, lang, row):
    # Decode entities for inspection only. Save the provider's exact text in the cache.
    text = html.unescape(result["text"]).strip()
    words = re.findall("[A-Za-z]+", text)
    if (
        not result.get("engine")
        or text == row["text"].strip()
        or not ENGLISH.search(text)
        or len(words) < max(5, 0.2 * row["n_words"])
    ):
        raise ValueError("translation failed English or minimum length check")
    if lang in {"zh-CN", "ru", "ja", "ko", "ar"} and len(NATIVE[lang].findall(text)) > max(
        14, 0.05 * len(text)
    ):
        raise ValueError("translation retained substantial source script")


def fetch(translator, lang, row):
    for attempt in range(1, 4):
        try:
            result = translator._translate(row["text"], lang, "en")
        except Exception as exc:  # noqa: BLE001 -- never print provider exceptions or credentials
            # An HTTPError URL can contain the API key. Provider messages may include text.
            response = getattr(exc, "response", None)
            status = response.status_code if response is not None else None
            reason = f"HTTP {status}" if status else type(exc).__name__
            transient = status in {408, 429, 500, 502, 503, 504} or isinstance(
                exc, (requests.Timeout, requests.ConnectionError)
            )
            retry_after = response.headers.get("Retry-After") if response is not None else None
            delay = 2**attempt
            if retry_after:
                if not retry_after.isdigit() or int(retry_after) > 60:
                    transient = False
                else:
                    delay = max(delay, int(retry_after))
            if transient and attempt < 3:
                time.sleep(delay)
                continue
            doc_only = isinstance(exc, RuntimeError) and " stopped early after " in str(exc)
            return None, reason, attempt, not doc_only
        try:
            validate(result, lang, row)
        except (ValueError, TypeError, KeyError) as exc:
            return None, f"output check ({type(exc).__name__})", attempt, False
        return result, None, attempt, False


def run(arm, workers, cache_path):
    started = time.monotonic()
    print(f"start_utc={utc()} arm={arm} workers={workers}", flush=True)
    docs = load_sources(arm)
    with file_lock(cache_path, "cache", 30):
        if arm == "google":
            translator = GoogleTranslator(cache_path)
            backend = "google-cloud-v2" if os.getenv("GOOGLE_TRANSLATE_API_KEY") else "google-web"
            if backend == "google-web":
                import deep_translator.google as web

                # deep-translator omits a timeout on its public web request.
                web.requests = SimpleNamespace(get=partial(requests.get, timeout=(10, 60)))
        else:
            config = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
            translator = LLMTranslator(**config["methods"]["llm"], cache_path=cache_path)
            backend = translator.model

    counts = Counter()
    engines = Counter()
    keys = set()
    pending = []
    for lang, row in docs:
        key = translator.cache_key(row["text"], lang, "en")
        if key in keys:
            raise ValueError("duplicate source text in the same language")
        keys.add(key)
        if key in translator.cache:
            value = translator.cache[key]
            validate(value, lang, row)
            counts["cached"] += 1
            engines[value["engine"]] += 1
        else:
            pending.append((key, lang, row))
    print(f"backend={backend} cached={counts['cached']} pending={len(pending)}", flush=True)
    if pending and arm == "llm" and not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is missing")
    items = iter(pending)
    futures = {}
    stop = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while not stop and len(futures) < workers:
                item = next(items, None)
                if item is None:
                    break
                key, lang, row = item
                futures[pool.submit(fetch, translator, lang, row)] = (key, row["doc_id"])
            if not futures:
                break
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                key, doc_id = futures.pop(future)
                result, error, attempts, halt = future.result()
                counts["outer_retries"] += attempts - 1
                if error:
                    counts["failed"] += 1
                    stop |= halt
                    print(f"failed={doc_id} reason={error} attempts={attempts}", flush=True)
                    continue
                with file_lock(cache_path, "cache", 30):
                    translator.cache.put(key, result)
                counts["new"] += 1
                counts["provider_filter_retries"] += result.get("tries", 1) - 1
                engines[result["engine"]] += 1
                if counts["new"] % 10 == 0:
                    print(
                        f"new={counts['new']} elapsed_s={time.monotonic() - started:.2f}",
                        flush=True,
                    )
    remaining = len(pending) - counts["new"] - counts["failed"]
    print(
        f"end_utc={utc()} elapsed_s={time.monotonic() - started:.3f} "
        f"cached={counts['cached']} new={counts['new']} failed={counts['failed']} "
        f"unattempted={remaining} outer_retries={counts['outer_retries']} "
        f"successful_output_filter_retries={counts['provider_filter_retries']} "
        f"engines={dict(engines)}",
        flush=True,
    )
    return int(bool(counts["failed"] or remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("google", "llm"), required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with file_lock(args.cache, args.arm, 0):
        return run(args.arm, args.workers, args.cache)


if __name__ == "__main__":
    raise SystemExit(main())
