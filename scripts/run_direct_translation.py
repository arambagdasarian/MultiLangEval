"""Export cached native-to-English translations; add --score to run Pangram.

Example: python scripts/run_direct_translation.py --arm google --score --max-credits 650
"""

import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from contextlib import contextmanager

from multilangeval import DATA
from multilangeval.cache import JsonlCache
from multilangeval.corpus import DIRECT_SOURCES
from multilangeval.detect import Detector
from multilangeval.translate import GoogleTranslator, LLMTranslator

VERSION = "4.1"
MODEL = "anthropic/claude-haiku-5.5"
FILES = {"google": "google_translate.csv", "llm": "claude-haiku-5.5_translation.csv"}
FIELDS = [
    "doc_id", "source", "title", "method", "engine", "original_language", "target_language",
    "stage", "original_n_words", "n_words", "text", "fraction_ai", "fraction_ai_assisted",
    "fraction_human", "label", "pangram_version", "status",
]
SCORES = ("fraction_ai", "fraction_ai_assisted", "fraction_human")
OUTPUT = DATA / "results" / "direct_translation"
# data/raw is gitignored. Keep live jobs across restarts and out of the two study CSVs.
STATE = DATA / "raw" / "direct_translation_pangram.json"


@contextmanager
def exclusive_run(path):
    """OS releases the lock even when a process is killed mid-job."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("Another direct-translation export or scoring run holds the lock.") from exc
        yield


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_corpus(arm):
    docs = []
    ids = set()
    for lang, name in DIRECT_SOURCES[arm].items():
        path = DATA / "corpus" / name
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != 100:
            raise ValueError(f"Expected 100 native abstracts in {path}, found {len(rows)}")
        for row in rows:
            if row["doc_id"] in ids or row["source"] != "human" or not row["text"].strip():
                raise ValueError(f"Invalid or duplicate human document {row['doc_id']} in {name}")
            ids.add(row["doc_id"])
            docs.append((lang, row))
    return docs


def assemble(arm, docs, missing_status):
    translator = GoogleTranslator() if arm == "google" else LLMTranslator(model=MODEL, effort="low")
    path = OUTPUT / FILES[arm]
    previous = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Unexpected columns in existing result {path}")
            previous = {r["doc_id"]: r for r in reader}
    if previous.keys() - {doc["doc_id"] for _, doc in docs}:
        raise ValueError(f"Export would omit existing documents in {path}")
    rows = []
    for lang, doc in docs:
        row = dict.fromkeys(FIELDS, "")
        row.update(doc_id=doc["doc_id"], source=doc["source"], title=doc["title"],
                   method=translator.method, original_language=lang, target_language="en",
                   stage="direct_translation", original_n_words=doc["n_words"], status=missing_status)
        key = translator.cache_key(doc["text"], lang, "en")
        old = previous.get(doc["doc_id"])
        if old and any(str(row[k]) != old[k] for k in (
            "source", "title", "original_language", "original_n_words", "method", "target_language"
        )):
            raise ValueError(f"Existing output belongs to a different source for {doc['doc_id']}")
        if key in translator.cache:
            translation = translator.cache[key]
            text = translation["text"]
            if not text.strip():
                raise ValueError(f"Empty cached translation for {doc['doc_id']} ({arm})")
            row.update(text=text, engine=translation["engine"], n_words=len(text.split()))
        elif old and old["text"]:
            row.update(text=old["text"], engine=old["engine"], n_words=len(old["text"].split()))
        if old and old["status"] == "scored" and old["pangram_version"] == VERSION:
            if row["text"] != old["text"]:
                raise ValueError(f"Cached translation changed after scoring {doc['doc_id']} ({arm})")
            row.update({k: old[k] for k in (*SCORES, "label", "pangram_version", "status")})
        rows.append(row)
    return rows


def refresh(rows, cache, errors):
    pending = {}
    prior = {r["text"]: r for r in rows if r["text"] and r["status"] == "scored"}
    for row in rows:
        text = row["text"]
        if not text:
            continue
        if row["n_words"] < 50:
            row["status"] = "below_pangram_minimum"
            continue
        key = JsonlCache.key(text)
        if key in cache and str(cache[key].get("version")) == VERSION:
            result = cache[key]
            row.update({k: result[k] for k in SCORES})
            row.update(label=result["prediction_short"], pangram_version=VERSION, status="scored")
        elif text in prior:
            row.update({k: prior[text][k] for k in (*SCORES, "label", "pangram_version", "status")})
        elif row["status"] != "scored":
            row["status"] = errors.get(key, "pending_detection")
            if row["status"] == "pending_detection":
                pending[key] = text
    return pending


def export(grouped_rows):
    for arm, rows in grouped_rows.items():
        def write(stream, rows=rows):
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        atomic_write(OUTPUT / FILES[arm], write)
        print(f"{FILES[arm]}: {dict(Counter(r['status'] for r in rows))}", flush=True)


def units(text):
    return (len(text.split()) + 99) // 100


def batches(pending):
    batch, total = [], 0
    for key, text in sorted(pending.items()):
        cost = units(text)
        if cost > 1000:
            raise ValueError(f"Text {key} exceeds Pangram's per-job limit")
        if total + cost > 1000:
            yield batch
            batch, total = [], 0
        batch.append({"id": key, "text": text})
        total += cost
    if batch:
        yield batch


def save_state(state):
    atomic_write(STATE, lambda stream: json.dump(state, stream, ensure_ascii=False))


def collect_job(detector, state):
    job = state["active"]
    items, selector = job["items"], job["selector"]
    if not job.get("bulk_id"):
        # The same exact request body can be safely replayed after a lost submission response.
        token = JsonlCache.key("direct_translation", VERSION, selector, *(i["id"] for i in items))
        try:
            response = detector.client.submit_bulk(items=items, model=selector, idempotency_key=token)
        except ValueError as exc:
            # These HTTP rejections did not create a job. Other failures may hide an accepted job.
            rejected = re.match(r"Error returned by API: \[(400|401|403|413|422)\]", str(exc))
            if rejected:
                state["active"] = None
                save_state(state)
                raise RuntimeError(f"Pangram rejected the submission (HTTP {rejected[1]}).") from None
            raise
        job["bulk_id"] = response["bulk_id"]
        save_state(state)
    print(f"Collecting Pangram job {job['bulk_id']}", flush=True)
    detector.client.wait_for_bulk(job["bulk_id"], timeout=1800, poll_interval=3)
    results = detector.client.get_bulk_results(job["bulk_id"])
    expected = {i["id"] for i in items}
    received = set()
    for item in [*results["items"], *results.get("failed_items", [])]:
        key = item.get("id")
        if key not in expected:
            raise ValueError("Pangram returned an unrecognized item ID")
        result = item.get("result")
        if result:
            if any(k not in result for k in (*SCORES, "prediction_short", "version")):
                raise ValueError(f"Incomplete Pangram result for {key}; checkpoint retained")
            if key not in detector.cache or detector.cache[key] != result:
                detector.cache.put(key, result)
            if str(result["version"]) != VERSION:
                state["errors"][key] = "unexpected_pangram_version"
            else:
                state["errors"].pop(key, None)
        elif item.get("error") or item.get("stage") == "STAGE_FAILED":
            state["errors"].setdefault(key, "pangram_failed")
        else:
            continue
        received.add(key)
    if received != expected:
        raise ValueError("Pangram omitted expected results; checkpoint retained for recovery")
    state["active"] = None
    save_state(state)


def run(args):
    arms = list(FILES) if args.arm == "both" else [args.arm]
    grouped = {
        arm: assemble(arm, read_corpus(arm), getattr(args, arm + "_missing_status"))
        for arm in arms
    }
    rows = [r for group in grouped.values() for r in group]
    detector = Detector()
    state = (json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists()
             else {"active": None, "errors": {}})
    pending = refresh(rows, detector.cache, state["errors"])
    export(grouped)
    active = state["active"]
    already_submitted = {i["id"] for i in active["items"]} if active else set()
    new = {k: v for k, v in pending.items() if k not in already_submitted}
    cost = sum(units(t) for t in new.values())
    if active and not active.get("bulk_id"):
        cost += sum(units(i["text"]) for i in active["items"])
    print(f"{len(pending)} unique pending texts; at most {cost} new billing units "
          f"(${cost * 0.04:.2f} bulk).", flush=True)
    if not args.score:
        return
    if active and not already_submitted.issubset({JsonlCache.key(r["text"]) for r in rows}):
        raise SystemExit("An unfinished job includes another arm. Resume with --arm both.")
    if args.max_credits is None or args.max_credits < cost:
        raise SystemExit(f"Scoring needs --max-credits of at least {cost}; nothing submitted.")
    if active:
        collect_job(detector, state)
        refresh(rows, detector.cache, state["errors"])
        export(grouped)
        if any(state["errors"].get(k) == "unexpected_pangram_version" for k in already_submitted):
            raise SystemExit(f"Resumed job returned a different model version than {VERSION}.")
    for batch in batches(new):
        state["active"] = {"selector": args.model_selector, "items": batch, "bulk_id": None}
        save_state(state)
        start = time.monotonic()
        collect_job(detector, state)
        refresh(rows, detector.cache, state["errors"])
        export(grouped)
        print(f"Pangram batch completed in {time.monotonic() - start:.1f}s", flush=True)
        if any(state["errors"].get(i["id"]) == "unexpected_pangram_version" for i in batch):
            raise SystemExit(f"Received a different model version than {VERSION}; stopped scoring.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["google", "llm", "both"], default="both")
    parser.add_argument("--score", action="store_true", help="Submit eligible cached translations")
    parser.add_argument("--max-credits", type=int, help="Hard cap on new 100-word billing units")
    parser.add_argument("--model-selector", default="pangram-4.1",
                        help="Pangram API selector; only response version 4.1 is accepted")
    for arm in FILES:
        parser.add_argument(f"--{arm}-missing-status", default="translation_missing",
                            help="Status for documents without an available translation")
    with exclusive_run(STATE):
        run(parser.parse_args())
