"""Translate the non-English human abstracts (the 9 languages in
corpus.DIRECT_SOURCES["google"]) straight into English with one LLM, score the English with Pangram, and write one CSV.

This is the LLM arm of Leo's direct-translation study (the Google arm is
data/results/direct_translation/google_translate.csv). The output uses the same
columns and the same rule: translations under 50 words are not scored.

    uv run python scripts/run_direct_llm.py --model openai/gpt-6.1-terra
"""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor

from multilangeval import DATA, ROOT
from multilangeval.corpus import DIRECT_SOURCES
from multilangeval.detect import Detector
from multilangeval.translate import LLMTranslator

# Same languages and files as Leo's Google arm, so the two arms line up.
LANGUAGES = DIRECT_SOURCES["google"]
FIELDS = [
    "doc_id", "source", "title", "method", "engine", "original_language", "target_language",
    "stage", "original_n_words", "n_words", "text", "fraction_ai", "fraction_ai_assisted",
    "fraction_human", "label", "pangram_version", "status",
]
MIN_WORDS = 50

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="openai/gpt-6.1-terra")
parser.add_argument("--effort", default="low")
parser.add_argument("--max-credits", type=int, default=700)
parser.add_argument("--workers", type=int, default=16)
args = parser.parse_args()

docs = [
    (lang, json.loads(line))
    for lang, name in LANGUAGES.items()
    for line in (DATA / "corpus" / name).open(encoding="utf-8")
]
translator = LLMTranslator(model=args.model, effort=args.effort)


def translate(job):
    lang, doc = job
    try:
        return translator.translate(doc["text"], lang, "en"), None
    except RuntimeError as e:  # content filter that keeps firing
        return None, str(e)[:120]


rows = []
with ThreadPoolExecutor(args.workers) as pool:
    for (lang, doc), (text, error) in zip(docs, pool.map(translate, docs)):
        row = dict.fromkeys(FIELDS, "")
        row.update(doc_id=doc["doc_id"], source=doc["source"], title=doc["title"],
                   method="llm", original_language=lang, target_language="en",
                   stage="direct_translation", original_n_words=doc["n_words"])
        if text is None:
            row["status"] = f"translation_failed: {error}"
        else:
            key = translator.cache_key(doc["text"], lang, "en")
            row.update(text=text, engine=translator.cache[key]["engine"], n_words=len(text.split()))
            row["status"] = "below_pangram_minimum" if row["n_words"] < MIN_WORDS else "pending"
        rows.append(row)

detector = Detector()
to_score = [r for r in rows if r["status"] == "pending"]
credits = detector.cost([r["text"] for r in to_score])
print(f"{len(to_score)} translations to score, {credits} new Pangram credits")
if credits > args.max_credits:
    raise SystemExit(f"over --max-credits {args.max_credits}; raise it to continue")
for r, res in zip(to_score, detector.detect_many([r["text"] for r in to_score])):
    r.update(fraction_ai=res["fraction_ai"], fraction_ai_assisted=res["fraction_ai_assisted"],
             fraction_human=res["fraction_human"], label=res["prediction_short"],
             pangram_version=res.get("version", ""), status="scored")

out = DATA / "results" / "direct_translation" / f"{args.model.split('/')[-1]}_translation.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
print(f"wrote {len(rows)} rows -> {out.relative_to(ROOT)}")
