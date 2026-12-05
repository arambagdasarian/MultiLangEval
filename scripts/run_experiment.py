"""Translate every document, score every version with Pangram, write one CSV.

For each document (human and AI), each method and each pivot language:
original -> forward (pivot) -> roundtrip (English). The original is scored once.
Translations and detections are cached, so a re-run or a larger --n only pays
for new texts. Stops before spending more Pangram credits than --max-credits.

    uv run python scripts/run_experiment.py --n 10 --langs yo es --out pilot.csv
"""

import argparse
import json

import pandas as pd
import yaml

from multilangeval import DATA, ROOT
from multilangeval.detect import Detector
from multilangeval.features import paired_tfidf_similarity
from multilangeval.translate import GoogleTranslator, LLMTranslator

cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
all_langs = cfg["languages"]["low_resource"] + cfg["languages"]["high_resource_control"]
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=cfg["corpus"]["n_docs"], help="documents per source")
parser.add_argument("--langs", nargs="+", default=all_langs)
parser.add_argument("--max-credits", type=int, default=200)
parser.add_argument("--out", default="results.csv")
args = parser.parse_args()


def load(name):
    return [json.loads(line) for line in (DATA / "corpus" / name).open()][: args.n]


docs = load("human_en.jsonl") + load("ai.jsonl")
llm = cfg["methods"]["llm"]
translators = [GoogleTranslator(), LLMTranslator(model=llm["model"], effort=llm["effort"])]

versions, failed = [], {}
for t in translators:
    for lang in args.langs:
        print(f"translating: {t.method} via {lang}", flush=True)
        for d in docs:
            try:
                forward, back = t.roundtrip(d["text"], lang)
            except RuntimeError as e:  # e.g. a provider filter that keeps firing
                failed[d["doc_id"]] = f"{t.method} via {lang}: {e}"
                continue
            base = {**d, "method": t.method, "lang": lang}
            versions.append({**base, "stage": "forward", "version": forward})
            versions.append({**base, "stage": "roundtrip", "version": back})
# Drop a document everywhere if any of its translations failed, so every
# comparison stays within the same set of documents.
for doc_id, why in failed.items():
    print(f"dropped {doc_id}: {why}")
versions = [v for v in versions if v["doc_id"] not in failed]
versions = [
    {**d, "method": "none", "lang": "en", "stage": "original", "version": d["text"]}
    for d in docs if d["doc_id"] not in failed
] + versions

detector = Detector()
texts = [v["version"] for v in versions]
credits = detector.cost(texts)
print(f"{len(texts)} versions, {credits} new Pangram credits (${credits * 0.05:.2f})")
if credits > args.max_credits:
    raise SystemExit(f"over --max-credits {args.max_credits}; raise it to continue")
results = detector.detect_many(texts)

rows = []
for v, r in zip(versions, results):
    rows.append({
        "doc_id": v["doc_id"],
        "source": v["source"],
        "title": v["title"],
        "method": v["method"],
        "lang": v["lang"],
        "stage": v["stage"],
        "n_words": len(v["version"].split()),
        "fraction_ai": r["fraction_ai"],
        "fraction_ai_assisted": r["fraction_ai_assisted"],
        "fraction_human": r["fraction_human"],
        "label": r["prediction_short"],
        "original": v["text"],
        "text": v["version"],
    })
df = pd.DataFrame(rows)
rt = df["stage"] == "roundtrip"
df.loc[rt, "tfidf_sim"] = paired_tfidf_similarity(
    df.loc[rt, "original"].tolist(), df.loc[rt, "text"].tolist()
)
df = df.drop(columns="original")

out = DATA / "results" / args.out
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"wrote {len(df)} rows -> {out.relative_to(ROOT)}")
summary = (
    df.groupby(["source", "method", "lang", "stage"], sort=False)
    .agg(mean_fraction_ai=("fraction_ai", "mean"),
         share_labelled_ai=("label", lambda s: s.eq("AI").mean()),
         tfidf_sim=("tfidf_sim", "mean"))
    .round(2)
)
print(summary.to_string())
