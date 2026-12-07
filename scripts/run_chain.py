"""Chained round-trip: English -> Yoruba -> Arabic -> Russian -> English.

Each hop count gets its own English back-translation, so detection and drift
can be plotted against the number of hops:

    hops 1: en -> yo -> en              (same text as the Yoruba round-trip)
    hops 2: en -> yo -> ar -> en
    hops 3: en -> yo -> ar -> ru -> en

Only the English versions are scored. Run after run_experiment.py so the
original and Yoruba round-trip scores are already cached.

    uv run python scripts/run_chain.py --n 40
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yaml

from multilangeval import DATA, ROOT
from multilangeval.detect import Detector
from multilangeval.features import paired_tfidf_similarity
from multilangeval.translate import GoogleTranslator, LLMTranslator

CHAIN = ["yo", "ar", "ru"]

cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=cfg["corpus"]["n_docs"])
parser.add_argument("--max-credits", type=int, default=400)
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--out", default="chain.csv")
args = parser.parse_args()


def load(name):
    return [json.loads(line) for line in (DATA / "corpus" / name).open()][: args.n]


docs = load("human_en.jsonl") + load("ai.jsonl")
llm = cfg["methods"]["llm"]
translators = [GoogleTranslator(), LLMTranslator(model=llm["model"], effort=llm["effort"])]


def chain(t, d):
    """English back-translation after each hop."""
    rows, text, src = [], d["text"], "en"
    for hop, lang in enumerate(CHAIN, start=1):
        text = t.translate(text, src, lang)
        src = lang
        rows.append({**d, "method": t.method, "hops": hop, "via": "-".join(CHAIN[:hop]),
                     "version": t.translate(text, lang, "en")})
    return rows


def safe_chain(t, d):
    try:
        return chain(t, d)
    except RuntimeError as e:  # e.g. a provider filter that keeps firing
        return e


versions, failed = [], {}
for t in translators:
    print(f"translating: {t.method} chain {'-'.join(CHAIN)}", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for d, rows in zip(docs, pool.map(lambda d, t=t: safe_chain(t, d), docs)):
            if isinstance(rows, Exception):
                failed[d["doc_id"]] = f"{t.method}: {rows}"
            else:
                versions.extend(rows)
for doc_id, why in failed.items():
    print(f"dropped {doc_id}: {why}")
versions = [
    {**d, "method": "none", "hops": 0, "via": "", "version": d["text"]}
    for d in docs if d["doc_id"] not in failed
] + [v for v in versions if v["doc_id"] not in failed]

detector = Detector()
texts = [v["version"] for v in versions]
credits = detector.cost(texts)
print(f"{len(texts)} versions, {credits} new Pangram credits")
if credits > args.max_credits:
    raise SystemExit(f"over --max-credits {args.max_credits}; raise it to continue")
results = detector.detect_many(texts)

df = pd.DataFrame([{
    "doc_id": v["doc_id"], "source": v["source"], "method": v["method"], "hops": v["hops"],
    "via": v["via"], "n_words": len(v["version"].split()), "fraction_ai": r["fraction_ai"],
    "fraction_ai_assisted": r["fraction_ai_assisted"], "fraction_human": r["fraction_human"],
    "label": r["prediction_short"], "original": v["text"], "text": v["version"],
} for v, r in zip(versions, results)])
df["tfidf_sim"] = paired_tfidf_similarity(df["original"].tolist(), df["text"].tolist())
df = df.drop(columns="original")

out = DATA / "results" / args.out
df.to_csv(out, index=False)
print(f"wrote {len(df)} rows -> {out.relative_to(ROOT)}")
print(df.groupby(["source", "method", "hops"])
      .agg(mean_fraction_ai=("fraction_ai", "mean"),
           share_labelled_ai=("label", lambda s: s.eq("AI").mean()),
           tfidf_sim=("tfidf_sim", "mean"))
      .round(2).to_string())
