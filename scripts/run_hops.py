"""Does human text become more AI-like the more times it is translated?

Each document goes through a chain of languages. After every hop the current
text is translated back to English and that English version is scored:

    hops 1: en -> L1 -> en
    hops 2: en -> L1 -> L2 -> en
    ...
    hops k: en -> L1 -> ... -> Lk -> en

The default chain starts with Daniel's yo-ar-ru chain, so those hops come
from the cache for free, then adds Armenian, Swahili and Amharic.
Only English versions are scored (Pangram is unreliable in low-resource
languages, see demo.md). Stops before spending more than --max-credits.

    uv run python scripts/run_hops.py --corpus human news --n 100 --hops 6
    uv run python scripts/run_hops.py --corpus human --chain es fr de it pt ja --out hops_highres.csv
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import yaml

from multilangeval import DATA, ROOT
from multilangeval.detect import Detector
from multilangeval.features import paired_tfidf_similarity
from multilangeval.translate import GoogleTranslator, LLMTranslator

DEFAULT_CHAIN = ["yo", "ar", "ru", "hy", "sw", "am"]
CORPUS_FILES = {"human": "human_en.jsonl", "news": "news.jsonl", "ai": "ai.jsonl"}

cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--corpus", nargs="+", default=["human", "news"], choices=CORPUS_FILES)
parser.add_argument("--n", type=int, default=cfg["corpus"]["n_docs"], help="documents per corpus")
parser.add_argument("--chain", nargs="+", default=DEFAULT_CHAIN)
parser.add_argument("--hops", type=int, default=None, help="use the first k languages of --chain")
parser.add_argument("--methods", nargs="+", default=["mt", "llm"], choices=["mt", "llm"])
parser.add_argument("--max-credits", type=int, default=1500)
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--out", default="hops.csv")
args = parser.parse_args()
chain_langs = args.chain[: args.hops] if args.hops else args.chain


def load(corpus):
    rows = [json.loads(line) for line in (DATA / "corpus" / CORPUS_FILES[corpus]).open()]
    return [{**r, "corpus": "madstat" if corpus == "human" else corpus} for r in rows[: args.n]]


docs = [d for c in args.corpus for d in load(c)]
llm = cfg["methods"]["llm"]
translators = {
    "mt": GoogleTranslator(),
    "llm": LLMTranslator(model=llm["model"], effort=llm["effort"]),
}
translators = [translators[m] for m in args.methods]


def chain(t, d):
    rows, text, src = [], d["text"], "en"
    for hop, lang in enumerate(chain_langs, start=1):
        text = t.translate(text, src, lang)
        src = lang
        rows.append({**d, "method": t.method, "hops": hop, "via": "-".join(chain_langs[:hop]),
                     "version": t.translate(text, lang, "en")})
    return rows


def safe_chain(t, d):
    try:
        return chain(t, d)
    except (RuntimeError, requests.RequestException) as e:  # provider filter, network error
        return e


versions, failed = [], {}
for t in translators:
    print(f"translating: {t.method} chain {'-'.join(chain_langs)} on {len(docs)} docs", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for d, rows in zip(docs, pool.map(lambda d, t=t: safe_chain(t, d), docs)):
            if isinstance(rows, Exception):
                failed[d["doc_id"]] = f"{t.method}: {rows}"
            else:
                versions.extend(rows)
# Drop a document from every condition if any of its chains failed, so each
# hop count is compared on the same documents.
for doc_id, why in failed.items():
    print(f"dropped {doc_id}: {why}")
versions = [
    {**d, "method": "none", "hops": 0, "via": "", "version": d["text"]}
    for d in docs if d["doc_id"] not in failed
] + [v for v in versions if v["doc_id"] not in failed]

detector = Detector()
texts = [v["version"] for v in versions]
credits = detector.cost(texts)
print(f"{len(texts)} versions, {credits} new Pangram credits (${credits * 0.05:.2f})")
if credits > args.max_credits:
    raise SystemExit(f"over --max-credits {args.max_credits}; raise it to continue")
results = detector.detect_many(texts)

df = pd.DataFrame([{
    "doc_id": v["doc_id"], "corpus": v["corpus"], "source": v["source"], "method": v["method"],
    "hops": v["hops"], "via": v["via"], "n_words": len(v["version"].split()),
    "fraction_ai": r["fraction_ai"], "fraction_ai_assisted": r["fraction_ai_assisted"],
    "fraction_human": r["fraction_human"], "label": r["prediction_short"],
    "original": v["text"], "text": v["version"],
} for v, r in zip(versions, results)])
df["tfidf_sim"] = paired_tfidf_similarity(df["original"].tolist(), df["text"].tolist())
df = df.drop(columns="original")

out = DATA / "results" / args.out
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"wrote {len(df)} rows -> {out.relative_to(ROOT)}")
print(df.groupby(["corpus", "method", "hops"])
      .agg(mean_fraction_ai=("fraction_ai", "mean"),
           share_ai=("label", lambda s: s.eq("AI").mean()),
           share_not_human=("label", lambda s: s.ne("Human").mean()),
           tfidf_sim=("tfidf_sim", "mean"))
      .round(2).to_string())
