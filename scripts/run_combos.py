"""Which languages make human writing look AI-generated after translation?

Human-written English texts (MADStat abstracts and pre-2020 news) are sent
through 3-language Google Translate chains drawn from a pool of languages,
and the English back-translation after every hop is scored by Pangram:

    hop 1: en -> L1 -> en
    hop 2: en -> L1 -> L2 -> en
    hop 3: en -> L1 -> L2 -> L3 -> en

With 6 languages there are 6*5*4 = 120 ordered chains of distinct languages.
Instead of running all of them on every document, each document gets
--chains-per-doc chains drawn so that every language appears equally often
at every position (a balanced incomplete design), which is enough to estimate
each language's effect.

Spending is capped in code:
  --google-usd   stop before sending more characters than this buys
                 ($20 per million characters, Cloud Translation v2)
  --pangram-usd  stop before the Pangram balance has dropped by more than this

    uv run python scripts/run_combos.py --dry-run
    uv run python scripts/run_combos.py
"""

import argparse
import itertools
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from multilangeval import DATA, ROOT
from multilangeval.cache import JsonlCache
from multilangeval.detect import Detector, credits_for
from multilangeval.features import paired_tfidf_similarity
from multilangeval.translate import BudgetExceeded, GoogleTranslator

POOL = ["fr", "ko", "ru", "ar", "yo", "hy"]
GOOGLE_USD_PER_MCHAR = 20.0

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=100, help="documents per corpus")
parser.add_argument("--languages", nargs="+", default=POOL)
parser.add_argument("--chains-per-doc", type=int, default=3)
parser.add_argument("--google-usd", type=float, default=200)
parser.add_argument("--pangram-usd", type=float, default=950)
parser.add_argument("--batch", type=int, default=400, help="texts per Pangram bulk job")
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--seed", type=int, default=236)
parser.add_argument("--dry-run", action="store_true", help="print the design and cost estimate")
parser.add_argument("--out", default="combos.csv")
args = parser.parse_args()


def load(name, corpus):
    rows = [json.loads(line) for line in (DATA / "corpus" / name).open()][: args.n]
    return [{"doc_id": r["doc_id"], "corpus": corpus, "text": r["text"]} for r in rows]


def assign_chains(docs):
    """Give each document distinct chains so that, over all slots, each
    language fills each position equally often."""
    perms = list(itertools.permutations(args.languages, 3))
    n_slots = len(docs) * args.chains_per_doc
    pool = (perms * (n_slots // len(perms) + 1))[:n_slots]
    rng = random.Random(args.seed)
    for _ in range(1000):
        rng.shuffle(pool)
        chunks = [pool[i::len(docs)] for i in range(len(docs))]
        if all(len(set(c)) == len(c) for c in chunks):
            return [(d, c) for d, chunk in zip(docs, chunks) for c in chunk]
    raise RuntimeError("could not assign distinct chains per document")


docs = load("human_en.jsonl", "madstat") + load("news.jsonl", "news")
plan = assign_chains(docs)
pos_counts = pd.DataFrame([c for _, c in plan]).apply(pd.Series.value_counts)
print(f"{len(docs)} documents, {len(plan)} chains, {len(plan) * 3} translated versions")
print("language counts at each position:\n" + pos_counts.to_string())

# Cost estimate. Characters: each hop sends the current text forward and the
# result back; non-English text is assumed to be as long as its source.
# Chains of one document that share a first language share hop 1 (cached).
mt = GoogleTranslator()
est_chars = 0
seen = set()
for d, chain in plan:
    n = len(d["text"])
    for hop in range(1, 4):
        prefix = (d["doc_id"], chain[:hop])
        if prefix in seen:
            continue
        seen.add(prefix)
        est_chars += 2 * n  # forward to chain[hop-1], back to English
est_credits = len(docs) + len(seen)
est_google = est_chars / 1e6 * GOOGLE_USD_PER_MCHAR
print(f"estimate: {est_chars / 1e6:.1f}M Google characters (${est_google:.0f}), "
      f"about {est_credits} Pangram texts")
if est_google > args.google_usd:
    raise SystemExit(f"estimate over --google-usd {args.google_usd}; reduce --n or --chains-per-doc")
if args.dry_run:
    raise SystemExit(0)

GoogleTranslator.char_budget = int(args.google_usd / GOOGLE_USD_PER_MCHAR * 1e6)


def run_chain(item):
    d, chain = item
    rows, text, src = [], d["text"], "en"
    try:
        for hop, lang in enumerate(chain, start=1):
            text = mt.translate(text, src, lang)
            src = lang
            rows.append({**d, "l1": chain[0], "l2": chain[1], "l3": chain[2], "hops": hop,
                         "via": "-".join(chain[:hop]), "last_lang": lang,
                         "version": mt.translate(text, lang, "en")})
    except BudgetExceeded:
        raise
    except Exception as e:  # noqa: BLE001 - one failed chain must not stop the run
        return d, chain, e
    return d, chain, rows


t0 = time.time()
versions, failed = [], []
with ThreadPoolExecutor(args.workers) as pool:
    for i, (d, chain, rows) in enumerate(pool.map(run_chain, plan), start=1):
        if isinstance(rows, Exception):
            failed.append((d["doc_id"], chain, str(rows)[:200]))
        else:
            versions.extend(rows)
        if i % 50 == 0:
            print(f"  {i}/{len(plan)} chains, {GoogleTranslator.chars_sent / 1e6:.2f}M chars "
                  f"(${GoogleTranslator.chars_sent / 1e6 * GOOGLE_USD_PER_MCHAR:.0f}), "
                  f"{time.time() - t0:.0f}s", flush=True)
print(f"translated {len(plan) - len(failed)} chains, {len(failed)} failed; "
      f"Google characters sent: {GoogleTranslator.chars_sent:,} "
      f"(${GoogleTranslator.chars_sent / 1e6 * GOOGLE_USD_PER_MCHAR:.2f})")
for f in failed[:10]:
    print("  failed:", f)

versions = [{**d, "l1": "", "l2": "", "l3": "", "hops": 0, "via": "", "last_lang": "en",
             "version": d["text"]} for d in docs] + versions

# Pangram, in bulk jobs, checking the real balance between jobs.
detector = Detector()
client = detector.client
start_balance = float(client.get_balance()["available_balance_usd"])
todo = list(dict.fromkeys(v["version"] for v in versions
                          if JsonlCache.key(v["version"]) not in detector.cache))
print(f"Pangram: {len(todo)} new texts ({sum(credits_for(t) for t in todo)} units), "
      f"balance ${start_balance:.2f}")
usd_per_unit = 0.06  # conservative until measured
for i in range(0, len(todo), args.batch):
    batch = todo[i:i + args.batch]
    spent = start_balance - float(client.get_balance()["available_balance_usd"])
    next_cost = sum(credits_for(t) for t in batch) * usd_per_unit
    if spent + next_cost > args.pangram_usd:
        print(f"stopping Pangram: spent ${spent:.2f}, next batch about ${next_cost:.2f}, "
              f"cap ${args.pangram_usd}")
        break
    detector.detect_many(batch)
    spent_now = start_balance - float(client.get_balance()["available_balance_usd"])
    units_done = sum(credits_for(t) for t in todo[: i + len(batch)])
    if spent_now > 0:
        usd_per_unit = max(spent_now / units_done, 0.01)
    print(f"  scored {i + len(batch)}/{len(todo)}, spent ${spent_now:.2f} "
          f"(${usd_per_unit:.3f}/unit)", flush=True)
spent = start_balance - float(client.get_balance()["available_balance_usd"])
print(f"Pangram spent this run: ${spent:.2f}")

rows = []
for v in versions:
    key = JsonlCache.key(v["version"])
    if key not in detector.cache:
        continue
    r = detector.cache[key]
    w = r.get("windows") or []
    n = np.array([x["word_count"] for x in w], dtype=float)
    s = np.array([x["ai_assistance_score"] for x in w], dtype=float)
    rows.append({
        "doc_id": v["doc_id"], "corpus": v["corpus"], "l1": v["l1"], "l2": v["l2"],
        "l3": v["l3"], "hops": v["hops"], "via": v["via"], "last_lang": v["last_lang"],
        "n_words": len(v["version"].split()), "fraction_ai": r["fraction_ai"],
        "fraction_ai_assisted": r["fraction_ai_assisted"], "fraction_human": r["fraction_human"],
        "window_score": float((s * n).sum() / n.sum()) if n.sum() else np.nan,
        "label": r["prediction_short"], "original": v["text"], "text": v["version"],
    })
df = pd.DataFrame(rows).drop_duplicates(["doc_id", "via"])
df["tfidf_sim"] = paired_tfidf_similarity(df["original"].tolist(), df["text"].tolist())
df = df.drop(columns="original")
out = DATA / "results" / args.out
df.to_csv(out, index=False)
print(f"wrote {len(df)} rows -> {out.relative_to(ROOT)}")
print(df.groupby(["corpus", "hops"]).agg(
    n=("label", "size"), flagged=("label", lambda s: s.ne("Human").mean()),
    labelled_ai=("label", lambda s: s.eq("AI").mean()), mean_ai=("fraction_ai", "mean"),
    tfidf_sim=("tfidf_sim", "mean")).round(3).to_string())
