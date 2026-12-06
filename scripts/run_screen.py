"""Which languages make human writing look AI-generated? A two-stage screen.

Stage 1 screens many languages with one round trip each (en -> L -> en) on
the same news excerpts. Stage 2 re-tests languages on fresh excerpts, so the
reported rates are not inflated by picking winners out of many (winner's
curse): by default the top languages plus the lowest as controls, or an
explicit --languages list to test hypotheses raised by stage 1.

Languages: Korean, French and Armenian (anchors from the combination
experiment) plus a seeded random sample from Google Translate's languages,
without duplicates and regional variants.

Only English is scored by Pangram. Spending is capped in code.

    uv run python scripts/run_screen.py --stage 1 --dry-run
    uv run python scripts/run_screen.py --stage 1
    uv run python scripts/run_screen.py --stage 2 --languages ko fr ja zh-CN es de it pt pl hy
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from scipy import stats

from multilangeval import DATA, ROOT
from multilangeval.cache import JsonlCache
from multilangeval.detect import Detector, detect_with_budget
from multilangeval.features import paired_tfidf_similarity
from multilangeval.scoring import bh
from multilangeval.translate import BudgetExceeded, GoogleTranslator

ANCHORS = ["ko", "fr", "hy"]
SKIP = {"en", "iw", "jw", "zh", "fr-CA", "pt-PT", "ms-Arab", "pa-Arab", "zh-TW"}
GOOGLE_USD_PER_MCHAR = 20.0
STAGE_DOCS = {1: (0, 50), 2: (50, 100)}  # excerpt rows; stage 2 texts are new

parser = argparse.ArgumentParser()
parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
parser.add_argument("--n-languages", type=int, default=40)
parser.add_argument("--top", type=int, default=8, help="stage 2: top languages to confirm")
parser.add_argument("--controls", type=int, default=2, help="stage 2: lowest languages")
parser.add_argument("--languages", nargs="+", help="stage 2: test these languages instead of top/controls")
parser.add_argument("--google-usd", type=float, default=100)
parser.add_argument("--pangram-usd", type=float, default=450)
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--seed", type=int, default=236)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

langs_all = json.loads((DATA / "google_languages.json").read_text())
names = {l["language"]: l["name"] for l in langs_all}
if args.stage == 1:
    pool = sorted(c for c in names if c not in SKIP and c not in ANCHORS)
    langs = ANCHORS + random.Random(args.seed).sample(pool, args.n_languages - len(ANCHORS))
elif args.languages:
    langs = args.languages
else:
    s1 = pd.read_csv(DATA / "results" / "screen_stage1_summary.csv").sort_values(
        ["flag_rate", "mean_fraction_ai"], ascending=False)
    langs = s1["code"].head(args.top).tolist() + s1["code"].tail(args.controls).tolist()
print(f"stage {args.stage}: {len(langs)} languages: " + ", ".join(f"{names[c]} ({c})" for c in langs))

rows = [json.loads(line) for line in (DATA / "corpus" / "news_excerpts.jsonl").open()]
lo, hi = STAGE_DOCS[args.stage]
docs = rows[lo:hi]
chars = sum(len(d["text"]) for d in docs) * 2 * len(langs)
print(f"{len(docs)} excerpts x {len(langs)} languages = {len(docs) * len(langs)} round trips; "
      f"about {chars / 1e6:.2f}M characters (${chars / 1e6 * GOOGLE_USD_PER_MCHAR:.0f}), "
      f"{len(docs) * (len(langs) + 1)} Pangram texts")
if chars / 1e6 * GOOGLE_USD_PER_MCHAR > args.google_usd:
    raise SystemExit(f"estimate over --google-usd {args.google_usd}")
if args.dry_run:
    raise SystemExit(0)

GoogleTranslator.char_budget = int(args.google_usd / GOOGLE_USD_PER_MCHAR * 1e6)
mt = GoogleTranslator()


def roundtrip(job):
    d, lang = job
    try:
        _, back = mt.roundtrip(d["text"], lang)
        return {**d, "lang": lang, "version": back}
    except BudgetExceeded:
        raise
    except Exception as e:  # noqa: BLE001 - one failed language must not stop the run
        return {**d, "lang": lang, "error": str(e)[:200]}


jobs = [(d, lang) for lang in langs for d in docs]
with ThreadPoolExecutor(args.workers) as pool:
    results = list(pool.map(roundtrip, jobs))
errors = [r for r in results if "error" in r]
versions = [r for r in results if "error" not in r]
print(f"translated {len(versions)} round trips, {len(errors)} failed; Google characters sent "
      f"{GoogleTranslator.chars_sent:,} (${GoogleTranslator.chars_sent / 1e6 * GOOGLE_USD_PER_MCHAR:.2f})")
for e in errors[:5]:
    print("  failed:", e["lang"], e["error"])

detector = Detector()
texts = [d["text"] for d in docs] + [v["version"] for v in versions]
spent = detect_with_budget(detector, texts, args.pangram_usd)
print(f"Pangram spent: ${spent:.2f}")

out_rows = []
for v in [{**d, "lang": "en", "version": d["text"]} for d in docs] + versions:
    key = JsonlCache.key(v["version"])
    if key not in detector.cache:
        continue
    r = detector.cache[key]
    out_rows.append({"doc_id": v["doc_id"], "lang": v["lang"], "language": names.get(v["lang"], "English"),
                     "n_words": len(v["version"].split()), "fraction_ai": r["fraction_ai"],
                     "label": r["prediction_short"], "original": v["text"], "text": v["version"]})
df = pd.DataFrame(out_rows)
df["tfidf_sim"] = paired_tfidf_similarity(df["original"].tolist(), df["text"].tolist())
orig_words = df[df["lang"] == "en"].set_index("doc_id")["n_words"]
df["broken"] = (df["lang"] != "en") & ((df["n_words"] < 0.6 * df["doc_id"].map(orig_words))
                                       | (df["tfidf_sim"] < 0.3))
df["flagged"] = df["label"].ne("Human")
df.drop(columns="original").to_csv(DATA / "results" / f"screen_stage{args.stage}.csv", index=False)

ok = df[(df["lang"] != "en") & ~df["broken"]]
summary = ok.groupby(["lang", "language"]).agg(
    n=("flagged", "size"), flagged=("flagged", "sum"), flag_rate=("flagged", "mean"),
    labelled_ai=("label", lambda s: s.eq("AI").mean()), mean_fraction_ai=("fraction_ai", "mean"),
    tfidf_sim=("tfidf_sim", "mean")).reset_index().rename(columns={"lang": "code"})
summary["broken"] = summary["code"].map(df[df["broken"]].groupby("lang").size()).fillna(0).astype(int)
# Each language against the pooled rate of all other languages (Fisher), BH across languages.
tot_f, tot_n = summary["flagged"].sum(), summary["n"].sum()
summary["p"] = [stats.fisher_exact([[f, n - f], [tot_f - f, tot_n - n - (tot_f - f)]]).pvalue
                for f, n in zip(summary["flagged"], summary["n"])]
summary["p_bh"] = bh(summary["p"])
summary = summary.sort_values(["flag_rate", "mean_fraction_ai"], ascending=False)
summary.to_csv(DATA / "results" / f"screen_stage{args.stage}_summary.csv", index=False)
print(f"originals flagged: {df[df['lang'] == 'en']['flagged'].sum()} of {len(docs)}")
pd.set_option("display.width", 200)
print(summary.round(3).to_string(index=False))
print(f"wrote -> {(DATA / 'results').relative_to(ROOT)}/screen_stage{args.stage}*.csv")
