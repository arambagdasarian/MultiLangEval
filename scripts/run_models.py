"""Which translator pushes human text toward AI as hops increase?

The same human abstracts go through the same language chain with many
translators: Google Translate and several LLMs from different companies.
The English back-translation after every hop is scored by Pangram:

    hops 1: en -> ko -> en
    hops 2: en -> ko -> ar -> en
    hops 3: en -> ko -> ar -> ru -> en

Korean comes first because it raised the human flag rate the most in the
Google language-combination run (analyze_combos.py).

OpenRouter spending is capped in code: once --max-usd has been spent in this
run, no new LLM call is made and the documents still unfinished for that
model are left out. Translations and detections are cached.

    uv run python scripts/run_models.py --n 20
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from multilangeval import DATA, ROOT
from multilangeval.detect import Detector
from multilangeval.features import paired_tfidf_similarity
from multilangeval.translate import GoogleTranslator, LLMTranslator

CHAIN = ["ko", "ar", "ru"]
MODELS = [
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6.2-sol",
    "openai/gpt-6.1-terra",
    "openai/gpt-6-luna",
    "google/gemini-4-hydrogen",
    "x-ai/grok-4.7",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen4-max",
]

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=20, help="human abstracts")
parser.add_argument("--max-usd", type=float, default=10.0, help="OpenRouter spend cap")
parser.add_argument("--max-credits", type=int, default=700, help="Pangram credit cap")
parser.add_argument("--workers", type=int, default=24)
parser.add_argument("--out", default="models.csv")
args = parser.parse_args()


class OverBudget(RuntimeError):
    pass


class CappedLLM(LLMTranslator):
    """LLM translator that refuses new calls once the run's spend reaches the cap."""

    spent = 0.0
    lock = threading.Lock()

    def _translate(self, text, src, tgt):
        with CappedLLM.lock:
            if CappedLLM.spent >= args.max_usd:
                raise OverBudget(f"spend cap ${args.max_usd} reached")
        out = super()._translate(text, src, tgt)
        with CappedLLM.lock:
            CappedLLM.spent += out.get("cost_usd") or 0
        return out


docs = [json.loads(line) for line in (DATA / "corpus" / "human_en.jsonl").open()][: args.n]
translators = {"google": GoogleTranslator()}
translators.update({m: CappedLLM(model=m, effort="low") for m in MODELS})


def chain(name, d):
    """English back-translation after each hop, or the error that stopped it."""
    t, rows, text, src = translators[name], [], d["text"], "en"
    try:
        for hop, lang in enumerate(CHAIN, start=1):
            text = t.translate(text, src, lang)
            src = lang
            rows.append({"doc_id": d["doc_id"], "translator": name, "hops": hop,
                         "via": "-".join(CHAIN[:hop]), "version": t.translate(text, lang, "en")})
    except RuntimeError as e:  # content filter that keeps firing, or the spend cap
        return name, d["doc_id"], e
    return name, d["doc_id"], rows


jobs = [(name, d) for name in translators for d in docs]
versions, failed = [], {}
with ThreadPoolExecutor(args.workers) as pool:
    for i, (name, doc_id, out) in enumerate(pool.map(lambda j: chain(*j), jobs), 1):
        if isinstance(out, Exception):
            failed[(name, doc_id)] = str(out)[:120]
        else:
            versions.extend(out)
        if i % 20 == 0:
            print(f"{i}/{len(jobs)} chains done, OpenRouter spend ${CappedLLM.spent:.2f}", flush=True)
print(f"OpenRouter spend this run: ${CappedLLM.spent:.2f}")
for (name, doc_id), why in failed.items():
    print(f"failed {name} {doc_id}: {why}")

text_of = {d["doc_id"]: d["text"] for d in docs}
versions = [
    {"doc_id": d["doc_id"], "translator": "none", "hops": 0, "via": "", "version": d["text"]}
    for d in docs
] + versions

detector = Detector()
texts = [v["version"] for v in versions]
credits = detector.cost(texts)
print(f"{len(texts)} versions, {credits} new Pangram credits")
if credits > args.max_credits:
    raise SystemExit(f"over --max-credits {args.max_credits}; raise it to continue")
results = detector.detect_many(texts)

df = pd.DataFrame([{
    **{k: v[k] for k in ("doc_id", "translator", "hops", "via")},
    "n_words": len(v["version"].split()),
    "fraction_ai": r["fraction_ai"],
    "fraction_ai_assisted": r["fraction_ai_assisted"],
    "fraction_human": r["fraction_human"],
    "label": r["prediction_short"],
    "text": v["version"],
} for v, r in zip(versions, results)])
df["tfidf_sim"] = paired_tfidf_similarity([text_of[i] for i in df["doc_id"]], df["text"].tolist())
orig_words = df[df["hops"] == 0].set_index("doc_id")["n_words"]
# A failed translation (cut short or garbled) is not a detector result.
df["broken"] = (df["n_words"] / df["doc_id"].map(orig_words) < 0.6) | (df["tfidf_sim"] < 0.3)

out = DATA / "results" / args.out
df.to_csv(out, index=False)
print(f"wrote {len(df)} rows -> {out.relative_to(ROOT)}")
