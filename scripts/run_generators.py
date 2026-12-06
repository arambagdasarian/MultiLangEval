"""Does Pangram catch AI text equally well from every company's model?

Each model writes an abstract for the same human titles, with the same prompt
used for the GPT-5 mini corpus (scripts/generate_ai.py). No translation: the
generated English is scored by Pangram directly.

This separates two readings of run_models.py, where only OpenAI translators
got human text flagged: either Pangram recognizes OpenAI text better in
general, or GPT models translate in a way that leaves more traces.

Generations are cached in data/corpus/generation_cache.jsonl (shared with
generate_ai.py, so the GPT-5 mini abstracts come free).

    uv run python scripts/run_generators.py --n 20
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from multilangeval import DATA, ROOT
from multilangeval.cache import JsonlCache
from multilangeval.corpus import clean_abstract
from multilangeval.detect import Detector
from multilangeval.llm import chat

PROMPT = (
    "Write the abstract of a statistics journal article titled \"{title}\". "
    "It should be about {n_words} words, a single paragraph of plain prose, "
    "with no title, no headings, no formulas or math symbols, and no citations. "
    "Output only the abstract."
)
MODELS = [
    "openai/gpt-5-mini",  # the generator of data/corpus/ai.jsonl
    "openai/gpt-6.2-sol",
    "openai/gpt-6.1-terra",
    "openai/gpt-6-luna",
    "anthropic/claude-haiku-5.5",
    "google/gemini-4-hydrogen",
    "x-ai/grok-4.7",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen4-max",
]

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=20, help="titles")
parser.add_argument("--effort", default="low")
parser.add_argument("--max-usd", type=float, default=4.0, help="OpenRouter spend cap")
parser.add_argument("--max-credits", type=int, default=250, help="Pangram credit cap")
parser.add_argument("--out", default="generators.csv")
args = parser.parse_args()

cache = JsonlCache(DATA / "corpus" / "generation_cache.jsonl")
human = [json.loads(line) for line in (DATA / "corpus" / "human_en.jsonl").open()][: args.n]
lock, spent = threading.Lock(), [0.0]


def generate(job):
    model, h = job
    prompt = PROMPT.format(title=h["title"], n_words=h["n_words"])
    key = JsonlCache.key(model, str(args.effort), prompt)
    if key not in cache:
        with lock:
            if spent[0] >= args.max_usd:
                return model, h, RuntimeError("spend cap reached")
        try:
            out = chat(model, prompt, args.effort)
        except RuntimeError as e:
            return model, h, e
        cache.put(key, out)
        with lock:
            spent[0] += out.get("cost_usd") or 0
    return model, h, clean_abstract(cache[key]["text"])


rows = []
with ThreadPoolExecutor(24) as pool:
    for model, h, text in pool.map(generate, [(m, h) for m in MODELS for h in human]):
        if isinstance(text, Exception):
            print(f"failed {model} {h['doc_id']}: {text}")
            continue
        rows.append({"generator": model, "paper_id": h["paper_id"], "title": h["title"],
                     "target_words": h["n_words"], "n_words": len(text.split()), "text": text})
print(f"OpenRouter spend this run: ${spent[0]:.2f}")

detector = Detector()
texts = [r["text"] for r in rows]
credits = detector.cost(texts)
print(f"{len(texts)} abstracts, {credits} new Pangram credits")
if credits > args.max_credits:
    raise SystemExit(f"over --max-credits {args.max_credits}; raise it to continue")
for r, res in zip(rows, detector.detect_many(texts)):
    r.update(fraction_ai=res["fraction_ai"], fraction_ai_assisted=res["fraction_ai_assisted"],
             fraction_human=res["fraction_human"], label=res["prediction_short"])

df = pd.DataFrame(rows)
out = DATA / "results" / args.out
df.to_csv(out, index=False)
print(f"wrote {len(df)} rows -> {out.relative_to(ROOT)}")
print(df.groupby("generator").agg(
    n=("label", "size"), labelled_ai=("label", lambda s: (s == "AI").sum()),
    not_human=("label", lambda s: (s != "Human").sum()), mean_fraction_ai=("fraction_ai", "mean"),
    length_ratio=("n_words", lambda s: (s / df.loc[s.index, "target_words"]).mean()),
).round(3).to_string())
