"""Generate the AI half of the corpus: one abstract per human title, length matched.

The generator comes from a different model family than the LLM translator, so a
detector's verdict after LLM translation can't be explained by the same model
having written and translated the text. Generations are cached, so re-running
or raising --n only pays for new titles.

    uv run python scripts/generate_ai.py --n 10
"""

import argparse
import json

import yaml

from multilangeval import DATA, ROOT
from multilangeval.cache import JsonlCache
from multilangeval.corpus import clean_abstract
from multilangeval.llm import chat

PROMPT = (
    "Write the abstract of a statistics journal article titled \"{title}\". "
    "It should be about {n_words} words, a single paragraph of plain prose, "
    "with no title, no headings, no formulas or math symbols, and no citations. "
    "Output only the abstract."
)

cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=cfg["corpus"]["n_docs"])
parser.add_argument("--model", default=cfg["generation"]["model"])
parser.add_argument("--effort", default=cfg["generation"]["effort"])
args = parser.parse_args()

cache = JsonlCache(DATA / "corpus" / "generation_cache.jsonl")
human = [json.loads(line) for line in (DATA / "corpus" / "human_en.jsonl").open()][: args.n]

rows, spent = [], 0.0
for h in human:
    prompt = PROMPT.format(title=h["title"], n_words=h["n_words"])
    key = JsonlCache.key(args.model, str(args.effort), prompt)
    if key not in cache:
        cache.put(key, chat(args.model, prompt, args.effort))
        spent += cache[key]["cost_usd"] or 0
    text = clean_abstract(cache[key]["text"])
    rows.append({
        "doc_id": f"ai-{h['paper_id']}",
        "source": "ai",
        "paper_id": h["paper_id"],
        "title": h["title"],
        "target_words": h["n_words"],
        "n_words": len(text.split()),
        "generator": cache[key]["engine"],
        "text": text,
    })

out = DATA / "corpus" / "ai.jsonl"
with out.open("w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

ratios = [r["n_words"] / r["target_words"] for r in rows]
print(f"wrote {len(rows)} AI abstracts -> {out.relative_to(ROOT)}  (new spend ${spent:.4f})")
print(f"length / target: min {min(ratios):.2f}, max {max(ratios):.2f}")
