"""Write data/corpus/news_excerpts.jsonl: the opening ~200 words of pre-2020
news articles, cut at a sentence end. Used by the language screen, where
shorter texts halve the translation cost. Same article order as news.jsonl.

    uv run python scripts/build_news_excerpts.py --n 300
"""

import argparse

import yaml

from multilangeval import ROOT
from multilangeval.news import EXCERPT_FILE, build, excerpt

cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())["corpus"]
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=300)
parser.add_argument("--words", type=int, default=200)
args = parser.parse_args()

df = build(args.n, cfg["min_words"], cfg["max_words"], cfg["seed"])
df["text"] = df["text"].map(lambda t: excerpt(t, args.words))
df["n_words"] = df["text"].str.split().str.len()
df["doc_id"] = df["doc_id"].str.replace("news-", "newsx-")
df.to_json(EXCERPT_FILE, orient="records", lines=True, force_ascii=False)
print(f"wrote {len(df)} excerpts -> {EXCERPT_FILE.relative_to(ROOT)}")
print(df["n_words"].describe().round().to_string())
print("characters per excerpt:", round(df["text"].str.len().mean()))
