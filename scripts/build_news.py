"""Write data/corpus/news.jsonl: pre-2020 human-written news articles.

    uv run python scripts/build_news.py --n 100
"""

import argparse

import yaml

from multilangeval import ROOT
from multilangeval.news import OUT_FILE, build

cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())["corpus"]
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=cfg["n_docs"])
args = parser.parse_args()

df = build(args.n, cfg["min_words"], cfg["max_words"], cfg["seed"])
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_json(OUT_FILE, orient="records", lines=True, force_ascii=False)
print(f"wrote {len(df)} articles -> {OUT_FILE.relative_to(ROOT)}")
print(df["n_words"].describe().round().to_string())
