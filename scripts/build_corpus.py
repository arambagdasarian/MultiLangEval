"""Build the human half of the corpus from MADStat abstracts.

Downloads the raw MADStat file on first run (35 MB, about a minute to parse),
then writes data/corpus/human_en.jsonl. No API calls, no credits.

    uv run python scripts/build_corpus.py

AI twins are generated later from the `title` and `n_words` of each row.
"""

import yaml

from multilangeval import DATA, ROOT
from multilangeval.corpus import eligible_abstracts, load_papers, sample_human

cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())["corpus"]

papers = load_papers()
eligible = eligible_abstracts(
    papers, cfg["min_words"], cfg["max_words"], cfg["min_year"], cfg["max_year"]
)
human = sample_human(eligible, cfg["n_docs"], cfg["seed"])

out = DATA / "corpus" / "human_en.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
cols = ["doc_id", "source", "paper_id", "doi", "year", "journal", "title", "n_words", "text"]
human[cols].to_json(out, orient="records", lines=True, force_ascii=False)

print(f"papers in MADStat:       {len(papers):,}")
print(f"eligible after cleaning: {len(eligible):,}")
print(f"sampled:                 {len(human):,} -> {out.relative_to(ROOT)}")
print(f"words: median {human['n_words'].median():.0f}, range {human['n_words'].min()}-"
      f"{human['n_words'].max()}")
print(f"years: {human['year'].min()}-{human['year'].max()}")
print("journals:", human["journal"].value_counts().head(8).to_dict())
