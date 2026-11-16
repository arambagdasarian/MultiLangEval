# Data

| Path | Tracked in git | Contents |
|---|---|---|
| `raw/` | no | Source corpora (human-written and AI-generated English). Record here how each was obtained. |
| `translated/translation_cache.jsonl` | yes | Every translation produced, keyed by (method, source, target, text). |
| `detections/pangram_cache.jsonl` | yes | Every Pangram response, keyed by text hash. |

The two cache files are committed on purpose. Pangram credits and API calls are
paid for once and shared, so pull before running anything and push after.

## Sources

### Human: MADStat abstracts (`corpus/human.jsonl`, tracked)

- **Dataset:** MADStaText, the abstracts for the 83,331 papers in MADStat (36 statistics journals, 1975-2015).
- **URL:** Harvard Dataverse, doi:10.7910/DVN/YIXS6B, file `Raw-data-2019-12-version.RData`. The GitHub copy (ZhengTracyKe/MADStat-Text) only has stemmed abstracts with stop words removed, so it can't be used here.
- **License:** CC0. Cite Ji et al. (2021, JBES) and Ke et al. (2023, Annual Review of Statistics).
- **Build:** `uv run python scripts/build_corpus.py` downloads the file to `raw/madstat/` and writes `corpus/human.jsonl`.
- **Cleaning** (`src/multilangeval/corpus.py`): collapse line-wrap spaces; remove "Abstract"/"Summary" prefixes, publisher copyright lines, leftover HTML, and TeX escapes; turn curly quotes and Unicode hyphens into ASCII.
- **Filters:** published 2000-2015; 150-600 words; no formulas (no Greek letters or math symbols, at most 2 of `= < > { } $ \`, no "over cap"); no attached French résumé; first word not cut off; no duplicate titles or abstracts. 15,655 abstracts pass.
- **Sampling:** shuffle with seed 236, then take the first `n_docs`. Raising `n_docs` keeps the documents already chosen.

### AI: not generated yet

Each AI document will be generated from a human row's `title`, with length matched to its `n_words`.
