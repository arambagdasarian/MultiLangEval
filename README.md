# Lost in Translation: Machine Translation Makes Human Writing Look AI-Generated

STAT 236 (Sparse Inference, Network and Text Analysis), Fall 2026, course project.
Aram Bagdasarian, Leo Liu, Daniel Fang.

- **Website:** https://arambagdasarian.github.io/lost-in-translation/
- **Report:** [`report/main.pdf`](report/main.pdf) (source in [`report/main.tex`](report/main.tex))
- **Every experiment and number, with its files:** [`FINDINGS.md`](FINDINGS.md)

## Question

Researchers who don't write in English often translate their work before publishing, and journals
increasingly screen submissions with AI detectors. We ask two questions:

1. Can translation hide AI-written text from a detector?
2. Can translation make human-written text look AI-generated?

For both, we measure how the answer depends on the language and on the translator.
The detector is Pangram 4.1. Translators are Google Translate and nine LLMs. Human texts were
written before LLMs existed.

## Main results

| | |
|---|---|
| AI text stays caught after translation | 78/78 intact Google round trips, 79/79 Claude Haiku round trips; 179/179 abstracts from 9 models |
| Human text gets flagged after translation | News: 0% → 38% after three Google hops. Native-language abstracts: 0/900 flagged untranslated, 11% after Google, 30% after GPT-6.1 Terra, 4% after Claude Haiku 5.5 |
| The translator matters most | OpenAI models: 33 flags in 180 translations, vs 1 in 300 for other LLMs |
| The language matters | One Google round trip: Korean 66%, Chinese 42%, Japanese 16%, Spanish 0%; 36 of 40 screened languages caused no flags |
| Flags follow wording, not meaning | Round-trip TF-IDF similarity vs flag rate: Spearman ρ = −0.97; meaning (embedding similarity) is the same for flagged and unflagged translations |
| Pangram is not counting words | One hop removes about half of the Higher Criticism word signal, and AI text is still caught |

"Flagged" means Pangram labelled the text Mixed or AI.

## Experiments

| Experiment | Run | Analyse | Results |
|---|---|---|---|
| 1. Round trip through Yoruba / Spanish, human and AI abstracts | `run_experiment.py` | `notebooks/pilot.ipynb` | `data/results/pilot40.csv`, `demo.md` |
| 2. Yoruba → Arabic → Russian chain | `run_chain.py` | `analyze_hops.py` | `data/results/chain.csv`, `data/results/analysis/` |
| 3. Three-language chains on human text (6 languages) | `run_combos.py` | `analyze_combos.py` | `data/results/combos.csv`, `data/results/analysis_combos/` |
| 4. Two-stage screen of 40 languages | `run_screen.py`, `language_features.py` | (in `run_screen.py`) | `data/results/screen_stage*.csv`, `data/language_features.csv` |
| 5. Nine translators on one chain | `run_models.py` | (in script) | `data/results/models.csv` |
| 6. Nine models writing abstracts | `run_generators.py` | (in script) | `data/results/generators.csv` |
| 7. Native-language abstracts translated once | `run_direct_translation.py`, `translate_direct.py`, `run_direct_llm.py` | `direct_*.py`, `plot_direct.py`, `combine_direct_flag_figures.py` | `data/results/direct_translation/` |

All scripts are in `scripts/` and run with `uv run python scripts/<name>.py`. The analysis scripts
read only committed results and caches, so they cost nothing. The run scripts call paid APIs,
and each has a spending cap.

## Statistical methods

- **Higher Criticism:** HC thresholding of per-word tests to find the AI-vs-human word fingerprint,
  a cross-fitted HC classifier score, and hypergeometric tests for whether translation adds AI words
  (`src/multilangeval/hc.py`, `scoring.py`).
- **Paired designs:** within-document randomization tests, sign tests and McNemar tests compare
  versions of the same document.
- **Multiple testing:** Benjamini–Hochberg across languages.
- **The winner's curse:** a two-stage screen re-tests the leading languages on fresh texts.
- **Uncertainty:** bootstrap and Clopper–Pearson intervals.
- **Text similarity:** TF-IDF cosine similarity measures how much wording survives translation, and
  multilingual embeddings measure how much meaning survives.

## Data

| Corpus | File | n |
|---|---|---|
| MADStat statistics abstracts, 2000–2015 | `data/corpus/human_en.jsonl` | 100 |
| GPT-5 mini abstracts from the same titles | `data/corpus/ai.jsonl` | 40 |
| CNN/DailyMail news, 2007–2015 | `data/corpus/news.jsonl`, `news_excerpts.jsonl` | 100 + 300 |
| Statistics abstracts written in French, Italian, Spanish, German, Russian, Arabic, Chinese, Japanese, Korean | `data/corpus/human_{fr,it,es,de,ru,ar,ch,ja,ko}.jsonl` | 900 |

Sources, licences and cleaning steps are in [`data/README.md`](data/README.md).
Every translation and every Pangram response is cached in `data/translated/` and `data/detections/`.
So every result can be recomputed without paying for API calls again.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/arambagdasarian/MultiLangEval.git
cd MultiLangEval
uv sync
uv run pytest                              # offline tests
uv run python scripts/analyze_combos.py    # any analysis script: reads the caches, no keys needed
```

New API calls need keys in `.env` (copy `.env.example`): `PANGRAM_API_KEY`,
`GOOGLE_TRANSLATE_API_KEY` (Google Cloud Translation) and `OPENROUTER_API_KEY` (LLM translation).

## Layout

```
README.md, FINDINGS.md     overview; full record of every experiment
configs/experiment.yaml    corpus size, languages and methods for the first experiments
src/multilangeval/         detection, translation, corpora, Higher Criticism, scoring (cached API clients)
scripts/                   run_* call APIs; analyze_*, direct_* and plot_* only read results
data/corpus/               the human and AI texts
data/translated/           translation cache
data/detections/           Pangram cache
data/results/              per-experiment results and analysis tables
notebooks/pilot.ipynb      first pilot
report/                    report source, figures and PDF
webpage/                   project website (published copy: arambagdasarian/lost-in-translation)
tests/                     offline unit tests
```
