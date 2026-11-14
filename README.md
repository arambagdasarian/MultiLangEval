# MultiLangEval

**Does round-trip translation defeat AI-text detectors, and does the kind of translation matter?**

STAT 236 (Sparse Inference, Network and Text Analysis), Fall 2026 course project.
Team: Aram Bagdasarian, Daniel Fang. Timeline 2: report and webpage due **Sunday, Dec 6, 2026**.

## The question

Commercial detectors such as Pangram are trained mostly on English and other
high-resource languages. We take English text, translate it into a low-resource
language and back, and measure what happens to detection. We compare two
translation methods that could plausibly have opposite effects:

- **Standard machine translation** (Google Translate) may wash out the stylistic fingerprint of the generating model.
- **LLM translation** (Claude prompted to translate) may remove the original fingerprint and add one of its own.

Human-written text goes through the same steps as a control. For LLM
translation the control matters most: it tells us whether translating a human's
writing with an LLM gets it flagged as AI.

## Design

Each document is scored by Pangram at three stages, for every method and pivot language:

```
original (EN) ──► forward (pivot language) ──► roundtrip (EN)
```

| Factor | Levels |
|---|---|
| Source | human-written, AI-generated |
| Method | Google Translate, LLM translation |
| Pivot language | low-resource (Yoruba, Swahili, Amharic to start) plus one high-resource control (Spanish) |
| Stage | original, forward, roundtrip |

In the notation of Lecture 5, LLM round-tripping a human text produces a kind of
H → AI document, and round-tripping an AI text is an AI → AI edit. The design is
paired: every condition is the same document transformed, so comparisons are
within-document.

**Outcomes from the detector:** `fraction_ai`, `fraction_ai_assisted`,
`fraction_human`, the label, and per-window confidence. From these: the miss rate
on AI text and the false-positive rate on human text, per condition.

**Credit budget.** Pangram bills one credit per started 1,000-word block. Each
document needs 1 + (methods × languages × 2) detections, so the default config
(100 documents per source, 2 methods, 4 languages) costs 200 × 17 = 3,400
credits if every text stays under 1,000 words. All responses are cached in
`data/detections/` and committed, so nothing is paid for twice.

## How the course methods come in

| Course topic | Where | Use in this project |
|---|---|---|
| Higher Criticism, rare/weak signals | Ch. 2.1, Lec 2 to 5 | Per-word two-sample tests between human and AI text give thousands of p-values. The HC statistic measures how much sparse word-level signal separates the two. We track it across stages: does translation shrink it, and does LLM translation create a new one between human originals and their round-trips? |
| HC feature selection, HC classifier | Lec 5 | HC thresholding picks the discriminating word list at each stage. Comparing the lists shows which words carry the fingerprint, which survive translation, and which are introduced by the translator. The HC classifier is a transparent baseline to put beside Pangram. |
| Multiple testing | Ch. 2.1 | Many (method × language) comparisons of detection rates, so error rates need controlling. |
| TF-IDF, cosine similarity, LSA | Ch. 4, Lec 12 | Drift of each version from its original, and distance between the two methods' outputs for the same document. |
| Topic modeling (Topic-SCORE, NMF) | Ch. 4, Lec 13 | Check that topic weights are preserved by the round-trip, so that meaning survives while style changes. |

Lecture 5's cautions shape the data plan: human text should come from before the
LLM era, AI text should be generated from the same titles or prompts so topics
match, and length and formatting differences must not become shortcut signals.

## Open questions for the meeting with the professor

1. **Scope.** Is detector robustness under translation an acceptable "new application of existing methods," with HC and text analysis as the statistical core?
2. **Corpus.** Which human corpus (MADStat abstracts as in the lecture, news, essays), and how many documents are enough?
3. **The forward stage.** Scoring Yoruba or Amharic text mixes two things: the translation and the detector's own weakness in that language. Should the forward stage be a main result or a side analysis?
4. **Which HC comparison is the headline.** Human vs. AI at each stage, or original vs. round-trip within a source?
5. **Translator identity.** If the same LLM family generates and translates the text, a detector cannot tell "old fingerprint kept" from "new fingerprint added." Do we need a generator and a translator from different families?
6. **Meaning preservation.** Is topic-weight stability a convincing check, or should we add an embedding-based similarity?

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/arambagdasarian/MultiLangEval.git
cd MultiLangEval
uv sync
cp .env.example .env      # then add API keys
uv run pytest             # offline tests, no credits spent
uv run python scripts/smoke_test.py   # one text end to end, about 5 credits
```

Keys go in `.env`, which is gitignored: `PANGRAM_API_KEY`, `ANTHROPIC_API_KEY`,
and `GOOGLE_TRANSLATE_API_KEY` (Google Cloud Translation). Without the Google
key the code falls back to the unofficial web endpoint, which is unversioned and
frequently rate limited, so the Cloud key is the one to use for real runs.

## Layout

```
configs/experiment.yaml     languages, methods, corpus size
src/multilangeval/
  detect.py                 Pangram client with cache and credit estimate
  translate.py              Google and Claude round-trip translation, cached
  hc.py                     HC statistic, HC thresholding, per-word tests
  features.py               TF-IDF drift, shared-vocabulary count matrices
  cache.py                  JSONL cache shared through git
scripts/smoke_test.py       end-to-end check on one text
data/                       caches (tracked) and raw corpora (not tracked)
notebooks/                  analysis
report/                     written report (90% of grade)
webpage/                    demonstration page (10% of grade)
tests/
```

Course slides and the project instructions live in `course_materials/`, which is
gitignored and must stay out of the repository.

## Working together

- Pull before running anything that calls an API and push the cache files afterwards, so credits are shared.
- Check cost first: `Detector().cost(texts)` returns the credits a batch would spend after the cache.
