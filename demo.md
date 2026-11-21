# Pilot run

## What we tested

- 40 human abstracts from MADStat, and 40 AI abstracts written from the same 40 titles by `openai/gpt-5-mini`, each within 10% of its human twin's length.
- Each abstract went English → pivot language → English, two ways:
  - Google Cloud Translation.
  - An LLM, `anthropic/claude-haiku-5.5`.
- Pivot languages: Yoruba (low-resource) and Spanish (high-resource, as a control).
- A longer chain, English → Yoruba → Arabic → Russian → English, with the English back-translation scored after each hop.
- Pangram scored the original, the text in the pivot language, and every English back-translation. That's 1,027 distinct scored texts.

One human abstract (about calibrating climate models) was dropped from every condition, because the provider's safety filter blocked the LLM translation 6 times in a row. That leaves 39 human abstracts.

"Broken" below means the translation failed: it kept under 60% of the original's length, or its TF-IDF similarity to the original was under 0.3. Broken translations are left out of the counts, so they aren't mistaken for detector misses.

## Results: one round-trip

Labelled AI after the round-trip back to English:

|                 | Original | Google, Yoruba | Google, Spanish | LLM, Yoruba | LLM, Spanish |
| --------------- | -------- | -------------- | --------------- | ----------- | ------------ |
| AI abstracts    | 40/40    | 38/38          | 40/40           | 39/39       | 40/40        |
| Human abstracts | 0/39     | 0/38           | 0/39            | 0/38        | 0/39         |
| Broken (left out) | –      | 2 AI, 1 human  | 0               | 1 AI, 1 human | 0          |

Labelled AI in the pivot language (in brackets: also counting "Mixed"):

|                 | Google, Yoruba | Google, Spanish | LLM, Yoruba | LLM, Spanish |
| --------------- | -------------- | --------------- | ----------- | ------------ |
| AI abstracts    | 0/40           | 40/40           | 3/40 (5/40) | 40/40        |
| Human abstracts | 0/39           | 0/39            | 0/39        | 0/39         |

TF-IDF cosine similarity between each round-trip and its original (1 = same words):

|                 | Google, Yoruba | Google, Spanish | LLM, Yoruba | LLM, Spanish |
| --------------- | -------------- | --------------- | ----------- | ------------ |
| AI abstracts    | 0.51           | 0.83            | 0.68        | 0.87         |
| Human abstracts | 0.61           | 0.82            | 0.77        | 0.86         |

## Results: multi-hop chain

English → Yoruba → Arabic → Russian → English. "1 hop" is the Yoruba round-trip from above. "2 hops" goes through Yoruba and Arabic, and "3 hops" through all three.

AI abstracts:

| Hops | Google: labelled AI | Google: labelled Mixed | LLM: labelled AI | LLM: labelled Mixed |
| ---- | ------------------- | ---------------------- | ---------------- | ------------------- |
| 1    | 38/38               | 0                      | 39/39            | 0                   |
| 2    | 38/38               | 0                      | 39/39            | 0                   |
| 3    | 35/38               | 3                      | 39/39            | 0                   |

Human abstracts:

| Hops | Google: labelled AI | Google: labelled Mixed | LLM: labelled AI | LLM: labelled Mixed |
| ---- | ------------------- | ---------------------- | ---------------- | ------------------- |
| 1    | 0/38                | 0                      | 0/38             | 1                   |
| 2    | 0/38                | 8                      | 0/38             | 0                   |
| 3    | 1/38                | 4                      | 0/38             | 0                   |

TF-IDF similarity to the original (AI / human):

| Hops | Google      | LLM         |
| ---- | ----------- | ----------- |
| 1    | 0.51 / 0.61 | 0.68 / 0.77 |
| 2    | 0.43 / 0.51 | 0.60 / 0.69 |
| 3    | 0.43 / 0.50 | 0.56 / 0.65 |

## Insights

1. One round-trip couldn't hide AI text. Every working translation was still caught. The 3 misses were all broken translations:
   - Google returned 12 words for a 181-word abstract, and 35 words for a 168-word one.
   - The LLM's back-translation ended in the syllable "láá" repeated dozens of times.
2. Pangram labels almost all Yoruba text as human. That includes all 40 of Google's Yoruba translations of AI abstracts. The Spanish translations were still caught 40 out of 40 times. So a score on the Yoruba text measures how weak the detector is in Yoruba, not anything about the original text.
3. More hops wear the AI signal down only a little. After 3 Google hops, 3 AI abstracts moved from "AI" to "Mixed" (AI score 0.6 to 0.8), and none were labelled human. The LLM chain changed nothing.
4. False positives on human text come from Google's chain, not from the LLM. This is the opposite of what the proposal expected. After 2 Google hops, 8 of 38 human abstracts were labelled "Mixed". After 3 hops, 4 were "Mixed" and 1 was "AI" (score 0.88). LLM-translated human text was never labelled AI at any hop.
5. Every hop loses meaning, and Google loses more than the LLM. Through Yoruba, Google keeps about 0.5 similarity and the LLM about 0.7. Spanish keeps about 0.85 with both.

## Problems we hit

- The provider's safety filter blocks some harmless abstracts. One on disease surveillance went through on retry. One on climate models failed 6 times and was dropped from every condition. The code retries on the same model and never switches to a different one.
- Yoruba translations sometimes fail outright, in both the Google and the LLM version: 3 AI and 2 human abstracts across both methods. The broken-translation filter above is needed, or failed translations get counted as detector misses.
- With 38–40 documents per cell, the human false-positive counts (5 to 8 out of 38) are suggestive but small. The full run needs to confirm them.

## Next

- Full run with 100 + 100 documents and 4 languages (Yoruba, Swahili, Amharic, Spanish).
- Look at what Google's chain does to human text that makes Pangram call it "Mixed".
- Other scenarios other than abstract drafting.

Cost of this run: 834 Pangram credits (about $42) and under $1 of OpenRouter calls.

To reproduce (free, results are cached):

```bash
uv run python scripts/generate_ai.py --n 40
uv run python scripts/run_experiment.py --n 40 --langs yo es --max-credits 800 --out pilot40.csv
uv run python scripts/run_chain.py --n 40
```
