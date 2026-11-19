# Little demo run

## What we tested

- 10 human abstracts from MADStat, and 10 AI abstracts written from the same 10 titles by `openai/gpt-5-mini`, each the same length as its human twin (within 2%).
- each abstract went English → pivot language → English, two ways:
  - Google Cloud Translation.
  - An LLM, `anthropic/claude-haiku-5.5`

- Yoruba (low-resource) and Spanish (high-resource, as a control)
- Pangram is used for scoring: the original, the translated text, and the round-trip back to English. That's 180 texts in total.

## Results

Labelled AI after the round-trip back to English:

|                 | Original | Google, Yoruba | Google, Spanish | LLM, Yoruba | LLM, Spanish |
| --------------- | -------- | -------------- | --------------- | ----------- | ------------ |
| AI abstracts    | 10/10    | 9/10           | 10/10           | 9/10        | 10/10        |
| Human abstracts | 0/10     | 0/10           | 0/10            | 0/10        | 0/10         |

Labelled AI in the pivot language:

|                 | Google, Yoruba | Google, Spanish | LLM, Yoruba | LLM, Spanish |
| --------------- | -------------- | --------------- | ----------- | ------------ |
| AI abstracts    | 0/10           | 10/10           | 0/10        | 10/10        |
| Human abstracts | 0/10           | 0/10            | 0/10        | 0/10         |

TF-IDF cosine similarity between each AI abstract's round-trip and its original (1 = same words):

| Google, Yoruba | Google, Spanish | LLM, Yoruba | LLM, Spanish |
| -------------- | --------------- | ----------- | ------------ |
| 0.44           | 0.80            | 0.56        | 0.86         |

Insights:

1. Round-tripping couldn't hide AI text. Both misses turned out to be broken translations.
   - Google returned 35 words for a 168-word abstract.
   - The LLM's back-translation ended in the syllable "láá" repeated 74 times.
2. No human abstract was flagged as AI, even after LLM translation.
3. Pangram labels all Yoruba text as human. This includes the 20 Yoruba translations of AI abstracts. The Spanish translations of AI abstracts were still caught 10 out of 10 times. So a score on the Yoruba text measures how weak the detector is in Yoruba, not anything about the original text.
4. Yoruba changes the wording much more than Spanish (similarity about 0.5 versus 0.8), yet Pangram still catches the result once it's back in English.

## Problems we hit

- The provider's safety filter once blocked a translation of a harmless abstract about disease surveillance. The same request went through on retry. The code now retries up to 3 times on the same model and never switches to a different one.
- Yoruba translations sometimes fail outright, in both the Google and the LLM version. The notebook marks a round-trip as broken when it keeps under 60% of the original length or has TF-IDF similarity under 0.3. The full run needs this filter, or failed translations will be counted as detector misses.

## Next

- Full run with 100 + 100 documents and 4 languages (Yoruba, Swahili, Amharic, Spanish).
- Other scenarios other than abstract drafting.

To reproduce (free, result was cached):

```bash
uv run python scripts/generate_ai.py --n 10
uv run python scripts/run_experiment.py --n 10 --langs yo es --out pilot.csv
```
