# Findings so far

One place for every experiment the team has run: who ran it, where the files are, and the main numbers. Check that your work is listed and correct. Each section names the branch and files, so numbers in the report can be traced back.

Last updated: 2026-12-06. Pangram version for every result: **4.1** (the API default; Pangram 4 was released July 29, 2026, and 4.1 has no public model card yet).

"Flagged" means Pangram did not label the text "Human" (it said "Mixed" or "AI"). "Mixed" can come from an AI-written share or an AI-assisted share; where it matters, the section says which.

## Where things are

Everything is merged into `main` (Dec 5): the `human-corpus`, `hop-experiments` and `direct-translation` branches, which were pull requests #1, #2 and #3. File paths below are relative to the repo root on `main`.

Merge notes:
- Leo renamed `data/corpus/human.jsonl` to `human_en.jsonl`; Aram's scripts (`run_combos.py`, `run_hops.py`, `scoring.py`) now read `human_en.jsonl`. The content is identical, so cached results still match.
- The cache files (`pangram_cache.jsonl`, `translation_cache.jsonl`, `generation_cache.jsonl`) keep every line from every branch. Six texts were translated by Google on two branches with slightly different output; the cache uses the later one, and every results file keeps its own copy of the text it scored.

## Data

| Corpus | File | Count | Notes | Added by |
|---|---|---|---|---|
| MADStat statistics abstracts, English, 2000–2015 | `data/corpus/human_en.jsonl` | 100 | 150–320 words, formulas removed | Zhijin |
| AI twins of the first 40 MADStat titles (GPT-5 mini) | `data/corpus/ai.jsonl` | 40 | length matched to the human twin | Zhijin |
| CNN/DailyMail news, 2007–2015 | `data/corpus/news.jsonl` | 100 | median 416 words | Aram |
| News excerpts for the language screen | `data/corpus/news_excerpts.jsonl` | 300 | | Aram |
| French statistics abstracts (*J. Soc. Française de Statistique*), 2000–2018 | `data/corpus/human_fr.jsonl` | 100 | median 150 words | Leo |
| Chinese statistics abstracts (*统计学与应用*), 2014–2018 | `data/corpus/human_ch.jsonl` | 100 | median 119 word segments | Leo |
| Russian statistics abstracts (*Статистика и Экономика*), 2013–2018 | `data/corpus/human_ru.jsonl` | 100 | median 68 words; short for Pangram | Leo |

Coming: Japanese and Korean abstracts (Leo).

## 1. Pilot: one round trip, human and AI abstracts (Zhijin)

- **Setup:** 39 human + 40 AI MADStat abstracts; English → Yoruba or Spanish → English; Google and Claude Haiku 5.5. One human abstract dropped (content filter).
- **Files:** `data/results/pilot40.csv`, `demo.md`.
- **Results:**
  - AI abstracts still caught after the round trip: 38/38 (Google, Yoruba), 39/39 (Haiku, Yoruba), 40/40 through Spanish. The only misses were broken translations (cut to 12–35 words, or looping "láá").
  - Human abstracts flagged: 0 in every condition.
  - Pangram can't read Yoruba: it labelled 40/40 of Google's Yoruba versions of AI abstracts as human. Spanish versions were caught 40/40.

## 2. Yoruba → Arabic → Russian chain, human and AI (Zhijin; re-analysed by Aram)

- **Setup:** same 79 abstracts; English back-translation scored after 1, 2 and 3 hops; Google and Haiku.
- **Files:** `data/results/chain.csv`; Aram's analysis in `data/results/analysis/` and `report/figures/hops.png`.
- **Results:**
  - AI abstracts stay caught: Haiku 39/39 at every hop; Google 38, 38, 35 of 38 (3 drop to "Mixed" at hop 3).
  - Human abstracts with a higher AI score than the original: Google 0, 3, 6 of 39 at hops 1–3; Haiku 1, 0, 0. After correcting for multiple tests, Google's rise is not significant (adjusted p = 0.38).
  - Higher Criticism (Aram): one hop removes about half of the AI word fingerprint (55% for Google, 48% for Haiku) ("framework", "robust", "practitioners", "tailored", "interpretable"), yet Pangram still catches 88–98% of AI abstracts. Pangram is not relying on word-frequency signals.
  - What translation adds is translationese ("we", "this", "these", "using", "was"), not AI words: no more overlap with the AI word list than chance.

## 3. Language combinations, human text, Google (Aram)

- **Setup:** 100 MADStat + 100 news; 600 Google chains of 3 hops from French, Korean, Russian, Arabic, Yoruba, Armenian.
- **Files:** `data/results/combos.csv`, `data/results/analysis_combos/`, `report/figures/combos.png`.
- **Results:**
  - Flagged after 0/1/2/3 hops: abstracts 0%, 5%, 7%, 10%; news 0%, 16%, 28%, 38%.
  - The rise is not only Korean: news chains that never touch Korean go from 6% to 18%.
  - Last language before English: Korean 48% flagged (vs 11% for other chains); Arabic 22% (vs 17%, barely significant); Yoruba 5% and Armenian 2% (lower than the rest).

## 4. 40-language screen, news excerpts, Google (Aram)

- **Setup:** stage 1: one round trip through each of 40 languages on 50 news excerpts. Stage 2: chosen languages re-tested on 50 fresh excerpts, to avoid picking winners by chance.
- **Files:** `data/results/screen_stage1*.csv`, `screen_stage2*.csv`.
- **Results:**
  - Stage 1: Korean 64%, French 16%, Turkish 4%, Latin 2%; the other 36 languages 0%.
  - Stage 2 (fresh excerpts): Korean 66%, Chinese 42%, Japanese 16%, French 12%, German 8%, Italian 8%, Portuguese 2%, Armenian 2%, Spanish 0%, Polish 0%.
  - Korean and Chinese stand out; Japanese much less, so it is not simply "East Asian languages".

## 5. Nine translators on the same chain, human abstracts (Zhijin)

- **Setup:** 20 MADStat abstracts; English → Korean → Arabic → Russian → English, scored after each hop; Google plus 8 LLMs.
- **Files:** `data/results/models.csv`, `scripts/run_models.py`.
- **Results:** abstracts flagged at least once (of 20):

  | Translator | Flagged | | Translator | Flagged |
  |---|---|---|---|---|
  | GPT-6.2 Sol | 10 | | Qwen 4 Max | 1 |
  | GPT-6 Luna | 6 | | Claude Haiku 5.5 | 0 |
  | Google Translate | 6 | | Gemini 4 Hydrogen | 0 |
  | GPT-6.1 Terra | 4 | | Grok 4.7 | 0 |
  | | | | DeepSeek V4 Pro | 0 |

  - Only OpenAI models push human text toward AI: 33 flags in 180 OpenAI translations against 1 in 300 from the other LLMs. Per abstract, 12 were flagged more under OpenAI and none the other way (sign test p = 0.0005).
  - All OpenAI flags are "AI-assisted" (Mixed), none "AI-written".
  - No steady rise with hops (Sol 6, 4, 6; Terra 3, 3, 3).

## 6. Does Pangram catch every company's writing? (Zhijin)

- **Setup:** 9 models each write abstracts for the same 20 MADStat titles, same prompt as the AI corpus. No translation.
- **Files:** `data/results/generators.csv`, `scripts/run_generators.py`.
- **Result:** Pangram caught all 179 (AI score 1.00 each): GPT-5 mini, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna, Claude Haiku 5.5, Gemini 4 Hydrogen, Grok 4.7, Qwen 4 Max, DeepSeek V4 Pro (19/19; one generation ran out of length). So the OpenAI effect in section 5 comes from how GPT models translate, not from Pangram being better at OpenAI text.

## 7. Non-English human abstracts translated into English (Leo: corpora, native baseline, Google; Zhijin: GPT and Claude)

- **Setup:** Leo's 900 statistics abstracts in 9 languages (100 each), translated straight into English once. Translations under 50 words not scored. Leo also scored every abstract in its original language.
- **Files:** `data/corpus/human_{fr,ch,ru,ja,ko,ar,es,it,de}.jsonl`; `data/results/direct_translation/native_baseline.csv`, `google_translate.csv`, `gpt-6.1-terra_translation.csv`, `claude-haiku-5.5_translation.csv`; `scripts/run_direct_llm.py`.
- **Results:** human abstracts flagged:

  | Original language | Native (no translation) | Google | GPT-6.1 Terra | Claude Haiku 5.5 |
  |---|---|---|---|---|
  | Chinese | 0/100 | 18/100 | 70/100 | 14/99 |
  | Japanese | 0/100 | 21/100 | 58/100 | 11/100 |
  | Korean | 0/100 | 15/100 | 47/100 | 3/100 |
  | Russian | 0/100 | 14/97 | 45/97 | 1/99 |
  | Arabic | 0/100 | 17/99 | 27/99 | 2/99 |
  | German | 0/100 | 11/100 | 9/100 | 1/100 |
  | Italian | 0/100 | 2/100 | 5/100 | 0/100 |
  | French | 0/100 | 0/99 | 4/99 | 0/99 |
  | Spanish | 0/100 | 2/87 | 2/86 | 0/89 |
  | All | 0/900 | 100/882 (11%) | 267/881 (30%) | 32/885 (4%) |

  - Pangram flagged none of the 900 abstracts in their original language, so every flag comes from the translation.
  - GPT-6.1 Terra flags far more than Google: per abstract, 201 flagged only after Terra and 34 only after Google (p = 5e-30). Against Haiku: 239 Terra-only, 4 Haiku-only.
  - Haiku flags fewer than Google (17 Haiku-only, 85 Google-only, p = 5e-12).
  - East Asian languages and Russian are hit hardest; Romance languages barely. German is the one language where Terra is not above Google.
  - Terra's flags are almost all "AI-assisted" (1 "AI-written" of 267). Google has more "AI-written" labels (17 of 100).
  - Spanish has many short translations left out (13 of 100 under 50 words with Google). One Chinese abstract was blocked by Haiku's content filter 6 times and left out.

## What the results say together

1. **Translation is not a loophole for AI text.** Pangram catches AI abstracts after one round trip, after three hops, and from every model tested, as long as the translation is not broken.
2. **The risk is to human writers.** Translated human text gets flagged, depending on two things:
   - **the translator:** OpenAI models (GPT-6.1 Terra: 30% of non-English abstracts in 9 languages) far more than Google (11%) or Claude Haiku (4%); none are flagged in their original language;
   - **the language:** Korean and Chinese far more than French; most of 40 languages not at all.
3. **Pangram is not reading word frequencies.** Translation removes most of the AI word fingerprint, and Pangram still detects AI text.
4. **Pangram does not work in Yoruba**, so scores on text in low-resource languages say nothing about the original.

## Open items

- Direct translation with GPT-6.2 Sol, the strongest OpenAI effect in section 5.
- AI text through Korean and Chinese: only human text has been tested there.
- Russian abstracts are short (median 68 words); check whether short texts drive the Russian rates.
- Pin `pangram-4.1` in `detect.py`, so a change of Pangram's default can't mix versions.
- ~~`data/results/hops.csv` missing~~ Resolved Dec 6: that file was a small test run that no longer exists. The HC outputs in `data/results/analysis/` and `report/figures/hops.png` are now regenerated from `chain.csv` alone, so they reproduce from the repo ("about half" instead of "about 60%").
