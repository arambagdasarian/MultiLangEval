# Findings so far

One place for every experiment the team has run: who ran it, where the files are, and the main numbers. Check that your work is listed and correct. Each section names the branch and files, so numbers in the report can be traced back.

Last updated: 2026-12-05. Pangram version for every result: **4.1** (the API default; Pangram 4 was released July 29, 2026, and 4.1 has no public model card yet).

"Flagged" means Pangram did not label the text "Human" (it said "Mixed" or "AI"). "Mixed" can come from an AI-written share or an AI-assisted share; where it matters, the section says which.

## Where things are

| Branch | Last pushed by | What is on it |
|---|---|---|
| `main` | Aram, Nov 14 | Project scaffold only. No results. |
| `human-corpus` | Leo, Dec 5 | MADStat corpus, pilot (10+10 and 40+40), Yoruba-Arabic-Russian chain, `demo.md`, Leo's French/Chinese/Russian corpora |
| `hop-experiments` | Aram, Dec 5 | News corpus, Higher Criticism analysis, language combinations, 40-language screen |
| `direct-translation` | Leo and Zhijin, Dec 5 | Leo's corpora translated into English (Google, GPT-6.1 Terra, Claude Haiku), 9-translator comparison, generator check, this file |

The branches have not been merged. Known clashes when merging:
- Leo renamed `data/corpus/human.jsonl` to `human_en.jsonl`. Aram's scripts on `hop-experiments` still read `human.jsonl`.
- The three cache files (`pangram_cache.jsonl`, `translation_cache.jsonl`, `generation_cache.jsonl`) were appended to on every branch. They only ever add lines, so a merge should keep all lines from both sides.

## Data

| Corpus | File | Count | Notes | Added by |
|---|---|---|---|---|
| MADStat statistics abstracts, English, 2000–2015 | `data/corpus/human_en.jsonl` | 100 | 150–320 words, formulas removed | Zhijin |
| AI twins of the first 40 MADStat titles (GPT-5 mini) | `data/corpus/ai.jsonl` | 40 | length matched to the human twin | Zhijin |
| CNN/DailyMail news, 2007–2015 | `data/corpus/news.jsonl` (`hop-experiments`) | 100 | median 416 words | Aram |
| News excerpts for the language screen | `data/corpus/news_excerpts.jsonl` (`hop-experiments`) | 300 | | Aram |
| French statistics abstracts (*J. Soc. Française de Statistique*), 2000–2018 | `data/corpus/human_fr.jsonl` | 100 | median 150 words | Leo |
| Chinese statistics abstracts (*统计学与应用*), 2014–2018 | `data/corpus/human_ch.jsonl` | 100 | median 119 word segments | Leo |
| Russian statistics abstracts (*Статистика и Экономика*), 2013–2018 | `data/corpus/human_ru.jsonl` | 100 | median 68 words; short for Pangram | Leo |

Coming: Japanese and Korean abstracts (Leo).

## 1. Pilot: one round trip, human and AI abstracts (Zhijin)

- **Setup:** 39 human + 40 AI MADStat abstracts; English → Yoruba or Spanish → English; Google and Claude Haiku 5.5. One human abstract dropped (content filter).
- **Files:** `data/results/pilot40.csv`, `demo.md` (`human-corpus`).
- **Results:**
  - AI abstracts still caught after the round trip: 38/38 (Google, Yoruba), 39/39 (Haiku, Yoruba), 40/40 through Spanish. The only misses were broken translations (cut to 12–35 words, or looping "láá").
  - Human abstracts flagged: 0 in every condition.
  - Pangram can't read Yoruba: it labelled 40/40 of Google's Yoruba versions of AI abstracts as human. Spanish versions were caught 40/40.

## 2. Yoruba → Arabic → Russian chain, human and AI (Zhijin; re-analysed by Aram)

- **Setup:** same 79 abstracts; English back-translation scored after 1, 2 and 3 hops; Google and Haiku.
- **Files:** `data/results/chain.csv` (`human-corpus`); Aram's analysis in `data/results/analysis/` and `report/figures/hops.png` (`hop-experiments`).
- **Results:**
  - AI abstracts stay caught: Haiku 39/39 at every hop; Google 38, 38, 35 of 38 (3 drop to "Mixed" at hop 3).
  - Human abstracts with a higher AI score than the original: Google 0, 3, 6 of 39 at hops 1–3; Haiku 1, 0, 0. After correcting for multiple tests, Google's rise is not significant (adjusted p = 0.38).
  - Higher Criticism (Aram): one hop removes about 60% of the AI word fingerprint ("framework", "robust", "practitioners", "tailored", "interpretable"), yet Pangram still catches 88–98% of AI abstracts. Pangram is not relying on word-frequency signals.
  - What translation adds is translationese ("we", "this", "these", "using", "was"), not AI words: no more overlap with the AI word list than chance.

## 3. Language combinations, human text, Google (Aram)

- **Setup:** 100 MADStat + 100 news; 600 Google chains of 3 hops from French, Korean, Russian, Arabic, Yoruba, Armenian.
- **Files:** `data/results/combos.csv`, `data/results/analysis_combos/`, `report/figures/combos.png` (`hop-experiments`).
- **Results:**
  - Flagged after 0/1/2/3 hops: abstracts 0%, 5%, 7%, 10%; news 0%, 16%, 28%, 38%.
  - The rise is not only Korean: news chains that never touch Korean go from 6% to 18%.
  - Last language before English: Korean 48% flagged (vs 11% for other chains); Arabic 22% (vs 17%, barely significant); Yoruba 5% and Armenian 2% (lower than the rest).

## 4. 40-language screen, news excerpts, Google (Aram)

- **Setup:** stage 1: one round trip through each of 40 languages on 50 news excerpts. Stage 2: chosen languages re-tested on 50 fresh excerpts, to avoid picking winners by chance.
- **Files:** `data/results/screen_stage1*.csv`, `screen_stage2*.csv` (`hop-experiments`).
- **Results:**
  - Stage 1: Korean 64%, French 16%, Turkish 4%, Latin 2%; the other 36 languages 0%.
  - Stage 2 (fresh excerpts): Korean 66%, Chinese 42%, Japanese 16%, French 12%, German 8%, Italian 8%, Portuguese 2%, Armenian 2%, Spanish 0%, Polish 0%.
  - Korean and Chinese stand out; Japanese much less, so it is not simply "East Asian languages".

## 5. Nine translators on the same chain, human abstracts (Zhijin)

- **Setup:** 20 MADStat abstracts; English → Korean → Arabic → Russian → English, scored after each hop; Google plus 8 LLMs.
- **Files:** `data/results/models.csv`, `scripts/run_models.py` (`direct-translation`).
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
- **Files:** `data/results/generators.csv`, `scripts/run_generators.py` (`direct-translation`).
- **Result:** Pangram caught all 179 (AI score 1.00 each): GPT-5 mini, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna, Claude Haiku 5.5, Gemini 4 Hydrogen, Grok 4.7, Qwen 4 Max, DeepSeek V4 Pro (19/19; one generation ran out of length). So the OpenAI effect in section 5 comes from how GPT models translate, not from Pangram being better at OpenAI text.

## 7. Non-English human abstracts translated into English (Leo: Google; Zhijin: GPT and Claude)

- **Setup:** Leo's 300 French, Chinese and Russian abstracts, translated straight into English once. Translations under 50 words not scored.
- **Files:** `data/results/direct_translation/google_translate.csv` (`direct-translation`); `gpt-6.1-terra_translation.csv`, `claude-haiku-5.5_translation.csv`, `scripts/run_direct_llm.py` (all on `direct-translation`).
- **Results:** human abstracts flagged after translation:

  | Original language | Google | GPT-6.1 Terra | Claude Haiku 5.5 |
  |---|---|---|---|
  | French | 0/99 | 4/99 | 0/99 |
  | Russian | 14/97 | 45/97 | 1/99 |
  | Chinese | 18/100 | 70/100 | 14/99 |
  | All | 32/296 (11%) | 119/296 (40%) | 15/297 (5%) |

  - GPT-6.1 Terra flags 4 times as many as Google: per abstract, 96 flagged only by Terra and 9 only by Google (p < 10⁻¹⁸). Against Haiku: 104 Terra-only, 0 Haiku-only.
  - Haiku flags fewer than Google (7 Haiku-only, 24 Google-only, p = 0.003).
  - Order by distance from English holds for every translator: French < Russian < Chinese.
  - Almost all flags are "AI-assisted" (Terra: 117 of 119).
  - One Chinese abstract was blocked by Haiku's content filter 6 times and left out.

## What the results say together

1. **Translation is not a loophole for AI text.** Pangram catches AI abstracts after one round trip, after three hops, and from every model tested, as long as the translation is not broken.
2. **The risk is to human writers.** Translated human text gets flagged, depending on two things:
   - **the translator:** OpenAI models (GPT-6.1 Terra: 40% of non-English abstracts) far more than Google (11%) or Claude Haiku (5%);
   - **the language:** Korean and Chinese far more than French; most of 40 languages not at all.
3. **Pangram is not reading word frequencies.** Translation removes most of the AI word fingerprint, and Pangram still detects AI text.
4. **Pangram does not work in Yoruba**, so scores on text in low-resource languages say nothing about the original.

## Open items

- Japanese and Korean native abstracts (Leo, in progress).
- Direct translation with GPT-6.2 Sol, the strongest OpenAI effect in section 5.
- AI text through Korean and Chinese: only human text has been tested there.
- Russian abstracts are short (median 68 words); check whether short texts drive the Russian rates.
- Merge the branches (see clashes above) and pin `pangram-4.1` in `detect.py`.
