# Data

| Path | Tracked in git | Contents |
|---|---|---|
| `raw/` | no | Source corpora (human-written and AI-generated English). Record here how each was obtained. |
| `translated/translation_cache.jsonl` | yes | Every translation produced, keyed by (method, source, target, text). |
| `detections/pangram_cache.jsonl` | yes | Every Pangram response, keyed by text hash. |

The two cache files are committed on purpose. Pangram credits and API calls are
paid for once and shared, so pull before running anything and push after.

## Sources

### Human: MADStat abstracts (`corpus/human_en.jsonl`, tracked)

- **Dataset:** MADStaText, the abstracts for the 83,331 papers in MADStat (36 statistics journals, 1975-2015).
- **URL:** Harvard Dataverse, doi:10.7910/DVN/YIXS6B, file `Raw-data-2019-12-version.RData`. The GitHub copy (ZhengTracyKe/MADStat-Text) only has stemmed abstracts with stop words removed, so it can't be used here.
- **License:** CC0. Cite Ji et al. (2021, JBES) and Ke et al. (2023, Annual Review of Statistics).
- **Build:** `uv run python scripts/build_corpus.py` downloads the file to `raw/madstat/` and writes `corpus/human_en.jsonl`.
- **Cleaning** (`src/multilangeval/corpus.py`): collapse line-wrap spaces; remove "Abstract"/"Summary" prefixes, publisher copyright lines, leftover HTML, and TeX escapes; turn curly quotes and Unicode hyphens into ASCII.
- **Filters:** published 2000-2015; 150-600 words; no formulas (no Greek letters or math symbols, at most 2 of `= < > { } $ \`, no "over cap"); no attached French résumé; first word not cut off; no duplicate titles or abstracts. 15,655 abstracts pass.
- **Sampling:** shuffle with seed 236, then take the first `n_docs`. Raising `n_docs` keeps the documents already chosen.

### Original French, Chinese and Russian abstracts

Each UTF-8 JSONL file contains 100 distinct research abstracts published before 2019. The title and complete abstract come from a source in the article's original language. The `human` label records the paper's publication provenance and date.

| File | Source | How the text was obtained |
|---|---|---|
| [human_fr.jsonl](corpus/human_fr.jsonl) | *Journal de la Société française de statistique*, including its 2007–2008 joint-title volumes | 91 French-original Numdam metadata records and nine French HAL deposits checked against the printed abstracts. Inline formulas use the publisher's TeX when present. |
| [human_ch.jsonl](corpus/human_ch.jsonl) | *统计学与应用* | The original Chinese title and abstract are the publisher PDF's Title and Subject fields. Both were checked against the printed article. The journal issue or Crossref record also corroborates the title. |
| [human_ru.jsonl](corpus/human_ru.jsonl) | *Статистика и Экономика* and its earlier title *Экономика, статистика и информатика. Вестник УМО* | 95 archived publisher pages and five publisher OAI records archived by CORE. The publisher marks either the full text or the article language as Russian. The journal adopted its current title with issue 5 of 2016. [Russian State Library catalogue](https://search.rsl.ru/ru/record/07000359557) |

These corpora share the English corpus’s nine fields in the same order. For the new papers, `paper_id` and `doc_id` are local identifiers. The `doi` field is an empty string when the checked sources supplied none. `n_words` counts whitespace-delimited words for French and Russian and ICU word segments for Simplified Chinese (`zh_CN`, excluding spaces and punctuation). The Chinese records were selected with a preference for longer eligible abstracts under 300 words. The French records include four complete abstracts over 300 words. The Russian selection favored complete abstracts under 300 words, with preference for 150–299 words. Its median is 68 words.

[human_sources.csv](corpus/human_sources.csv) links each new `doc_id` to the original article, the source used for its abstract, author credit, and reuse terms. The SHA-256 columns cover the UTF-8 bytes of the decoded title and abstract. JSON escaping, such as an escaped newline between paragraphs, is part of the file format. For the 52 Russian records with an unverified DOI, the corpus field is blank and the manifest records what the publisher listed. When the extraction URL points to an archived WARC file, the byte offset and length identify the compressed record inside it.

### Original Japanese, Korean, Spanish, Arabic, Italian and German abstracts

The six UTF-8 JSONL files use the same nine fields as the English corpus. Each record contains a published native-language title and complete abstract from before 2019. The selection includes statistics and closely related quantitative research. The `journal` field identifies the source for comparisons across disciplines. The local identifiers are unique across languages and do not imply that abstracts in different languages are paired.

| File (100 abstracts each) | Publication years | Sources |
|---|---|---|
| [Japanese](corpus/human_ja.jsonl) | 2000–2018 | 55 from *統計研究彙報* (Statistics Research Bulletin), 42 statistical-methods papers from *自然言語処理*, and three from *経済分析*. |
| [Korean](corpus/human_ko.jsonl) | 2009–2015 | *응용통계연구* (The Korean Journal of Applied Statistics). |
| [Spanish](corpus/human_es.jsonl) | 1981–2012 | *Revista Colombiana de Estadística*. |
| [Arabic](corpus/human_ar.jsonl) | 2006–2018 | Ten from the *Iraqi Journal of Statistical Sciences* and 90 applied statistical or econometric studies from five Algerian journals. |
| [Italian](corpus/human_it.jsonl) | 2002–2018 | 31 from *Statistica*, 23 from *Rivista di statistica ufficiale*, 25 from *La Medicina del Lavoro*, and 21 from *Giornale Italiano della Ricerca Educativa*. |
| [German](corpus/human_de.jsonl) | 2015–2018 | *WISTA – Wirtschaft und Statistik*, published by Germany’s Federal Statistical Office. |

[Source records](corpus/human_sources.csv) give the article and extraction URLs, author credits, reuse terms, and title and abstract hashes for each `doc_id`. An empty `doi` denotes a paper for which a DOI could not be verified. `n_words` counts Japanese words with ICU (`ja_JP`, excluding spaces and punctuation) and uses whitespace-delimited tokens for the other five languages. In Korean this counts space-separated units (어절). Abstracts longer than 300 words are kept in full.

### AI-generated English abstracts

[ai.jsonl](corpus/ai.jsonl) contains 40 English abstracts generated from the titles of papers in the English human corpus. The shared `paper_id` identifies each pair.
