"""Human-written corpus: statistics paper abstracts from MADStat (1975-2015).

Source: MADStaText on Harvard Dataverse, doi:10.7910/DVN/YIXS6B, CC0 license.
We use the raw file because the GitHub copy only has stemmed abstracts.

Each kept abstract is a candidate "human" document. Its title is what the AI
twin will later be generated from, so both sides share a topic.
"""

import re
import unicodedata
import urllib.request

import pandas as pd

from multilangeval import DATA

_ORIGINAL_DIRECT_SOURCES = {
    "fr": "human_fr.jsonl",
    "zh-CN": "human_ch.jsonl",
    "ru": "human_ru.jsonl",
}
DIRECT_SOURCES = {
    "google": {
        **_ORIGINAL_DIRECT_SOURCES,
        **{lang: f"human_{lang}.jsonl" for lang in ("ja", "ko", "es", "ar", "it", "de")},
    },
    "llm": _ORIGINAL_DIRECT_SOURCES,
}

RAW_URL = "https://dataverse.harvard.edu/api/access/datafile/8077791"
RAW_DIR = DATA / "raw" / "madstat"
RAW_FILE = RAW_DIR / "Raw-data-2019-12-version.RData"
PARSED_FILE = RAW_DIR / "papers.pkl"  # parsing the RData takes about a minute

# "Abstract The log likelihood..." / "SUMMARY. In this paper..."
_PREFIX = re.compile(r"^(abstract|summary)\b[\s.:]*", re.IGNORECASE)
# Publisher lines at the end, e.g. "(C) 2011 Elsevier B.V. All rights reserved."
# or "Copyright (c) 2012 John Wiley & Sons, Ltd."
_COPYRIGHT = re.compile(
    r"\s*(copyright\s*)?((\(c\)|©)\s*(\d{4}|the author)|copyright\s+\d{4}|"
    r"(\(c\)|©).{0,12}(elsevier|wiley|statistical society)|"
    r"published (in \d{4} )?by (elsevier|john wiley|wiley)).*$",
    re.IGNORECASE,
)
_TAG = re.compile(r"<[^>]+>|\bP>")  # "<P>" sometimes survives as a bare "P>"
_TEX_ESCAPE = re.compile(r"\\([&%#_$])")

# Publisher encodings, not author choices: map to plain ASCII.
_CHAR_MAP = str.maketrans(
    {"‐": "-", "‑": "-", "‘": "'", "’": "'", "“": '"', "”": '"'}
)
# Characters that signal a formula: "y(t) + αy(t − 1)", "P=Pr{Y<X}", "\beta(t)".
_MATH_ASCII = set("\\{}$^_|=<>")
# Web of Science writes accents in words: "(N) over cap" is N-hat.
_MATH_WORDS = re.compile(r"\bover (cap|bar|tilde|dot|hat)\b")
# A French resume appended to the English abstract.
_FRENCH = re.compile(r"\b(les|des|est|une|dans|pour|sont)\b")


def clean_abstract(text: str) -> str:
    """Undo formatting left by the scrape. Keeps the author's words untouched."""
    text = _TAG.sub(" ", text)
    text = text.replace("``", '"').replace("''", '"')
    text = _TEX_ESCAPE.sub(r"\1", text)
    text = text.translate(_CHAR_MAP)
    text = re.sub(r"\s+", " ", text).strip()
    text = _PREFIX.sub("", text)
    text = text.lstrip(".,;: ")
    text = _COPYRIGHT.sub("", text).strip()
    return text


def is_prose(text: str, max_math: int = 2) -> bool:
    """True if the abstract is plain English prose that a translator can handle.

    Rejects:
    - a first word cut off by the scrape ("this article, we propose ...")
    - any character outside ASCII, accented Latin letters, and en/em dashes
      (Greek letters, math operators)
    - more than `max_math` formula characters such as = < > { } $ \\
    - math written as words ("over cap") and attached French resumes
    """
    if not text[:1].isupper() and not text[:1].isdigit():
        return False
    if _MATH_WORDS.search(text) or len(_FRENCH.findall(text)) >= 3:
        return False
    for ch in text:
        if ord(ch) < 128 or ch in "–—":
            continue
        if unicodedata.category(ch).startswith("L") and "LATIN" in unicodedata.name(ch, ""):
            continue
        return False
    return sum(ch in _MATH_ASCII for ch in text) <= max_math


def download_raw() -> None:
    if RAW_FILE.exists():
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {RAW_URL} (35 MB)")
    urllib.request.urlretrieve(RAW_URL, RAW_FILE)


def load_papers() -> pd.DataFrame:
    """All 83,331 MADStat papers with title, year, journal, and raw abstract."""
    if PARSED_FILE.exists():
        return pd.read_pickle(PARSED_FILE)
    import rdata

    download_raw()
    raw = rdata.read_rda(RAW_FILE)
    papers = raw["paper"][["doi", "title", "year", "issn", "abstract"]].copy()
    journals = raw["journal"].drop_duplicates("issn").set_index("issn")["shortName"]
    papers["journal"] = papers["issn"].map(journals)
    papers["paper_id"] = raw["paper_id"].astype(int)
    papers = papers.drop(columns="issn").reset_index(drop=True)
    papers.to_pickle(PARSED_FILE)
    return papers


def eligible_abstracts(
    papers: pd.DataFrame,
    min_words: int,
    max_words: int,
    min_year: int,
    max_year: int,
) -> pd.DataFrame:
    """Clean every abstract and keep the ones usable as human documents."""
    df = papers[papers["abstract"].notna() & papers["title"].notna()].copy()
    df["text"] = df["abstract"].map(clean_abstract)
    df["n_words"] = df["text"].str.split().str.len()
    df["year"] = df["year"].astype(int)
    keep = (
        df["year"].between(min_year, max_year)
        & df["n_words"].between(min_words, max_words)
        & df["text"].map(is_prose)
    )
    df = df[keep]
    # Reprints and errata share a title or abstract with another entry.
    df = df.drop_duplicates("text").drop_duplicates("title")
    return df.drop(columns="abstract").reset_index(drop=True)


def sample_human(eligible: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Fixed random order, then the first n. Raising n keeps earlier picks."""
    order = eligible.sort_values("paper_id").sample(frac=1, random_state=seed)
    out = order.head(n).reset_index(drop=True)
    out.insert(0, "doc_id", [f"human-{pid:05d}" for pid in out["paper_id"]])
    out.insert(1, "source", "human")
    return out
