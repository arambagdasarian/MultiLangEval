"""Second human corpus: news articles written before LLMs existed.

Source: CNN/DailyMail 3.0.0 (Hermann et al., 2015; See et al., 2017), test split.
Articles were published 2007-2015, so they are human-written. Hugging Face
serves the split as one parquet file; we download it once to data/raw/news/.
"""

import re
import urllib.request

import pandas as pd

from multilangeval import DATA

URL = "https://huggingface.co/api/datasets/abisee/cnn_dailymail/parquet/3.0.0/test/0.parquet"
RAW_FILE = DATA / "raw" / "news" / "cnn_dailymail_test.parquet"
OUT_FILE = DATA / "corpus" / "news.jsonl"

# Header boilerplate: "(CNN) -- ", "LONDON, England (Reuters) -- ",
# "By . Jane Doe . PUBLISHED: . 12:01 EST, 3 May 2013 . | . UPDATED: ... ."
_CNN = re.compile(r"^.{0,80}?\((CNN|Reuters|AP)\)\s*(--)?\s*")
_DM_HEADER = re.compile(
    r"^(By \. .{0,120}? \. )?(PUBLISHED: \. .{0,60}? \. \| \. UPDATED: \. .{0,60}? \. )?"
)
_LAST_UPDATED = re.compile(r"^Last updated at .{0,60}? \. ")


def clean_article(text: str) -> str:
    text = _DM_HEADER.sub("", text)
    text = _LAST_UPDATED.sub("", text)
    text = _CNN.sub("", text)
    text = re.sub(r"\s+\.(\s|$)", ".\\1", text)  # "word ." -> "word."
    return re.sub(r"\s+", " ", text).strip()


def build(n: int, min_words: int, max_words: int, seed: int) -> pd.DataFrame:
    if not RAW_FILE.exists():
        RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, RAW_FILE)
    df = pd.read_parquet(RAW_FILE)
    df["text"] = df["article"].map(clean_article)
    df["n_words"] = df["text"].str.split().str.len()
    df = df[df["n_words"].between(min_words, max_words)]
    df = df[~df["text"].str.contains(r"PUBLISHED:|UPDATED:|By \.", regex=True)]
    df = df.drop_duplicates("text").sample(frac=1, random_state=seed).head(n)
    return pd.DataFrame({
        "doc_id": "news-" + df["id"].str[:12],
        "source": "human",
        "domain": "news",
        "title": df["highlights"].str.split("\n").str[0],
        "text": df["text"],
        "n_words": df["n_words"],
    })


EXCERPT_FILE = DATA / "corpus" / "news_excerpts.jsonl"
_SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?]['\"]))\s+(?=[A-Z'\"])")


def excerpt(text: str, target_words: int = 200) -> str:
    """Opening sentences of an article, stopping at the first sentence end
    at or after target_words words."""
    out, n = [], 0
    for sentence in _SENTENCE_END.split(text):
        out.append(sentence)
        n += len(sentence.split())
        if n >= target_words:
            break
    return " ".join(out)
