"""Typological features of the screened languages, for the language-feature
analysis. Word order, script and family are hand-coded by us from standard
typological references (word order follows WALS feature 81A, Dryer 2013,
where it lists the language); check before citing. Resource level is
measured: the number of articles in that language's Wikipedia
(Wikimedia siteinfo API), a common proxy for how much text exists in a language.

    uv run python scripts/language_features.py
"""

import time

import pandas as pd
import requests

from multilangeval import DATA, ROOT

# code: (family, script, basic word order)
FEATURES = {
    "ko": ("Koreanic", "Hangul", "SOV"),
    "fr": ("Indo-European", "Latin", "SVO"),
    "hy": ("Indo-European", "Armenian", "SOV"),
    "uk": ("Indo-European", "Cyrillic", "SVO"),
    "lij": ("Indo-European", "Latin", "SVO"),
    "or": ("Indo-European", "Odia", "SOV"),
    "la": ("Indo-European", "Latin", "SOV"),
    "bik": ("Austronesian", "Latin", "VSO"),
    "lo": ("Kra-Dai", "Lao", "SVO"),
    "cy": ("Indo-European", "Latin", "VSO"),
    "sn": ("Niger-Congo", "Latin", "SVO"),
    "ilo": ("Austronesian", "Latin", "VSO"),
    "shn": ("Kra-Dai", "Myanmar", "SVO"),
    "da": ("Indo-European", "Latin", "SVO"),
    "sq": ("Indo-European", "Latin", "SVO"),
    "ha": ("Afro-Asiatic", "Latin", "SVO"),
    "li": ("Indo-European", "Latin", "SVO"),
    "tr": ("Turkic", "Latin", "SOV"),
    "ky": ("Turkic", "Cyrillic", "SOV"),
    "ms": ("Austronesian", "Latin", "SVO"),
    "co": ("Indo-European", "Latin", "SVO"),
    "ff": ("Niger-Congo", "Latin", "SVO"),
    "ti": ("Afro-Asiatic", "Ge'ez", "SOV"),
    "crs": ("Creole", "Latin", "SVO"),
    "pl": ("Indo-European", "Latin", "SVO"),
    "bs": ("Indo-European", "Latin", "SVO"),
    "lus": ("Sino-Tibetan", "Latin", "SOV"),
    "ba": ("Turkic", "Cyrillic", "SOV"),
    "ban": ("Austronesian", "Latin", "SVO"),
    "te": ("Dravidian", "Telugu", "SOV"),
    "ktu": ("Creole", "Latin", "SVO"),
    "yo": ("Niger-Congo", "Latin", "SVO"),
    "fa": ("Indo-European", "Arabic", "SOV"),
    "bm": ("Niger-Congo", "Latin", "SOV"),
    "mi": ("Austronesian", "Latin", "VSO"),
    "hmn": ("Hmong-Mien", "Latin", "SVO"),
    "lmo": ("Indo-European", "Latin", "SVO"),
    "kn": ("Dravidian", "Kannada", "SOV"),
    "ne": ("Indo-European", "Devanagari", "SOV"),
    "gn": ("Tupian", "Latin", "SVO"),
    # languages from the combination experiment
    "ru": ("Indo-European", "Cyrillic", "SVO"),
    "ar": ("Afro-Asiatic", "Arabic", "VSO"),
}
WIKI_CODE = {"bik": "bcl", "hmn": None, "ktu": None, "crs": None, "lus": None}


def wiki_articles(code):
    """Article count, 0 when the language has no Wikipedia, None if it can't be read."""
    wiki = WIKI_CODE.get(code, code)
    if wiki is None:
        return 0
    for attempt in range(6):
        r = requests.get(f"https://{wiki}.wikipedia.org/w/api.php",
                         params={"action": "query", "meta": "siteinfo",
                                 "siprop": "statistics", "format": "json"},
                         headers={"User-Agent": "MultiLangEval-course-project/0.1"}, timeout=30)
        if r.status_code == 200:
            return r.json()["query"]["statistics"]["articles"]
        if r.status_code == 404:
            return 0
        time.sleep(2 ** attempt)
    return None


rows = []
for code, (family, script, order) in FEATURES.items():
    rows.append({"code": code, "family": family, "script": script, "word_order": order,
                 "latin_script": script == "Latin", "wiki_articles": wiki_articles(code)})
    time.sleep(1)
df = pd.DataFrame(rows)
if df["wiki_articles"].isna().any():
    print("could not read:", df.loc[df["wiki_articles"].isna(), "code"].tolist())
out = DATA / "language_features.csv"
df.to_csv(out, index=False)
print(df.sort_values("wiki_articles", ascending=False).to_string(index=False))
print(f"wrote -> {out.relative_to(ROOT)}")
