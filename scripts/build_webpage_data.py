"""Export the data the webpage shows to webpage/data.js. No credits spent:
everything comes from results files and the Pangram / translation caches.

    uv run python scripts/build_webpage_data.py
"""

import json
import re

import pandas as pd

from multilangeval import DATA, ROOT
from multilangeval.cache import JsonlCache
from multilangeval.detect import Detector
from multilangeval.translate import GoogleTranslator

OUT = ROOT / "webpage" / "data.js"
EXAMPLE_DOC = "newsx-869756cc6075"  # a stage-2 screen excerpt, flagged after Korean and Chinese
RES = DATA / "results"
_FIRST = re.compile(r"^.+?[.!?。։！？](?=\s|$|[^\d])")


def first_sentence(text: str) -> str:
    m = _FIRST.match(text.strip())
    return m.group(0) if m else text[:120]


def windows(detector, text):
    r = detector.cache[JsonlCache.key(text)]
    return {
        "label": r["prediction_short"],
        "fraction_ai": round(float(r["fraction_ai"]) + float(r.get("fraction_ai_assisted") or 0), 3),
        "windows": [{"s": w["start_index"], "e": w["end_index"],
                     "ai": w["label"] != "Human Written",
                     "score": round(float(w["ai_assistance_score"]), 3)} for w in r["windows"]],
    }


def example(detector, google):
    d = pd.read_csv(RES / "screen_stage2.csv").query("doc_id == @EXAMPLE_DOC").set_index("lang")
    en = d.loc["en", "text"]
    out = {"en": {"text": en, **windows(detector, en)}, "langs": []}
    for lang, row in d.drop("en").sort_values("fraction_ai", ascending=False).iterrows():
        forward = google.cache[google.cache_key(en, "en", lang)]["text"]
        out["langs"].append({"code": lang, "name": row["language"].split(" (")[0],
                             "first": first_sentence(forward), "text": row["text"],
                             "sim": round(float(row["tfidf_sim"]), 2), **windows(detector, row["text"])})
    return out


def ai_example():
    """An AI abstract before and after one Google hop through Yoruba (chain.csv)."""
    c = pd.read_csv(RES / "chain.csv")
    words = json.loads((RES / "analysis" / "hc_word_lists.json").read_text())
    ai = c[(c["source"] == "ai")]
    orig = ai[ai["hops"] == 0].set_index("doc_id")
    hop1 = ai[(ai["hops"] == 1) & (ai["method"] == "mt") & (ai["label"] == "AI")
              & (ai["tfidf_sim"] >= 0.3)].set_index("doc_id")
    hop1 = hop1[hop1["n_words"] >= 0.6 * orig.loc[hop1.index, "n_words"]]
    ai_set = set(words["ai_words"]) - {"and", "through", "while", "across", "relative"}

    def count(t):
        return sum(w in ai_set for w in re.findall(r"[a-z]+", t.lower()))

    both = orig.index.intersection(hop1.index)
    best = max(both, key=lambda k: count(orig.loc[k, "text"]) - count(hop1.loc[k, "text"])
               - len(orig.loc[k, "text"]) / 400)
    return {"ai_words": sorted(ai_set), "human_words": words["human_words"],
            "before": {"text": orig.loc[best, "text"], "label": orig.loc[best, "label"]},
            "after": {"text": hop1.loc[best, "text"], "label": hop1.loc[best, "label"]}}


def main():
    data = {"example": example(Detector(), GoogleTranslator()), "aiExample": ai_example()}
    s1 = pd.read_csv(RES / "screen_stage1_summary.csv")
    data["stage1"] = [{"code": r.code, "name": r.language.split(" (")[0], "rate": r.flag_rate}
                      for r in s1.itertuples()]
    fw = pd.read_csv(RES / "analysis_combos" / "fingerprint_words.csv")
    data["fingerprints"] = {lang: g["word"].head(6).tolist() for lang, g in fw.groupby("language")}
    OUT.write_text("window.MLE = " + json.dumps(data, ensure_ascii=False) + ";\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
