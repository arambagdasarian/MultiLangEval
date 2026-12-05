"""Analysis of the language-combination experiment (run_combos.py). No credits spent.

Outcome: a translated human text is "flagged" when Pangram labels it anything
other than Human (Mixed or AI). Fraction_ai is reported alongside.

1. Hop curve. Flag rate after 1, 2 and 3 hops, per corpus, with bootstrap CIs.

2. Language effects. Two views, each a test per language with a
   Benjamini-Hochberg correction across the languages:
   - last language: the language a text was translated back into English from.
     Compares hop-k versions whose last language is L against all others.
   - contains: among 3-hop texts, chains that pass through L vs. chains that
     don't. Chains were assigned at random, so a randomization test that
     reshuffles chain outcomes within each document is exact and keeps every
     document's own baseline.

3. Language fingerprints (HC). For each language L, hop-1 texts (en -> L -> en)
   are compared word by word with their originals: paired per-word tests, HC
   thresholding, and the words L adds are checked against the AI-side word
   list of the HC classifier (hypergeometric enrichment). Also the change in
   the HC AI-likeness score per language.

4. Scatterplot. Each document's AI-likeness before translation (HC score; the
   Pangram score of every original is about 0) against how often its
   translations were flagged, with a Spearman correlation.

    uv run python scripts/analyze_combos.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer

from multilangeval import DATA, ROOT
from multilangeval.features import TOKEN
from multilangeval.hc import hc_select, hc_statistic
from multilangeval.scoring import HCScorer, bh, boot_ci, madstat_pairs
from multilangeval.translate import LANGUAGE_NAMES

OUT = DATA / "results" / "analysis_combos"
FIG = ROOT / "report" / "figures"
BROKEN_LENGTH, BROKEN_SIM = 0.6, 0.3
N_PERM = 5000
rng = np.random.default_rng(236)
LANG = {**LANGUAGE_NAMES, "fr": "French", "ko": "Korean", "hy": "Armenian"}


def load():
    df = pd.read_csv(DATA / "results" / "combos.csv", keep_default_na=False,
                     na_values={"fraction_ai": [""], "tfidf_sim": [""]})
    df["flagged"] = df["label"].ne("Human")
    df["chain"] = df["l1"] + "-" + df["l2"] + "-" + df["l3"]
    orig_words = df[df["hops"] == 0].set_index("doc_id")["n_words"]
    broken = (df["hops"] > 0) & ((df["n_words"] < BROKEN_LENGTH * df["doc_id"].map(orig_words))
                                 | (df["tfidf_sim"].astype(float) < BROKEN_SIM))
    print(f"left out {broken.sum()} broken translations of {(df['hops'] > 0).sum()}")
    return df[~broken].copy()


def hop_curve(df):
    rows = []
    for (corpus, hop), g in df.groupby(["corpus", "hops"]):
        lo, hi = boot_ci(g["flagged"], rng)
        rows.append({"corpus": corpus, "hops": hop, "n": len(g), "flag_rate": g["flagged"].mean(),
                     "ci_low": lo, "ci_high": hi, "labelled_ai": g["label"].eq("AI").mean(),
                     "mean_fraction_ai": g["fraction_ai"].mean(),
                     "tfidf_sim": g["tfidf_sim"].astype(float).mean()})
    return pd.DataFrame(rows)


def last_language(df):
    rows = []
    t = df[df["hops"] > 0]
    for lang, g in t.groupby("last_lang"):
        rest = t[t["last_lang"] != lang]
        table = [[g["flagged"].sum(), (~g["flagged"]).sum()],
                 [rest["flagged"].sum(), (~rest["flagged"]).sum()]]
        lo, hi = boot_ci(g["flagged"], rng)
        rows.append({"language": LANG.get(lang, lang), "code": lang, "n": len(g),
                     "flag_rate": g["flagged"].mean(), "ci_low": lo, "ci_high": hi,
                     "rest_rate": rest["flagged"].mean(),
                     "p": stats.fisher_exact(table).pvalue})
    out = pd.DataFrame(rows)
    out["p_bh"] = bh(out["p"])
    return out.sort_values("flag_rate", ascending=False)


def contains_language(df):
    """Randomization test within documents on 3-hop texts."""
    t = df[df["hops"] == 3].copy()
    langs = sorted(set(t["l1"]) | set(t["l2"]) | set(t["l3"]))
    groups = [g.index.to_numpy() for _, g in t.groupby("doc_id")]
    y = t["flagged"].to_numpy(dtype=float)
    pos = {i: k for k, i in enumerate(t.index)}
    rows = []
    for lang in langs:
        has = t[["l1", "l2", "l3"]].eq(lang).any(axis=1).to_numpy()
        obs = y[has].mean() - y[~has].mean()
        null = np.empty(N_PERM)
        idx = [np.array([pos[i] for i in g]) for g in groups]
        for b in range(N_PERM):
            perm = np.arange(len(y))
            for g in idx:
                perm[g] = rng.permutation(g)
            h = has[perm]
            null[b] = y[h].mean() - y[~h].mean()
        rows.append({"language": LANG.get(lang, lang), "code": lang, "n_with": int(has.sum()),
                     "rate_with": y[has].mean(), "rate_without": y[~has].mean(),
                     "difference": obs, "p": (np.abs(null) >= abs(obs) - 1e-12).mean()})
    out = pd.DataFrame(rows)
    out["p_bh"] = bh(out["p"])
    return out.sort_values("difference", ascending=False)


def fingerprints(df, scorer):
    vocab = scorer.vec.get_feature_names_out()
    ai_set = set(scorer.ai_words)
    orig = df[df["hops"] == 0].set_index("doc_id")
    h1 = df[df["hops"] == 1].drop_duplicates(["doc_id", "l1"])
    rows, words = [], []
    for lang, g in h1.groupby("l1"):
        D = scorer.freq(g["text"].tolist()) - scorer.freq(orig.loc[g["doc_id"], "text"].tolist())
        sd = D.std(axis=0, ddof=1)
        z = np.divide(D.mean(axis=0), sd / np.sqrt(len(D)), out=np.zeros(D.shape[1]),
                      where=sd > 0)
        p = 2 * stats.norm.sf(np.abs(z))
        sel = hc_select(p)
        up = set(sel[z[sel] > 0])
        M, K, k = len(vocab), len(ai_set), len(up & ai_set)
        delta = (scorer.score(g["text"].tolist())
                 - scorer.score(orig.loc[g["doc_id"], "text"].tolist()))
        rows.append({"language": LANG.get(lang, lang), "code": lang, "n_docs": len(g),
                     "hc_stat": hc_statistic(p), "n_words_up": len(up),
                     "up_in_ai_list": k, "expected": len(up) * K / M,
                     "enrichment_p": stats.hypergeom.sf(k - 1, M, K, len(up)) if up else 1.0,
                     "mean_delta_hc_score": delta.mean(),
                     "delta_p": stats.wilcoxon(delta).pvalue,
                     "flag_rate_hop1": g["flagged"].mean()})
        for j in np.argsort(-z)[:15]:
            if j in up:
                words.append({"language": LANG.get(lang, lang), "word": vocab[j], "z": z[j],
                              "ai_list": j in ai_set})
    out = pd.DataFrame(rows)
    out["enrichment_p_bh"] = bh(out["enrichment_p"])
    out["delta_p_bh"] = bh(out["delta_p"])
    return out, pd.DataFrame(words)


def scatter(df, scorer):
    orig = df[df["hops"] == 0].copy()
    orig["hc_score"] = scorer.score(orig["text"].tolist())
    t = df[df["hops"] > 0].groupby("doc_id").agg(flag_rate=("flagged", "mean"),
                                                 max_fraction_ai=("fraction_ai", "max"))
    s = orig.set_index("doc_id")[["corpus", "hc_score", "fraction_ai"]].join(t)
    rows = []
    for corpus, g in s.groupby("corpus"):
        r = stats.spearmanr(g["hc_score"], g["flag_rate"])
        rows.append({"corpus": corpus, "n": len(g), "spearman": r.statistic, "p": r.pvalue})
    return s, pd.DataFrame(rows)


def plot(curve, last, contains, s):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colors = {"madstat": "#1f77b4", "news": "#d95f02"}
    names = {"madstat": "statistics abstracts", "news": "news articles"}
    for corpus, g in curve.groupby("corpus"):
        axes[0].plot(g["hops"], g["flag_rate"], marker="o", color=colors[corpus],
                     label=names[corpus])
        axes[0].fill_between(g["hops"], g["ci_low"], g["ci_high"], color=colors[corpus],
                             alpha=0.15)
    axes[0].set(xlabel="Google Translate hops", ylabel="share flagged (Mixed or AI)",
                title="Human text flagged as AI vs. hops")
    axes[0].xaxis.get_major_locator().set_params(integer=True)
    axes[0].legend()

    c = contains.sort_values("difference")
    err = None
    axes[1].barh(c["language"], c["difference"],
                 color=["#c0392b" if p < 0.05 else "#999999" for p in c["p_bh"]], xerr=err)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set(xlabel="flag rate with language in chain minus without",
                title="Effect of each language (3 hops; red: BH p < 0.05)")

    for corpus, g in s.groupby("corpus"):
        jitter = rng.uniform(-0.015, 0.015, len(g))
        axes[2].scatter(g["hc_score"], g["flag_rate"] + jitter, s=14, alpha=0.6,
                        color=colors[corpus], label=names[corpus])
    axes[2].set(xlabel="original AI-likeness (HC score, before translation)",
                ylabel="share of the document's translations flagged",
                title="Does looking AI-like beforehand predict flags?")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "combos.png", dpi=200)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    df = load()
    pairs = madstat_pairs()
    vec = CountVectorizer(lowercase=True, min_df=3, token_pattern=TOKEN)
    vec.fit([t for _, h, a in pairs for t in (h, a)] + df["text"].tolist())
    scorer = HCScorer(vec, [h for _, h, _ in pairs], [a for _, _, a in pairs])

    curve = hop_curve(df)
    last = last_language(df)
    contains = contains_language(df)
    fp, fp_words = fingerprints(df, scorer)
    s, corr = scatter(df, scorer)
    for name, t in [("hop_curve", curve), ("last_language", last), ("contains_language", contains),
                    ("fingerprints", fp), ("fingerprint_words", fp_words), ("scatter_corr", corr)]:
        t.to_csv(OUT / f"{name}.csv", index=False)
    s.to_csv(OUT / "scatter.csv")
    plot(curve, last, contains, s)

    print("\n== Flag rate vs hops ==\n" + curve.round(3).to_string(index=False))
    print("\n== By last language ==\n" + last.round(4).to_string(index=False))
    print("\n== Contains language (3 hops, randomization test) ==\n"
          + contains.round(4).to_string(index=False))
    print("\n== Language fingerprints (hop 1) ==\n" + fp.round(4).to_string(index=False))
    for lang, g in fp_words.groupby("language"):
        print(f"{lang:>9}: " + ", ".join(w + ("*" if a else "") for w, a in zip(g["word"], g["ai_list"])))
    print("(* on the AI-side word list)")
    print("\n== Original AI-likeness vs. flag rate ==\n" + corr.round(4).to_string(index=False))
    print(f"\nfigure -> {(FIG / 'combos.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
