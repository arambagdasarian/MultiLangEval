"""Offline analysis of the hop-count experiments. Spends no credits.

Reads data/results/chain.csv (Daniel's 3-hop pilot) and data/results/hops.csv
(the full run, if it exists) and writes tables to data/results/analysis/ and
figures to report/figures/.

Three analyses, all on English back-translations:

1. Detector curve. Pangram fraction_ai and labels against the number of hops,
   per corpus and method, with bootstrap CIs. Paired test against the
   original for every (corpus, method, hop) cell (sign test on documents whose
   score rose vs. fell by more than 0.01), Benjamini-Hochberg across cells.

2. HC AI-likeness score (Lecture 5 HC classifier). From MADStat pairs (a human
   abstract and its AI twin written from the same title), per-word two-sample
   tests give one p-value per word; HC thresholding keeps the discriminating
   words, split into AI-side and human-side lists. A document's score is
       L(d) = sum_{j in AI words} u_j - sum_{j in human words} u_j,
   u_j = its frequency of word j (per 1,000 words) minus the training mean.
   Positive means AI-like. The score is cross-fitted: the word lists used on a
   paper's documents are learned from the other folds' papers only, so no
   document is scored by lists it helped choose. News articles have no AI twins
   and are scored with lists learned from all MADStat pairs (a domain shift).

3. HC word drift. For each method and hop, a paired per-word test of
   (frequency after k hops) - (frequency in the original) across documents.
   The HC statistic measures how much sparse word-level change translation
   causes; the HC-selected words that increase are compared with the AI-side
   word list (hypergeometric enrichment test).

    uv run python scripts/analyze_hops.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score

from multilangeval import DATA, ROOT
from multilangeval.features import TOKEN
from multilangeval.hc import hc_select, hc_statistic, word_tests

OUT = DATA / "results" / "analysis"
FIG = ROOT / "report" / "figures"
N_FOLDS = 5
N_BOOT = 2000
BROKEN_LENGTH = 0.6
BROKEN_SIM = 0.3
rng = np.random.default_rng(236)


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = p[order] * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1)
    return out


def boot_ci(x):
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(N_BOOT, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def load_results():
    frames = []
    for name in ["chain.csv", "hops.csv"]:
        path = DATA / "results" / name
        if path.exists():
            df = pd.read_csv(path)
            if "corpus" not in df:
                df["corpus"] = np.where(df["source"] == "ai", "madstat-ai", "madstat")
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.loc[df["source"] == "ai", "corpus"] = "madstat-ai"
    # hops.csv comes last, so its rows win for documents in both runs.
    df = df.drop_duplicates(["doc_id", "method", "hops"], keep="last")
    # A broken translation (Google returning 12 words for a 181-word abstract,
    # an LLM looping on one syllable) is a translation failure, not a detector
    # result. Same rule as demo.md: under 60% of the original length or TF-IDF
    # similarity under 0.3. Broken versions are left out of their own cell only.
    orig_words = df[df["hops"] == 0].set_index("doc_id")["n_words"]
    broken = (df["hops"] > 0) & (
        (df["n_words"] < BROKEN_LENGTH * df["doc_id"].map(orig_words))
        | (df["tfidf_sim"] < BROKEN_SIM)
    )
    print(f"left out {broken.sum()} broken translations of {(df['hops'] > 0).sum()}:")
    print(df[broken].groupby(["corpus", "method", "hops"]).size().to_string())
    return df[~broken]


def corpus_pairs():
    """MADStat (human, AI) pairs sharing a paper_id, in file order."""
    def read(name):
        return {json.loads(l)["paper_id"]: json.loads(l)
                for l in (DATA / "corpus" / name).open()}
    human, ai = read("human.jsonl"), read("ai.jsonl")
    return [(pid, human[pid]["text"], ai[pid]["text"]) for pid in ai if pid in human]


def detector_curve(df):
    rows = []
    for (corpus, method), g in df[df["hops"] > 0].groupby(["corpus", "method"]):
        base = df[(df["corpus"] == corpus) & (df["hops"] == 0)].set_index("doc_id")["fraction_ai"]
        for hop, h in g.groupby("hops"):
            h = h.set_index("doc_id")
            b = base.reindex(h.index)
            diff = h["fraction_ai"] - b
            # Sign test: Pangram scores sit at 0 or 1 for most texts, so count
            # documents whose score moved by more than 0.01 in each direction.
            rose, fell = int((diff > 0.01).sum()), int((diff < -0.01).sum())
            p = stats.binomtest(rose, rose + fell).pvalue if rose + fell else 1.0
            lo, hi = boot_ci(h["fraction_ai"])
            rows.append({
                "corpus": corpus, "method": method, "hops": hop, "n": len(h),
                "mean_fraction_ai": h["fraction_ai"].mean(), "ci_low": lo, "ci_high": hi,
                "share_ai": h["label"].eq("AI").mean(),
                "share_not_human": h["label"].ne("Human").mean(),
                "n_rose": rose, "n_fell": fell,
                "p_vs_original": p, "tfidf_sim": h["tfidf_sim"].mean(),
            })
    out = pd.DataFrame(rows)
    out["p_bh"] = bh(out["p_vs_original"])
    for corpus in df["corpus"].unique():
        orig = df[(df["corpus"] == corpus) & (df["hops"] == 0)]
        lo, hi = boot_ci(orig["fraction_ai"])
        out.loc[len(out)] = {
            "corpus": corpus, "method": "none", "hops": 0, "n": len(orig),
            "mean_fraction_ai": orig["fraction_ai"].mean(), "ci_low": lo, "ci_high": hi,
            "share_ai": orig["label"].eq("AI").mean(),
            "share_not_human": orig["label"].ne("Human").mean(),
            "n_rose": 0, "n_fell": 0, "p_vs_original": np.nan, "tfidf_sim": 1.0, "p_bh": np.nan,
        }
    return out.sort_values(["corpus", "method", "hops"]).reset_index(drop=True)


class HCScorer:
    """Lecture 5 HC classifier trained on (human, AI) word frequencies."""

    def __init__(self, vec, human_texts, ai_texts):
        self.vec = vec
        H, A = self.freq(human_texts), self.freq(ai_texts)
        z, p = word_tests(A, H)  # z > 0: word used more by AI
        sel = hc_select(p)
        self.ai_words = sel[z[sel] > 0]
        self.human_words = sel[z[sel] < 0]
        self.center = np.vstack([H, A]).mean(axis=0)

    def freq(self, texts):
        C = self.vec.transform(texts).toarray().astype(float)
        return 1000 * C / np.maximum(C.sum(axis=1, keepdims=True), 1)

    def score(self, texts):
        u = self.freq(texts) - self.center
        return u[:, self.ai_words].sum(axis=1) - u[:, self.human_words].sum(axis=1)


def hc_scores(df, pairs, vec):
    pid_of = {f"human-{pid}": pid for pid, _, _ in pairs} | {f"ai-{pid}": pid for pid, _, _ in pairs}
    pids = np.array([pid for pid, _, _ in pairs])
    fold_of = dict(zip(pids, rng.permutation(len(pids)) % N_FOLDS))
    df = df.copy()
    df["hc_score"] = np.nan
    heldout = []  # (true label, score) on originals, as a check that the score works
    for f in range(N_FOLDS):
        train = [(h, a) for pid, h, a in pairs if fold_of[pid] != f]
        scorer = HCScorer(vec, [h for h, _ in train], [a for _, a in train])
        mask = df["doc_id"].map(lambda d, f=f: fold_of.get(pid_of.get(d)) == f)
        df.loc[mask, "hc_score"] = scorer.score(df.loc[mask, "text"].tolist())
        test = [(h, a) for pid, h, a in pairs if fold_of[pid] == f]
        heldout += [(0, s) for s in scorer.score([h for h, _ in test])]
        heldout += [(1, s) for s in scorer.score([a for _, a in test])]
    full = HCScorer(vec, [h for _, h, _ in pairs], [a for _, _, a in pairs])
    other = df["hc_score"].isna()
    if other.any():  # news: no AI twins, use lists learned on all MADStat pairs
        df.loc[other, "hc_score"] = full.score(df.loc[other, "text"].tolist())
    y, s = zip(*heldout)
    return df, roc_auc_score(y, s), full


def hc_score_curve(df):
    rows = []
    base = df[df["hops"] == 0].set_index(["corpus", "doc_id"])["hc_score"]
    for (corpus, method, hop), g in df[df["hops"] > 0].groupby(["corpus", "method", "hops"]):
        delta = g.set_index(["corpus", "doc_id"])["hc_score"] - base.reindex(
            g.set_index(["corpus", "doc_id"]).index)
        lo, hi = boot_ci(delta)
        level = g["hc_score"]
        lvl_lo, lvl_hi = boot_ci(level)
        rows.append({"corpus": corpus, "method": method, "hops": hop, "n": len(delta),
                     "mean_hc": level.mean(), "hc_low": lvl_lo, "hc_high": lvl_hi,
                     "mean_delta_hc": delta.mean(), "ci_low": lo, "ci_high": hi,
                     "p_vs_original": stats.wilcoxon(delta).pvalue})
    for corpus, g in df[df["hops"] == 0].groupby("corpus"):
        lo, hi = boot_ci(g["hc_score"])
        rows.append({"corpus": corpus, "method": "none", "hops": 0, "n": len(g),
                     "mean_hc": g["hc_score"].mean(), "hc_low": lo, "hc_high": hi,
                     "mean_delta_hc": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                     "p_vs_original": np.nan})
    out = pd.DataFrame(rows)
    out["p_bh"] = bh(out["p_vs_original"].fillna(1))
    out.loc[out["method"] == "none", "p_bh"] = np.nan
    return out.sort_values(["corpus", "method", "hops"]).reset_index(drop=True)


def word_drift(df, vec, full):
    vocab = vec.get_feature_names_out()
    ai_set, human_set = set(full.ai_words), set(full.human_words)
    rows, words = [], []
    human_like = df[df["corpus"] != "madstat-ai"]
    for (corpus, method, hop), g in human_like[human_like["hops"] > 0].groupby(
            ["corpus", "method", "hops"]):
        orig = human_like[(human_like["corpus"] == corpus) & (human_like["hops"] == 0)]
        orig = orig.set_index("doc_id").loc[g["doc_id"]]
        D = full.freq(g["text"].tolist()) - full.freq(orig["text"].tolist())
        sd = D.std(axis=0, ddof=1)
        z = np.divide(D.mean(axis=0), sd / np.sqrt(len(D)), out=np.zeros(D.shape[1]),
                      where=sd > 0)
        p = 2 * stats.norm.sf(np.abs(z))
        sel = hc_select(p)
        up = set(sel[z[sel] > 0])
        down = set(sel[z[sel] < 0])
        # Enrichment: are words translation adds over-represented among AI-side words?
        M, K = len(vocab), len(ai_set)
        k = len(up & ai_set)
        enrich_p = stats.hypergeom.sf(k - 1, M, K, len(up)) if up else 1.0
        rows.append({
            "corpus": corpus, "method": method, "hops": hop, "n_docs": len(D),
            "hc_stat": hc_statistic(p), "n_selected": len(sel), "n_up": len(up),
            "n_down": len(down), "up_in_ai_list": k, "up_in_human_list": len(up & human_set),
            "down_in_ai_list": len(down & ai_set), "down_in_human_list": len(down & human_set),
            "expected_up_in_ai_list": len(up) * K / M, "enrichment_p": enrich_p,
        })
        top = np.argsort(-np.abs(z))[:40]
        words += [{"corpus": corpus, "method": method, "hops": hop, "word": vocab[j],
                   "z": z[j], "mean_change_per_1000": D[:, j].mean(),
                   "ai_list": j in ai_set, "human_list": j in human_set}
                  for j in top if j in sel]
    out = pd.DataFrame(rows)
    out["enrichment_p_bh"] = bh(out["enrichment_p"])
    return out, pd.DataFrame(words)


def plot(curve, hc_curve):
    FIG.mkdir(parents=True, exist_ok=True)
    colors = {"mt": "#1f77b4", "llm": "#d95f02"}
    names = {"mt": "Google Translate", "llm": "LLM translation"}
    styles = {"madstat": "-", "news": "--", "madstat-ai": ":"}
    labels = {"madstat": "human abstracts", "news": "human news", "madstat-ai": "AI abstracts"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (corpus, method), g in curve[curve["method"] != "none"].groupby(["corpus", "method"]):
        base = curve[(curve["corpus"] == corpus) & (curve["hops"] == 0)]
        g = pd.concat([base, g]).sort_values("hops")
        axes[0].plot(g["hops"], g["share_not_human"], styles[corpus], marker="o",
                     color=colors[method], label=f"{names[method]}, {labels[corpus]}")
    axes[0].set(xlabel="translation hops", ylabel="share labelled AI or Mixed",
                title="Pangram labels vs. hops", ylim=(-0.03, 1.03))
    for (corpus, method), g in hc_curve[hc_curve["method"] != "none"].groupby(["corpus", "method"]):
        base = hc_curve[(hc_curve["corpus"] == corpus) & (hc_curve["hops"] == 0)]
        g = pd.concat([base, g]).sort_values("hops")
        axes[1].plot(g["hops"], g["mean_hc"], styles[corpus], marker="o",
                     color=colors[method], label=f"{names[method]}, {labels[corpus]}")
        axes[1].fill_between(g["hops"], g["hc_low"], g["hc_high"], color=colors[method],
                             alpha=0.12)
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set(xlabel="translation hops", ylabel="HC AI-likeness score (positive = AI-like)",
                title="Word-level AI-likeness vs. hops (95% CI)")
    for ax in axes:
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "hops.png", dpi=200)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_results()
    pairs = corpus_pairs()
    vec = CountVectorizer(lowercase=True, min_df=3, token_pattern=TOKEN)
    vec.fit([t for _, h, a in pairs for t in (h, a)] + df["text"].tolist())

    curve = detector_curve(df)
    df, auc, full = hc_scores(df, pairs, vec)
    hc_curve = hc_score_curve(df)
    drift, words = word_drift(df, vec, full)

    curve.to_csv(OUT / "detector_curve.csv", index=False)
    hc_curve.to_csv(OUT / "hc_score_curve.csv", index=False)
    drift.to_csv(OUT / "word_drift.csv", index=False)
    words.to_csv(OUT / "word_drift_top_words.csv", index=False)
    df.drop(columns="text").to_csv(OUT / "scored_versions.csv", index=False)
    vocab = vec.get_feature_names_out()
    (OUT / "hc_word_lists.json").write_text(json.dumps({
        "ai_words": sorted(vocab[full.ai_words].tolist()),
        "human_words": sorted(vocab[full.human_words].tolist()),
    }, indent=1))
    plot(curve, hc_curve)

    pd.set_option("display.width", 200)
    print(f"HC classifier, held-out AUC on original abstracts (human vs AI): {auc:.3f}")
    print(f"HC word lists from all {len(pairs)} pairs: {len(full.ai_words)} AI-side, "
          f"{len(full.human_words)} human-side")
    print("AI-side words:", ", ".join(vocab[full.ai_words][:40]))
    print("human-side words:", ", ".join(vocab[full.human_words][:40]))
    print("\n== Detector curve ==")
    print(curve.round(3).to_string(index=False))
    print("\n== HC AI-likeness score, change from original ==")
    print(hc_curve.round(3).to_string(index=False))
    print("\n== HC word drift (human texts) ==")
    print(drift.round(3).to_string(index=False))
    print("\n== Top drifting words, human abstracts ==")
    for (corpus, method, hop), g in words.groupby(["corpus", "method", "hops"]):
        up = g[g["z"] > 0].head(12)
        down = g[g["z"] < 0].head(12)
        fmt = lambda r: r["word"] + ("*" if r["ai_list"] else "") + ("^" if r["human_list"] else "")
        print(f"{corpus} {method} {hop} hops  up: {', '.join(up.apply(fmt, axis=1))}")
        print(f"{' ' * len(f'{corpus} {method} {hop} hops')}  down: {', '.join(down.apply(fmt, axis=1))}")
    print("(* on AI-side list, ^ on human-side list)")
    print(f"\nwrote tables -> {OUT.relative_to(ROOT)}, figure -> {(FIG / 'hops.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
