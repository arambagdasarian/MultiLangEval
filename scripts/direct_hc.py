"""Higher Criticism analyses of the English outputs in the direct-translation study.

Run offline from the repository root with python scripts/direct_hc.py.
The paired corpus comprises originals scored under each of the three translators.
"""

import json

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from multilangeval import DATA
from multilangeval.features import TOKEN
from multilangeval.hc import hc_select, hc_statistic
from multilangeval.scoring import HCScorer, bh, boot_ci

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

if __package__:
    from .direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from .direct_method_names import METHOD_NAMES
else:
    from direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from direct_method_names import METHOD_NAMES

STUDY = DATA / "results" / "direct_translation"
OUT = STUDY / "analysis"
METHODS = {
    "Google": "google_translate.csv",
    "Haiku": "claude-haiku-5.5_translation.csv",
    "Terra": "gpt-6.1-terra_translation.csv",
}
CONTRASTS = [("Terra", "Google"), ("Haiku", "Google"), ("Terra", "Haiku")]
SEED = 236
N_PERM = 1999
WORD_SUPPORT = 10


def load_translations():
    frames = []
    for method, filename in METHODS.items():
        frame = pd.read_csv(STUDY / filename, keep_default_na=False)
        if (
            frame.doc_id.duplicated().any()
            or not frame.original_language.isin(LANGUAGE_CODES).all()
        ):
            raise ValueError(f"Unexpected document identifiers or language in {filename}")
        frame = frame.loc[frame.status.eq("scored")].copy()
        if not (frame.target_language.eq("en") & frame.text.str.strip().ne("")).all():
            raise ValueError(f"Scored entry with missing or non-English target in {filename}")
        frame["translator"] = method
        frames.append(frame[["doc_id", "original_language", "translator", "text", "label"]])
    data = pd.concat(frames, ignore_index=True).rename(columns={"original_language": "language"})
    if data.groupby("doc_id").language.nunique().max() != 1:
        raise ValueError("The same document has different source language codes across arms")
    complete = data.groupby("doc_id").size().eq(3)
    return data[data.doc_id.isin(complete[complete].index)].sort_values(
        ["language", "doc_id", "translator"], ignore_index=True
    )


def training_pairs():
    def records(name):
        with (DATA / "corpus" / name).open(encoding="utf-8") as handle:
            return {r["paper_id"]: r for r in map(json.loads, handle)}

    human, ai = records("human_en.jsonl"), records("ai.jsonl")
    if not ai.keys() <= human.keys():
        raise ValueError("An AI reference has no matched human abstract")
    return [(pid, human[pid]["text"], ai[pid]["text"]) for pid in sorted(ai)]


def cross_fitted_scores(data):
    """Validate on held-out English title pairs; average the five fits for external English texts."""
    pairs = training_pairs()
    fold_id = np.random.default_rng(SEED).permutation(len(pairs)) % 5
    external = np.zeros(len(data))
    reference, selected = [], []
    translated_text = data.text.tolist()
    for fold in range(5):
        train = [pair for k, pair in zip(fold_id, pairs) if k != fold]
        test = [pair for k, pair in zip(fold_id, pairs) if k == fold]
        _, hs, ais = zip(*train)
        vec = CountVectorizer(min_df=3, lowercase=True, token_pattern=TOKEN).fit([*hs, *ais])
        scorer = HCScorer(vec, hs, ais)
        vocabulary = vec.get_feature_names_out()
        for direction, indices in [("AI", scorer.ai_words), ("Human", scorer.human_words)]:
            for word in vocabulary[indices]:
                selected.append({"fold": fold + 1, "direction": direction, "word": word})
        pid, htest, atest = zip(*test)
        for kind, texts in [("Human", htest), ("AI", atest)]:
            for p, score in zip(pid, scorer.score(texts)):
                reference.append(
                    {"paper_id": p, "fold": fold + 1, "source": kind, "hc_score": score}
                )
        # Keep peak dense-matrix size bounded by the batch size.
        for i in range(0, len(data), 256):
            external[i : i + 256] += scorer.score(translated_text[i : i + 256]) / 5
    data = data.assign(hc_score=external)
    return data, pd.DataFrame(reference), pd.DataFrame(selected)


def paired_scores(data):
    rng = np.random.default_rng(SEED)
    rows = []
    for lang, group in data.groupby("language", sort=True):
        scores = group.pivot(index="doc_id", columns="translator", values="hc_score")
        for left, right in CONTRASTS:
            delta = (scores[left] - scores[right]).to_numpy()
            up, down = int((delta > 1e-10).sum()), int((delta < -1e-10).sum())
            low, high = boot_ci(delta, rng, n_boot=5000)
            rows.append(
                {
                    "language": lang,
                    "left": left,
                    "right": right,
                    "n": len(delta),
                    "mean_left": scores[left].mean(),
                    "mean_right": scores[right].mean(),
                    "mean_difference": delta.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "median_difference": np.median(delta),
                    "positive": up,
                    "negative": down,
                    "tied": len(delta) - up - down,
                    "p_sign": stats.binomtest(up, up + down).pvalue if up + down else 1,
                }
            )
    out = pd.DataFrame(rows)
    out["q_sign"] = bh(out.p_sign)
    return out


def pangram_concordance(data):
    """Rank flagged versus Human texts from the same language and translator, with half credit for ties."""
    rng = np.random.default_rng(SEED)
    draws = 4999
    rows = []
    for method, group in data.groupby("translator", sort=True):
        languages = []
        observed, total_pairs, n_flags, n_human = 0.0, 0, 0, 0
        null = np.zeros(draws)
        for lang, g in group.groupby("language", sort=True):
            flags = g.label.ne("Human").to_numpy()
            nf, nh = int(flags.sum()), int((~flags).sum())
            if not nf or not nh:
                continue
            languages.append(lang)
            ranks = stats.rankdata(g.hc_score.to_numpy())
            rank_offset = nf * (nf + 1) / 2
            observed += ranks[flags].sum() - rank_offset
            total_pairs += nf * nh
            n_flags += nf
            n_human += nh
            # Each replicate retains this stratum's margins and uniformly reassigns
            # the flags to originals. All pairwise comparisons share those assignments.
            for start in range(0, draws, 256):
                size = min(256, draws - start)
                permutation = rng.random((size, len(g)))
                flagged_index = np.argpartition(permutation, nf - 1, axis=1)[:, :nf]
                null[start : start + size] += ranks[flagged_index].sum(axis=1) - rank_offset
        deviation = abs(observed - total_pairs / 2)
        p_value = (1 + np.count_nonzero(abs(null - total_pairs / 2) >= deviation - 1e-10)) / (
            draws + 1
        )
        rows.append(
            {
                "translator": method,
                "common_cohort_n": len(group),
                "n_languages_with_both_labels": len(languages),
                "included_language_codes": "|".join(
                    code for code in LANGUAGE_CODES if code in languages
                ),
                "n_flagged_in_contributing_strata": n_flags,
                "n_human_in_contributing_strata": n_human,
                "within_language_pairs": total_pairs,
                "concordance_auc": observed / total_pairs,
                "null_draws": draws,
                "p_stratified_shuffle": p_value,
            }
        )
    out = pd.DataFrame(rows)
    out["q_stratified_shuffle"] = bh(out.p_stratified_shuffle)
    return out


def binomial_lookup(n):
    """Conditional two-sided sign-test p for k left-only among d discordances."""
    table = np.ones((n + 1, n + 1))
    for d in range(1, n + 1):
        k = np.arange(d + 1)
        table[d, : d + 1] = np.minimum(1, 2 * stats.binom.cdf(np.minimum(k, d - k), d, 0.5))
    return table


def permuted_hc_p(differences, discordances, lookup, observed, rng):
    """Swap complete translator versions within each document, preserving word dependence."""
    signed = differences.astype("float32")
    tail_count = 0
    for start in range(0, N_PERM, 128):
        size = min(128, N_PERM - start)
        flips = (2 * rng.integers(0, 2, (size, len(signed))) - 1).astype("float32")
        left_only = ((flips @ signed + discordances) / 2).astype(int)
        pvals = lookup[discordances, left_only]
        tail_count += sum(hc_statistic(p) >= observed - 1e-10 for p in pvals)
    return (1 + tail_count) / (1 + N_PERM)


def fingerprints(data, selected):
    """Per-word paired English usage differences and a document-swap test of their HC statistic."""
    rng = np.random.default_rng(SEED)
    ai_votes = selected[selected.direction == "AI"].groupby("word").size()
    human_votes = selected[selected.direction == "Human"].groupby("word").size()
    summaries, details = [], []
    for lang, group in data.groupby("language", sort=True):
        versions = group.pivot(index="doc_id", columns="translator", values="text")
        # Each candidate occurred in at least ten independent documents in this pair.
        # Filtering on the union within documents is invariant to swapping their labels.
        vec = CountVectorizer(binary=True, token_pattern=r"(?u)\b[^\W\d_]+\b")
        vec.fit(versions.to_numpy().ravel())
        vocab = vec.get_feature_names_out()
        presence = {m: vec.transform(versions[m]).toarray().astype(bool) for m in METHODS}
        lookup = binomial_lookup(len(versions))
        for left, right in CONTRASTS:
            include = (presence[left] | presence[right]).sum(axis=0) >= WORD_SUPPORT
            a, b = presence[left][:, include], presence[right][:, include]
            words = vocab[include]
            diff = a.astype(np.int8) - b.astype(np.int8)
            up, down = (diff > 0).sum(axis=0), (diff < 0).sum(axis=0)
            disc = up + down
            pvals = lookup[disc, up]
            observed = hc_statistic(pvals)
            indices = hc_select(pvals)
            # Keep ties at the HC cutoff together for discrete exact p-values.
            hc = (
                (pvals <= pvals[indices].max())
                if observed > 0 and len(indices)
                else np.zeros_like(pvals, dtype=bool)
            )
            p_global = permuted_hc_p(diff, disc, lookup, observed, rng)
            summaries.append(
                {
                    "language": lang,
                    "left": left,
                    "right": right,
                    "n": len(versions),
                    "n_words_tested": len(words),
                    "hc_stat": observed,
                    "hc_selected_left": ((up > down) & hc).sum(),
                    "hc_selected_right": ((down > up) & hc).sum(),
                    "p_swap_mc": p_global,
                }
            )
            details.append(
                pd.DataFrame(
                    {
                        "language": lang,
                        "left": left,
                        "right": right,
                        "word": words,
                        "n": len(versions),
                        "docs_containing_left": a.sum(axis=0),
                        "docs_containing_right": b.sum(axis=0),
                        "left_only": up,
                        "right_only": down,
                        "difference_pp": 100 * (up - down) / len(versions),
                        "hc_selected": hc,
                        "p_word": pvals,
                        "reference_ai_folds": ai_votes.reindex(words, fill_value=0).to_numpy(),
                        "reference_human_folds": human_votes.reindex(
                            words, fill_value=0
                        ).to_numpy(),
                    }
                )
            )
    summary = pd.DataFrame(summaries)
    summary["q_swap_mc"] = bh(summary.p_swap_mc)
    detail = pd.concat(details, ignore_index=True)
    detail["q_word_global"] = bh(detail.p_word)
    significant = detail.q_word_global.le(0.05)
    keys = ["language", "left", "right"]
    summary = summary.merge(
        detail.assign(word_q05=significant).groupby(keys, as_index=False).word_q05.sum(),
        on=keys,
        validate="one_to_one",
    )
    return summary, detail


def plot(scores, words):
    languages = list(LANGUAGE_CODES)
    colors = {"Terra": "#5c4392", "Haiku": "#a75012"}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax, heat) = plt.subplots(
        1, 2, figsize=(12.2, 6.5), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.subplots_adjust(left=0.105, right=0.955, top=0.80, bottom=0.30, wspace=0.25)
    y = np.arange(len(languages))
    ax.axvline(0, color="#999999", lw=0.9, ls="--")
    for method, offset in [("Terra", -0.13), ("Haiku", 0.13)]:
        subset = (
            scores[scores.left.eq(method) & scores.right.eq("Google")]
            .set_index("language")
            .loc[languages]
        )
        mean = subset.mean_difference.to_numpy()
        error = np.vstack([mean - subset.ci_low.to_numpy(), subset.ci_high.to_numpy() - mean])
        ax.errorbar(
            mean,
            y + offset,
            xerr=error,
            fmt="o" if method == "Terra" else "s",
            color=colors[method],
            label=METHOD_NAMES[method],
            ms=5,
            capsize=2.0,
            lw=1.3,
        )
    ax.set(
        yticks=y,
        yticklabels=[LANGUAGE_NAMES[code] for code in languages],
        xlabel=f"Mean paired Higher Criticism score difference\nfrom {METHOD_NAMES['Google']}",
        ylim=(len(y) - 0.5, -0.5),
    )
    ax.xaxis.grid(True, alpha=0.16)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.26), borderaxespad=0)
    ax.set_title(
        "A   English word-frequency score", loc="left", fontsize=12, fontweight="bold", pad=14
    )

    comparison = words[words.left.eq("Terra") & words.right.eq("Google")]
    matrix = comparison.pivot(index="language", columns="word", values="difference_pp").loc[
        languages
    ]
    complete = matrix.dropna(axis=1)
    rank = complete.mean(axis=0).sort_values()
    chosen = [*rank.index[:4], *rank.index[-4:]]
    matrix = complete[chosen]
    values = matrix.to_numpy()
    bound = max(1.0, np.abs(values).max())
    image = heat.imshow(values, cmap="BrBG", norm=TwoSlopeNorm(0, -bound, bound), aspect="auto")
    for (row, col), value in np.ndenumerate(values):
        heat.text(
            col,
            row,
            f"{value:+.0f}" if abs(value) >= 0.5 else "0",
            fontsize=8,
            ha="center",
            va="center",
            color="white" if abs(value) / bound > 0.68 else "#222222",
        )
    heat.set(xticks=range(len(chosen)), xticklabels=chosen, yticks=y, yticklabels=[])
    heat.tick_params(axis="y", length=0)
    plt.setp(heat.get_xticklabels(), rotation=32, ha="right", rotation_mode="anchor")
    heat.set_title(
        "B   Word use in translated abstracts", loc="left", fontsize=12, fontweight="bold", pad=14
    )
    bar = fig.colorbar(
        image, cax=heat.inset_axes([0.03, -0.30, 0.94, 0.04]), orientation="horizontal"
    )
    bar.set_label(
        f"{METHOD_NAMES['Terra']} − {METHOD_NAMES['Google']}\n"
        "Share of abstracts containing the word (percentage points)",
        fontsize=9,
    )
    fig.suptitle(
        "Lexical differences between translations of the same abstracts",
        fontsize=17,
        fontweight="bold",
        x=0.105,
        ha="left",
        y=0.965,
    )
    fig.text(
        0.105,
        0.865,
        "English translations of matched abstracts, grouped by their original language.",
        fontsize=10,
    )
    fig.text(
        0.105,
        0.035,
        "Bars show pointwise 95% document-bootstrap intervals. Heatmap words have the four largest mean increases or decreases among terms eligible in all nine languages.",
        fontsize=8.5,
    )
    dest = OUT / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(dest / f"hc_fingerprints.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    data = load_translations()
    data, reference, selected = cross_fitted_scores(data)
    summary = paired_scores(data)
    with threadpool_limits(limits=1, user_api="blas"):
        global_tests, word_tests = fingerprints(data, selected)
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "scores": data.drop(columns="text"),
        "reference_oof": reference,
        "reference_words": selected,
        "paired_scores": summary,
        "pangram_association": pangram_concordance(data),
        "fingerprint_tests": global_tests,
        "fingerprint_words": word_tests,
    }
    for name, table in tables.items():
        if "language" in table:
            table = table.sort_values(
                "language",
                key=lambda s: pd.Categorical(s, LANGUAGE_CODES, ordered=True),
                kind="stable",
            )
        # Apply display names after fitting so sorting methods cannot reassign random draws.
        for column in ("translator", "left", "right"):
            if column in table:
                table = table.assign(**{column: table[column].map(METHOD_NAMES)})
        table.to_csv(OUT / f"hc_{name}.csv", index=False)
    plot(summary, word_tests)
    auc = roc_auc_score(reference.source.eq("AI"), reference.hc_score)
    print(
        f"Paired source abstracts = {data.doc_id.nunique()}; held-out reference AUROC = {auc:.4f}."
    )


if __name__ == "__main__":
    main()
