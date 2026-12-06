"""Paired Pangram outcomes for native abstracts and three translations.

Run from the repository root with python scripts/direct_paired.py. The experiment
files are read locally. Only tables and figures in direct_translation/analysis
are written.
"""

import csv
import hashlib
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy import stats

from multilangeval import DATA
from multilangeval.scoring import bh

if __package__:
    from .direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from .direct_method_names import METHOD_NAMES
else:
    from direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from direct_method_names import METHOD_NAMES

BASE = DATA / "results" / "direct_translation"
OUT = BASE / "analysis"
FILES = {
    "Native": "native_baseline.csv",
    METHOD_NAMES["Google"]: "google_translate.csv",
    METHOD_NAMES["Haiku"]: "claude-haiku-5.5_translation.csv",
    METHOD_NAMES["Terra"]: "gpt-6.1-terra_translation.csv",
}
ENGINES = list(FILES)[1:]
LABELS = {"Human", "Mixed", "AI"}
COLOR = {
    "Native": "#43505c",
    METHOD_NAMES["Google"]: "#007e74",
    METHOD_NAMES["Haiku"]: "#a75012",
    METHOD_NAMES["Terra"]: "#5c4392",
}
SPLIT_SEED = "MultiLangEval-direct-v1-236"


def load():
    frames = []
    originals = None
    for method, filename in FILES.items():
        d = pd.read_csv(BASE / filename, keep_default_na=False, dtype={"pangram_version": str})
        if d.doc_id.duplicated().any():
            raise ValueError(f"Duplicate doc_id in {filename}")
        keys = d.set_index("doc_id")[["source", "original_language", "original_n_words", "title"]]
        if originals is None:
            originals = keys.sort_index()
        elif not keys.sort_index().equals(originals):
            raise ValueError(f"Original metadata do not match in {filename}")
        if set(d.original_language) != set(LANGUAGE_CODES) or set(d.source) != {"human"}:
            raise ValueError(f"Unexpected corpus in {filename}")
        scored = d.status.eq("scored")
        if (
            not d.loc[scored, "label"].isin(LABELS).all()
            or d.loc[~scored, "label"].ne("").any()
            or d.loc[scored, "pangram_version"].ne("4.1").any()
        ):
            raise ValueError(f"Invalid scored or missing labels in {filename}")
        if method == "Native":
            if not d.target_language.equals(d.original_language):
                raise ValueError("Native language changed in baseline")
        elif d.target_language.ne("en").any():
            raise ValueError(f"Unexpected target language in {filename}")
        d["translator"] = method
        d["scored"] = scored
        d["n_words"] = pd.to_numeric(d.n_words, errors="coerce")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def interval(count, n):
    if not n:
        return np.nan, np.nan
    ci = stats.binomtest(count, n).proportion_ci(confidence_level=0.95, method="wilson")
    return ci.low, ci.high


def strata(language):
    yield "All", language.index
    for code in LANGUAGE_CODES:
        yield code, language.index[language.eq(code)]


def rates(data, language, labels):
    common = labels.dropna().index
    word_counts = data.pivot(index="doc_id", columns="translator", values="n_words")
    long_ids = common.intersection(word_counts.index[word_counts.ge(150).all(axis=1)])
    cohorts = {"available": language.index, "common": common, "common_all_ge150": long_ids}
    rows = []
    for cohort, ids in cohorts.items():
        for code, group_ids in strata(language):
            subset = data[data.doc_id.isin(group_ids.intersection(ids))]
            for method in FILES:
                all_rows = subset[subset.translator.eq(method)]
                scored = all_rows[all_rows.scored]
                n = len(scored)
                ai = scored.label.eq("AI").sum()
                mixed = scored.label.eq("Mixed").sum()
                flag = ai + mixed
                flag_lo, flag_hi = interval(flag, n)
                ai_lo, ai_hi = interval(ai, n)
                rows.append(
                    {
                        "cohort": cohort,
                        "language": code,
                        "method": method,
                        "n_in_cohort": len(all_rows),
                        "n_scored": n,
                        "excluded": len(all_rows) - n,
                        "human": n - flag,
                        "mixed": mixed,
                        "ai": ai,
                        "flagged": flag,
                        "flag_rate": flag / n if n else np.nan,
                        "flag_ci_low": flag_lo,
                        "flag_ci_high": flag_hi,
                        "ai_rate": ai / n if n else np.nan,
                        "ai_ci_low": ai_lo,
                        "ai_ci_high": ai_hi,
                        "mean_fraction_ai": pd.to_numeric(scored.fraction_ai).mean(),
                        "mean_fraction_ai_assisted": pd.to_numeric(
                            scored.fraction_ai_assisted
                        ).mean(),
                    }
                )
    return pd.DataFrame(rows)


def paired_tests(labels, language):
    rows = []
    for code, ids in strata(language):
        for a, b in combinations(FILES, 2):
            matched = labels.loc[ids, [a, b]].dropna()
            for endpoint, yes in [("flag", {"Mixed", "AI"}), ("ai_only", {"AI"})]:
                positive = matched.isin(yes)
                a_only = int((positive[a] & ~positive[b]).sum())
                b_only = int((positive[b] & ~positive[a]).sum())
                both = int(positive.all(axis=1).sum())
                neither = len(matched) - both - a_only - b_only
                discordant = a_only + b_only
                p = stats.binomtest(b_only, discordant, 0.5).pvalue if discordant else 1.0
                rows.append(
                    {
                        "language": code,
                        "outcome": endpoint,
                        "method_a": a,
                        "method_b": b,
                        "n": len(matched),
                        "a_only": a_only,
                        "b_only": b_only,
                        "both": both,
                        "neither": neither,
                        "a_rate": (both + a_only) / len(matched),
                        "b_rate": (both + b_only) / len(matched),
                        "risk_difference_b_minus_a": (b_only - a_only) / len(matched),
                        "p_exact": p,
                    }
                )
    df = pd.DataFrame(rows)
    df["q_bh"] = df.groupby("outcome")["p_exact"].transform(bh)
    return df


def exact_omnibus(flags):
    """Conditional tail of Cochran's Q for three exchangeable translator labels.

    Within a row with one or two flags there are three equally likely
    allocations. Two column totals determine the third; dynamic programming
    counts allocations with Python integers. Concordant documents contribute
    a constant to every translator and can be omitted from the calculation.
    """
    row_sum = flags.sum(axis=1)
    flexible = flags.loc[row_sum.isin([1, 2])]
    one = int(row_sum.eq(1).sum())
    two = int(row_sum.eq(2).sum())
    if not len(flexible):
        return one, two, 0.0, 1.0
    total = one + 2 * two
    observed = int(np.square(flexible.sum(axis=0)).sum())
    ways = np.ones((1, 1), dtype=object)
    for n_flags in [1] * one + [2] * two:
        side = len(ways) + 1
        updated = np.zeros((side, side), dtype=object)
        updated[1:, :-1] += ways
        updated[:-1, 1:] += ways
        if n_flags == 1:
            updated[:-1, :-1] += ways
        else:
            updated[1:, 1:] += ways
        ways = updated
    a, b = np.indices(ways.shape)
    extreme = a * a + b * b + (total - a - b) ** 2 >= observed
    denominator = 3 ** len(flexible)
    if ways.sum() != denominator:
        raise ArithmeticError("Incomplete conditional permutation distribution")
    q = (3 * observed - total**2) / len(flexible)
    return one, two, q, int(ways[extreme].sum()) / denominator


def omnibus_tests(labels, language):
    rows = []
    for code, ids in strata(language):
        fitted = labels.loc[ids, ENGINES].dropna()
        flags = fitted.isin(["Mixed", "AI"])
        one, two, statistic, p = exact_omnibus(flags)
        rows.append(
            {
                "language": code,
                "n": len(flags),
                "one_flag": one,
                "two_flags": two,
                "concordant": len(flags) - one - two,
                "cochran_q": statistic,
                "p_exact": p,
            }
        )
    df = pd.DataFrame(rows)
    df["q_bh"] = bh(df.p_exact)
    return df


def screen(data, language):
    """Outcome-blind 50:50 split per source language; document stays in one fold."""
    splits = {}
    for code in LANGUAGE_CODES:
        group = language.index[language.eq(code)]
        ordered = sorted(
            group, key=lambda i: hashlib.sha256(f"{SPLIT_SEED}|{code}|{i}".encode()).digest()
        )
        for j, doc in enumerate(ordered):
            splits[doc] = "discovery" if j < len(ordered) // 2 else "holdout"
    frame = data[data.scored].copy()
    frame["fold"] = frame.doc_id.map(splits)
    frame["flag"] = frame.label.isin(["Mixed", "AI"])
    rows = []
    for method in ENGINES:
        cells = frame.loc[frame.translator.eq(method)].groupby(["fold", "original_language"])
        disc = cells.flag.agg(["size", "sum"]).loc["discovery"]
        hold = cells.flag.agg(["size", "sum"]).loc["holdout"]
        ranked = (
            disc.assign(rate=disc["sum"] / disc["size"])
            .sort_index()
            .sort_values("rate", ascending=False, kind="stable")
        )
        ranked["discovery_rank"] = np.arange(1, len(ranked) + 1)
        for code in LANGUAGE_CODES:
            d = ranked.loc[code]
            rank = int(d["discovery_rank"])
            n, f = map(int, hold.loc[code, ["size", "sum"]])
            rest_n, rest_f = map(int, hold.drop(code)[["size", "sum"]].sum())
            p = (
                stats.fisher_exact(
                    [[f, n - f], [rest_f, rest_n - rest_f]], alternative="greater"
                ).pvalue
                if rank <= 2
                else np.nan
            )
            rows.append(
                {
                    "method": method,
                    "language": code,
                    "discovery_rank": rank,
                    "discovery_flag": int(d["sum"]),
                    "discovery_n": int(d["size"]),
                    "discovery_rate": d["rate"],
                    "selected": rank <= 2,
                    "holdout_flag": f,
                    "holdout_n": n,
                    "holdout_rate": f / n,
                    "holdout_other_flag": rest_f,
                    "holdout_other_n": rest_n,
                    "holdout_other_rate": rest_f / rest_n,
                    "holdout_p_greater": p,
                }
            )
    out = pd.DataFrame(rows)
    out.loc[out.selected, "holdout_q_bh"] = bh(out.loc[out.selected, "holdout_p_greater"])
    return out


def plot_rates(summary):
    tab = summary.loc[summary.cohort.eq("common")].set_index(["language", "method"])
    codes = ["All", *LANGUAGE_CODES]
    fig, axes = plt.subplots(1, 2, figsize=(10, 7.2), sharey=True)
    fig.subplots_adjust(left=0.22, bottom=0.13, right=0.96, top=0.84, wspace=0.17)
    y = np.arange(len(codes))
    shapes = ["o", "s", "^", "D"]
    for ax, endpoint, title, maximum in zip(
        axes, ["flag", "ai"], ["Mixed or AI", "AI only"], [0.85, 0.20]
    ):
        for (method, color), off, marker in zip(COLOR.items(), [-0.27, -0.09, 0.09, 0.27], shapes):
            cell = tab.xs(method, level="method").loc[codes]
            point = cell[f"{endpoint}_rate"].to_numpy()
            lo = cell[f"{endpoint}_ci_low"].to_numpy()
            hi = cell[f"{endpoint}_ci_high"].to_numpy()
            ax.errorbar(
                point,
                y + off,
                xerr=[np.maximum(0, point - lo), np.maximum(0, hi - point)],
                fmt=marker,
                color=color,
                markersize=4.4,
                elinewidth=1.3,
                capsize=2,
                clip_on=False,
            )
        ax.set_ylim(len(codes) - 0.5, -0.5)
        ax.axhline(0.49, c="#b9bec3", linewidth=0.8)
        ax.set_xlim(-maximum * 0.02, maximum)
        ax.set_xticks(np.arange(0, maximum + 0.001, 0.2 if endpoint == "flag" else 0.05))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dadde0", linewidth=0.7)
        ax.tick_params(axis="both", length=0, pad=6, labelsize=10)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#9c9c9c")
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=9)
        ax.set_xlabel("Share of scored abstracts", fontsize=10)
    labs = [
        f"{LANGUAGE_NAMES.get(c, 'All languages')}  ({int(tab.loc[(c, 'Native'), 'n_scored'])})"
        for c in codes
    ]
    axes[0].set_yticks(y, labels=labs)
    axes[0].get_yticklabels()[0].set_weight("bold")
    fig.suptitle(
        "Pangram labels on the same abstracts across four conditions",
        fontsize=15,
        fontweight="bold",
        x=0.05,
        y=0.98,
        ha="left",
    )
    handles = [
        Line2D(
            [],
            [],
            color=c,
            marker=s,
            linestyle="",
            label="Native original (untranslated)" if m == "Native" else m,
        )
        for (m, c), s in zip(COLOR.items(), shapes)
    ]
    fig.legend(
        handles=handles, ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0.04, 0.947)
    )
    fig.text(
        0.05,
        0.025,
        "Bars show 95% Wilson intervals. Parentheses give matched document counts. "
        "Horizontal scales differ between panels.",
        fontsize=9,
        color="#454545",
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / "figures" / f"outcome_rates.{ext}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    data = load()
    language = data.loc[data.translator.eq("Native")].set_index("doc_id").original_language
    labels = data.pivot(index="doc_id", columns="translator", values="label").replace("", np.nan)
    summary = rates(data, language, labels)
    for name, table in [
        ("outcome_rates", summary),
        ("paired_tests", paired_tests(labels, language)),
        ("translator_omnibus", omnibus_tests(labels, language)),
        ("language_screen", screen(data, language)),
    ]:
        table.to_csv(OUT / f"{name}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    plot_rates(summary)


if __name__ == "__main__":
    main()
