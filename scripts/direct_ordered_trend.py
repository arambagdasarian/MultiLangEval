"""Ordered source-language trends for the direct-translation study.

Run from the repository root with python scripts/direct_ordered_trend.py.
The unit of resampling is an abstract. Each language has equal weight.
"""

from fractions import Fraction
from itertools import permutations
from math import factorial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy import stats

from multilangeval.scoring import bh

if __package__:
    from .direct_language_order import LANGUAGE_CODES, LANGUAGE_ORDER
    from .direct_paired import COLOR, ENGINES, OUT, load
else:
    from direct_language_order import LANGUAGE_CODES, LANGUAGE_ORDER
    from direct_paired import COLOR, ENGINES, OUT, load

DEST = OUT / "follow_up"
GOOGLE, CLAUDE, GPT = ENGINES
MIXTURE = f"50:50 mixture of {CLAUDE} and {GPT}"
PROFILES = [
    ("method", GOOGLE, (1, 0, 0)),
    ("method", CLAUDE, (0, 1, 0)),
    ("method", GPT, (0, 0, 1)),
    ("method", MIXTURE, (0, 0.5, 0.5)),
    ("method difference", f"{GPT} minus {GOOGLE}", (-1, 0, 1)),
    ("method difference", f"{GPT} minus {CLAUDE}", (0, -1, 1)),
    ("method difference", f"{CLAUDE} minus {GOOGLE}", (-1, 1, 0)),
    ("method difference", f"{MIXTURE} minus {GOOGLE}", (-1, 0.5, 0.5)),
]


def matched_flags(methods=ENGINES):
    data = load()
    languages = data[data.translator.eq("Native")].set_index("doc_id").original_language
    labels = data.pivot(index="doc_id", columns="translator", values="label")
    complete = labels.loc[labels.ne("").all(axis=1), methods]
    flags = complete.isin(["Mixed", "AI"])
    return [
        flags.loc[languages.loc[flags.index].eq(code)].to_numpy(dtype=float)
        for code in LANGUAGE_CODES
    ]


def trend_tests(strata):
    language_rates = np.array([flags.mean(axis=0) for flags in strata])
    sizes = np.array([len(flags) for flags in strata])
    # The slope of the regression on the nine equally spaced ranks is a known
    # linear combination of the nine equally weighted language means.
    ranks = np.arange(1, len(strata) + 1)
    centered_rank = ranks - ranks.mean()
    slope_weights = centered_rank / np.sum(centered_rank**2)
    # Integer scores permit exact counting even with tied language-level rates.
    permuted = np.fromiter(
        (i for perm in permutations(centered_rank.astype(int)) for i in perm),
        dtype=np.int16,
        count=factorial(len(strata)) * len(strata),
    ).reshape(-1, len(strata))
    rows = []
    for family, name, contrast in PROFILES:
        language_scores = language_rates @ contrast
        paper_scores = [flags @ contrast for flags in strata]
        variances = np.array([np.var(x, ddof=1) for x in paper_scores])
        # Pairing is retained by forming the method contrast on each paper,
        # before estimating its stratum-specific variance.
        components = slope_weights**2 * variances / sizes
        slope = slope_weights @ language_scores
        variance = components.sum()
        se = np.sqrt(variance)
        df = variance**2 / np.sum(components**2 / (sizes - 1))
        margin = se * stats.t.ppf(0.975, df)

        # Compute ranks from integer counts and true sample denominators.
        # Equal rational rates from different languages should receive tied ranks.
        twice_weights = np.asarray(contrast) * 2
        exact_rates = [
            Fraction(int(flags.sum(axis=0) @ twice_weights), 2 * len(flags)) for flags in strata
        ]
        response_ranks = (2 * stats.rankdata(exact_rates)).astype(np.int16)
        response_ranks -= len(strata) + 1
        observed_product = centered_rank @ response_ranks
        rho = observed_product / np.sqrt(np.sum(centered_rank**2) * np.sum(response_ranks**2))
        extreme = np.count_nonzero(np.abs(permuted @ response_ranks) >= abs(observed_product))
        rows.append(
            {
                "family": family,
                "profile": name,
                "slope_pp_per_step": 100 * slope,
                "ci95_low_pp": 100 * (slope - margin),
                "ci95_high_pp": 100 * (slope + margin),
                "se_pp": 100 * se,
                "welch_df": df,
                "p_two_sided": 2 * stats.t.sf(abs(slope / se), df),
                "spearman_rho": rho,
                "extreme_language_orders": extreme,
                "total_language_orders": len(permuted),
                "p_exact_order_two_sided": extreme / len(permuted),
            }
        )
    result = pd.DataFrame(rows)
    for p, q in [("p_two_sided", "q_bh"), ("p_exact_order_two_sided", "q_exact_order_bh")]:
        result[q] = result.groupby("family")[p].transform(bh)
    return result


def interaction_statistic(means):
    # Remove both additive main effects. Every language and translator gets
    # the same weight. Only between-language variation in method gaps remains.
    residual = means - means.mean(axis=-1, keepdims=True)
    residual -= residual.mean(axis=-2, keepdims=True)
    return np.sum(residual**2, axis=(-2, -1))


def categorical_interaction(strata, draws=49999, seed=236):
    means = np.array([flags.mean(axis=0) for flags in strata])
    observed = interaction_statistic(means)
    rng = np.random.default_rng(seed)
    errors = np.empty((draws, len(strata), len(ENGINES)))
    for j, flags in enumerate(strata):
        # The entire flag triplet receives the same +/-1 multiplier. Collapsing
        # identical triplets to a binomial count is exactly the same simulation.
        n = len(flags)
        triplets, counts = np.unique(flags, axis=0, return_counts=True)
        signed_counts = 2 * rng.binomial(counts, 0.5, size=(draws, len(counts))) - counts
        errors[:, j, :] = signed_counts @ (triplets - means[j]) / np.sqrt(n * (n - 1))
    extreme = np.count_nonzero(interaction_statistic(errors) >= observed)
    return pd.DataFrame(
        [
            {
                "endpoint": "Mixed or AI",
                "matched_documents": sum(map(len, strata)),
                "languages": len(strata),
                "translators": len(ENGINES),
                "sum_squared_interaction_residuals": observed,
                "rms_interaction_residual_pp": 100 * np.sqrt(observed / means.size),
                "wild_draws": draws,
                "extreme_draws": extreme,
                "seed": seed,
                "p_multiplier": (extreme + 1) / (draws + 1),
            }
        ]
    )


def plot(strata, trends, native_flags):
    means = np.array([flags.mean(axis=0) for flags in strata])
    n_papers = sum(map(len, strata))
    fig, ax = plt.subplots(figsize=(10, 5.25))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.81, bottom=0.255)
    fig.text(
        0.09,
        0.935,
        "Pangram flag rates across the proposed language order",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.09,
        0.88,
        f"Mixed or AI verdicts on the same {n_papers} human-origin abstracts",
        fontsize=11,
        color="#3b4649",
    )
    for i, (name, marker) in enumerate(zip(ENGINES, ("o", "s", "D"), strict=True)):
        slope = trends.loc[trends.profile.eq(name), "slope_pp_per_step"].item()
        ax.plot(
            LANGUAGE_ORDER,
            means[:, i],
            color=COLOR[name],
            marker=marker,
            markersize=6,
            linewidth=1.65,
            label=f"{name}  ({slope:+.1f} pp/step)",
        )
    native_count = int(sum(flags.sum() for flags in native_flags))
    ax.plot(
        LANGUAGE_ORDER,
        [flags.mean() for flags in native_flags],
        color=COLOR["Native"],
        linestyle="--",
        linewidth=1.2,
        marker="o",
        markerfacecolor="none",
        markersize=10,
        markeredgewidth=1.25,
        label=f"Native original (untranslated)  ({native_count}/{n_papers} flagged)",
        zorder=4,
    )
    ax.set_ylabel("Share flagged")
    ax.set_ylim(-0.03, 0.80)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", frameon=False)
    fig.text(
        0.09,
        0.11,
        "Points show observed rates. Slopes give the fitted change in percentage "
        "points per step, weighting each language equally.",
        fontsize=9.1,
    )
    fig.text(
        0.09,
        0.064,
        "Steps follow the study’s proposed ordering of the nine source languages.",
        fontsize=9.1,
    )
    with plt.rc_context({"pdf.fonttype": 42}):
        for ext in ("png", "pdf"):
            fig.savefig(DEST / f"trend_language_order.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    matched = matched_flags(["Native", *ENGINES])
    native_flags = [flags[:, 0] for flags in matched]
    strata = [flags[:, 1:] for flags in matched]
    trends = trend_tests(strata)
    trends.to_csv(DEST / "trend_slopes.csv", index=False)
    categorical_interaction(strata).to_csv(DEST / "trend_interaction.csv", index=False)
    plot(strata, trends, native_flags)


if __name__ == "__main__":
    main()
