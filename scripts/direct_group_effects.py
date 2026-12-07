"""Pangram flag rates and paired translator interactions for fixed language groups.

Run from the repository root with python scripts/direct_group_effects.py.
"""

from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from multilangeval.scoring import bh

if __package__:
    from .direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from .direct_paired import COLOR, ENGINES, OUT, load
else:
    from direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from direct_paired import COLOR, ENGINES, OUT, load


DEST = OUT / "follow_up"
WEST = ("fr", "it", "es", "de")
EAST = ("zh-CN", "ja", "ko")
MIDDLE = ("ru", "ar")
EUROPE = WEST + ("ru",)
GROUPS = {
    "Western European": WEST,
    "Russian": ("ru",),
    "Arabic": ("ar",),
    "East Asian": EAST,
    "Russian and Arabic": MIDDLE,
    "European including Russian": EUROPE,
    "Arabic and East Asian": ("ar", *EAST),
    "Russian, Arabic and East Asian": ("ru", "ar", *EAST),
}
GROUP_PAIRS = [
    ("East Asian", "European including Russian"),
    ("Arabic and East Asian", "European including Russian"),
    ("Russian, Arabic and East Asian", "Western European"),
]
GOOGLE, CLAUDE, GPT = ENGINES
NATIVE = "Native original (untranslated)"
MIX = "50:50 mixture of Claude Haiku 5.5 and GPT-6.1 Terra"
METHODS = [GOOGLE, CLAUDE, GPT, MIX]
# Columns are Google Translate, Claude Haiku 5.5, GPT-6.1 Terra respectively.
METHOD_WEIGHTS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0.5, 0.5]])
METHOD_PAIRS = [(2, 0), (2, 1), (1, 0), (3, 0)]
N_BOOT = 9999
SEED = 236401


def language_profiles():
    data = load()
    methods = ["Native", *ENGINES]
    labels = data.pivot(index="doc_id", columns="translator", values="label")[methods]
    labels = labels.loc[labels.isin(["AI", "Mixed", "Human"]).all(axis=1)]
    languages = data.loc[data.translator.eq("Native")].set_index("doc_id").original_language
    flags = labels.isin(["Mixed", "AI"])
    grouped = {
        code: flags.loc[languages.loc[flags.index].eq(code)].to_numpy() for code in LANGUAGE_CODES
    }
    return {code: a[:, 1:] for code, a in grouped.items()}, {
        code: a[:, 0] for code, a in grouped.items()
    }


def bootstrap_profiles(profiles):
    # Sample document triplets within language. Grouping identical triplets gives
    # exactly the same bootstrap distribution as resampling the individual rows.
    rng = np.random.default_rng(SEED)
    boot = {}
    for code, docs in profiles.items():
        patterns, counts = np.unique(docs, axis=0, return_counts=True)
        draws = rng.multinomial(len(docs), counts / len(docs), size=N_BOOT)
        boot[code] = (draws @ patterns) / len(docs)
    return boot


def language_names(codes):
    return " | ".join(LANGUAGE_NAMES[code] for code in codes)


def group_rates(profiles, boot, native_profiles):
    rows = []
    for group, codes in GROUPS.items():
        docs = np.concatenate([profiles[code] for code in codes])
        native = np.concatenate([native_profiles[code] for code in codes])
        rows.append(
            {
                "group": group,
                "source_languages": language_names(codes),
                "method": NATIVE,
                "matched_abstracts": len(native),
                "scored_translations": 0,
                "flagged_translations": 0,
                "pooled_flag_percent": 100 * native.mean(),
                "equal_language_flag_percent": 100
                * np.mean([native_profiles[c].mean() for c in codes]),
                "bootstrap_low_percent": np.nan,
                "bootstrap_high_percent": np.nan,
                "scored_native_originals": len(native),
                "flagged_native_originals": int(native.sum()),
            }
        )
        means = np.stack([profiles[code].mean(axis=0) for code in codes])
        rates = means.mean(axis=0) @ METHOD_WEIGHTS.T
        reps = np.mean([boot[code] for code in codes], axis=0) @ METHOD_WEIGHTS.T
        bounds = np.quantile(reps, [0.025, 0.975], axis=0)
        for j, method in enumerate(METHODS):
            versions = len(docs) * (2 if method == MIX else 1)
            flagged = int(docs[:, 1:].sum() if method == MIX else docs[:, j].sum())
            rows.append(
                {
                    "group": group,
                    "source_languages": language_names(codes),
                    "method": method,
                    "matched_abstracts": len(docs),
                    "scored_translations": versions,
                    "flagged_translations": flagged,
                    "pooled_flag_percent": 100 * flagged / versions,
                    "equal_language_flag_percent": 100 * rates[j],
                    "bootstrap_low_percent": 100 * bounds[0, j],
                    "bootstrap_high_percent": 100 * bounds[1, j],
                    "scored_native_originals": 0,
                    "flagged_native_originals": 0,
                }
            )
    return pd.DataFrame(rows)


def exact_language_permutation(language_means, n_a, observed):
    indices = np.arange(len(language_means))
    extreme = 0
    total = 0
    for selection in combinations(indices, n_a):
        selected = np.zeros(len(indices), dtype=bool)
        selected[list(selection)] = True
        diff = language_means[selected].mean() - language_means[~selected].mean()
        extreme += abs(diff) >= abs(observed) - 1e-12
        total += 1
    return extreme / total, total


def linear_effect(profiles, boot, codes, lang_weights, method_weights):
    # One score per abstract preserves covariance among its translations.
    obs = [profiles[code] @ method_weights for code in codes]
    sizes = np.array([len(x) for x in obs])
    means = np.array([x.mean() for x in obs])
    estimate = lang_weights @ means
    terms = lang_weights**2 * np.array([x.var(ddof=1) for x in obs]) / sizes
    variance = terms.sum()
    # Welch–Satterthwaite approximation for a contrast of independent strata.
    df = variance**2 / np.sum(terms**2 / (sizes - 1))
    se = np.sqrt(variance)
    half_width = t.ppf(0.975, df) * se
    p = 2 * t.sf(abs(estimate) / se, df)
    reps = np.stack([boot[c] @ method_weights for c in codes], axis=1) @ lang_weights
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return means, {
        "difference_pp": 100 * estimate,
        "welch_low_pp": 100 * (estimate - half_width),
        "welch_high_pp": 100 * (estimate + half_width),
        "se_pp": 100 * se,
        "welch_df": df,
        "p_welch": p,
        "bootstrap_low_pp": 100 * lo,
        "bootstrap_high_pp": 100 * hi,
    }


def group_contrasts(profiles, boot):
    contrasts = [
        ("Group difference", name, w) for name, w in zip(METHODS, METHOD_WEIGHTS, strict=True)
    ]
    for i, j in METHOD_PAIRS:
        contrasts.append(
            (
                "Method-by-group difference in differences",
                f"{METHODS[i]} minus {METHODS[j]}",
                METHOD_WEIGHTS[i] - METHOD_WEIGHTS[j],
            )
        )
    rows = []
    for group_a, group_b in GROUP_PAIRS:
        a, b = GROUPS[group_a], GROUPS[group_b]
        codes = a + b
        lang_weights = np.array([1 / len(a)] * len(a) + [-1 / len(b)] * len(b))
        for kind, contrast, method_weights in contrasts:
            means, effect = linear_effect(profiles, boot, codes, lang_weights, method_weights)
            exact_p, assignments = exact_language_permutation(
                means, len(a), effect["difference_pp"] / 100
            )
            rows.append(
                {
                    "group_a": group_a,
                    "group_b": group_b,
                    "type": kind,
                    "method_contrast": contrast,
                    **effect,
                    "language_assignments": assignments,
                    "p_language_permutation": exact_p,
                }
            )
    table = pd.DataFrame(rows)
    table["q_welch_BH24"] = bh(table.p_welch)
    table["q_language_permutation_BH24"] = bh(table.p_language_permutation)
    return table


def group_steps(profiles, boot):
    # The two steps are comparisons of these specific bins. Language distance
    # has not been measured on an interval scale.
    groups = [WEST, MIDDLE, EAST]
    steps = {
        "Russian and Arabic minus Western European": (-1, 1, 0),
        "East Asian minus Russian and Arabic": (0, -1, 1),
        "Second step minus first step": (1, -2, 1),
    }
    rows = []
    for method, method_weights in zip(ENGINES, METHOD_WEIGHTS[:3], strict=True):
        for step, coefficients in steps.items():
            lang_weights = np.concatenate(
                [
                    np.repeat(coefficient / len(group), len(group))
                    for coefficient, group in zip(coefficients, groups, strict=True)
                ]
            )
            _, effect = linear_effect(
                profiles, boot, WEST + MIDDLE + EAST, lang_weights, method_weights
            )
            rows.append({"method": method, "contrast": step, **effect})
    table = pd.DataFrame(rows)
    table["q_welch_BH9"] = bh(table.p_welch)
    return table


def plot_rates(table):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    groups = ["Western European", "Russian", "Arabic", "East Asian"]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.8), sharey=True)
    fig.subplots_adjust(left=0.155, right=0.978, top=0.71, bottom=0.23, wspace=0.20)
    fig.text(0.04, 0.94, "Pangram flags before and after translation", weight="bold", fontsize=16)
    fig.text(
        0.04,
        0.87,
        "Observed share of matched abstracts labelled Mixed or AI by source-language group",
        fontsize=11,
    )
    for j, (method, ax) in enumerate(zip([NATIVE, *ENGINES], axes, strict=True)):
        data = table[table.method.eq(method)].set_index("group").loc[groups]
        rate = data.equal_language_flag_percent.to_numpy()
        pos = np.arange(len(data))
        if method == NATIVE:
            ax.plot(rate, pos, "D", mfc="white", mec=COLOR["Native"], mew=1.6, ms=6, clip_on=False)
            counts, totals = data.flagged_native_originals, data.scored_native_originals
        else:
            ax.plot(rate, pos, "o", color=COLOR[method], markersize=6, clip_on=False)
            counts, totals = data.flagged_translations, data.scored_translations
        for k, (value, flagged, scored) in enumerate(zip(rate, counts, totals, strict=True)):
            digits = 0 if value == 0 else (2 if value < 1 else 1)
            label = f"{value:.{digits}f}% ({flagged}/{scored})"
            left_of_point = value >= 40
            ax.annotate(
                label,
                (value, k),
                (-7 if left_of_point else 7, 0),
                textcoords="offset points",
                ha="right" if left_of_point else "left",
                va="center",
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
            )
        title = "Native original\n(untranslated)" if method == NATIVE else method
        ax.set(title=title, xlim=(-1, 80), ylim=(3.6, -0.6), xticks=np.arange(0, 81, 20))
        ax.set_yticks(
            pos, [f"{name} ({n})" for name, n in zip(groups, data.matched_abstracts, strict=True)]
        )
        ax.tick_params(axis="y", length=0, pad=7, labelleft=(j == 0))
        ax.tick_params(axis="x", length=3, colors="#565e64")
        ax.xaxis.grid(True, color="#d8dddf", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#98a2a4")
    fig.text(
        0.04,
        0.08,
        "Percentages weight each language equally. Parentheses beside each point give the pooled counts of flagged / scored abstracts.",
        fontsize=9,
    )
    for ext in ("png", "pdf"):
        fig.savefig(DEST / f"group_flag_rates.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    profiles, native_profiles = language_profiles()
    boot = bootstrap_profiles(profiles)
    rates = group_rates(profiles, boot, native_profiles)
    rates.to_csv(DEST / "group_flag_rates.csv", index=False)
    group_contrasts(profiles, boot).to_csv(DEST / "group_contrasts.csv", index=False)
    group_steps(profiles, boot).to_csv(DEST / "group_steps.csv", index=False)
    plot_rates(rates)


if __name__ == "__main__":
    main()
