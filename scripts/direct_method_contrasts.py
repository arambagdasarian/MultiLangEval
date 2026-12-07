"""Paired translator contrasts on the abstracts scored in every condition.

The 50:50 contrast gives each paper one value, (Claude + GPT)/2 - Google.
Intervals are pointwise. Large-sample inference pools within-language
variances at the observed sample weights, keeping the paired versions together.
"""

import numpy as np
import pandas as pd
from scipy import stats

from multilangeval.scoring import bh

if __package__:
    from .direct_paired import ENGINES, LANGUAGE_CODES, LANGUAGE_NAMES, OUT, load
else:
    from direct_paired import ENGINES, LANGUAGE_CODES, LANGUAGE_NAMES, OUT, load

GOOGLE, CLAUDE, GPT = ENGINES
MIX = f"50:50 {CLAUDE} and {GPT}"
ENDPOINTS = {"Mixed or AI": ("Mixed", "AI"), "AI only": ("AI",)}


def paired_mean_test(difference, language):
    """Welch-Satterthwaite inference with independent papers in fixed strata."""
    n = len(difference)
    by_language = difference.groupby(language).agg(["size", "var"])
    components = by_language["size"] * by_language["var"] / n**2
    variance = components.sum()
    df = variance**2 / (components**2 / (by_language["size"] - 1)).sum()
    se = np.sqrt(variance)
    radius = stats.t.ppf(0.975, df) * se
    mean = difference.mean()
    return mean - radius, mean + radius, 2 * stats.t.sf(abs(mean) / se, df)


def sparse_bounds(difference, language):
    """Conservative bound because |E[D]| <= Pr(D != 0) in each stratum.

    Bonferroni simultaneous upper Clopper-Pearson limits cover all fixed
    language strata before weighting them by their observed sample sizes.
    """
    strata = difference.ne(0).groupby(language).agg(["size", "sum"])
    upper = 0.0
    for row in strata.itertuples():
        limit = (
            stats.binomtest(row.sum, row.size, alternative="less")
            .proportion_ci(1 - 0.05 / len(strata), method="exact")
            .high
        )
        upper += row.size * limit / len(difference)
    return -upper, upper


def sparse_mix_p(difference):
    """Valid conditional bound on a two-sided, single-language weak-null test.

    Given a nonzero D, |D| is 1/2 or 1. Under E[D]=0 the chance of a
    positive sign lies between 1/3 and 2/3. Take the worst-case binomial tail
    separately in each direction and Bonferroni-adjust for the two directions.
    """
    m = int(difference.ne(0).sum())
    positive = int(difference.gt(0).sum())
    if not m:
        return 1.0
    upper = stats.binom.sf(positive - 1, m, 2 / 3)
    lower = stats.binom.cdf(positive, m, 1 / 3)
    return min(1.0, 2 * min(upper, lower))


def comparisons(indicators, languages, language_name, endpoint):
    rates = indicators.assign(**{MIX: (indicators[CLAUDE] + indicators[GPT]) / 2})
    for left, right in [(GPT, GOOGLE), (CLAUDE, GOOGLE), (GPT, CLAUDE), (MIX, GOOGLE)]:
        d = rates[left] - rates[right]
        n_plus, n_minus = int(d.gt(0).sum()), int(d.lt(0).sum())
        discordant = n_plus + n_minus
        sparse = discordant < 10
        if sparse:
            low, high = sparse_bounds(d, languages)
            interval = "Conservative bound on the probability of any paired difference"
        else:
            low, high, paired_p = paired_mean_test(d, languages)
            interval = "Paired t, language-stratified"
        if left != MIX:
            p = stats.binomtest(n_plus, discordant).pvalue if discordant else 1.0
            test = "Exact two-sided McNemar"
        elif sparse and languages.nunique() == 1:
            p = sparse_mix_p(d)
            test = "Conservative two-sided binomial sign bound for the mean"
        elif sparse:
            # With too few discordant papers for pooled weak-null t inference,
            # decline rejection; a language-specific sign bound does not allow
            # cancellation of true effects across strata.
            p = 1.0
            test = "Insufficient pooled discordances for a mean test"
        else:
            p = paired_p
            test = "Two-sided paired t, language-stratified"
        yield {
            "language": language_name,
            "endpoint": endpoint,
            "left_method": left,
            "right_method": right,
            "n_papers": len(d),
            "left_rate_pct": 100 * rates[left].mean(),
            "right_rate_pct": 100 * rates[right].mean(),
            "left_minus_right_pp": 100 * d.mean(),
            "ci95_low_pp": 100 * low,
            "ci95_high_pp": 100 * high,
            "papers_left_higher": n_plus,
            "papers_right_higher": n_minus,
            "papers_tied": len(d) - discordant,
            "interval_method": interval,
            "p_method": test,
            "p_two_sided": p,
        }


def main():
    data = load()
    labels = (
        data.pivot(index=["original_language", "doc_id"], columns="translator", values="label")
        .replace("", np.nan)
        .dropna()
    )
    languages = labels.index.get_level_values("original_language")
    rows = []
    for endpoint, outcomes in ENDPOINTS.items():
        rates = labels[ENGINES].isin(outcomes).astype(int)
        for code in [*LANGUAGE_CODES, "All"]:
            selected = np.ones(len(labels), dtype=bool) if code == "All" else languages == code
            rows.extend(
                comparisons(
                    rates.loc[selected],
                    languages[selected],
                    LANGUAGE_NAMES.get(code, "All"),
                    endpoint,
                )
            )
    results = pd.DataFrame(rows)
    results["q_bh_endpoint"] = results.groupby("endpoint")["p_two_sided"].transform(bh)
    destination = OUT / "follow_up"
    destination.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination / "method_conditional_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
