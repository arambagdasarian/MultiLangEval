"""Sensitivity of source-language trends and East Asian–European contrasts."""

import numpy as np
import pandas as pd

if __package__:
    from .direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from .direct_paired import ENGINES, OUT, load
else:
    from direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from direct_paired import ENGINES, OUT, load


def language_weights(estimand, keep):
    """Keep the original ordinal positions when dropping a language."""
    if estimand == "Slope per rank":
        rank = np.arange(1, len(keep) + 1)
        centered = np.where(keep, rank - rank[keep].mean(), 0.0)
        return centered / (centered @ centered)
    european = keep & np.isin(LANGUAGE_CODES, ["fr", "it", "es", "de", "ru"])
    east_asian = keep & np.isin(LANGUAGE_CODES, ["zh-CN", "ja", "ko"])
    return east_asian / east_asian.sum() - european / european.sum()


def main():
    data = load()
    wide = data.pivot(index=["original_language", "doc_id"], columns="translator", values="label")
    wide = wide.replace("", np.nan)
    complete = wide.notna().all(axis=1)
    english = wide[ENGINES]
    language = "original_language"
    total = english.groupby(level=language).size().loc[list(LANGUAGE_CODES)]
    missing = english.isna().groupby(level=language).sum().loc[list(LANGUAGE_CODES)]
    google, claude, gpt = ENGINES
    mixture = f"50:50 mixture of {claude} and {gpt}"
    contrasts = {
        google: [1, 0, 0],
        claude: [0, 1, 0],
        gpt: [0, 0, 1],
        mixture: [0, 0.5, 0.5],
        f"{mixture} minus {google}": [-1, 0.5, 0.5],
        f"{gpt} minus {google}": [-1, 0, 1],
        f"{gpt} minus {claude}": [0, -1, 1],
    }
    keep = np.ones(len(LANGUAGE_CODES), dtype=bool)
    language_indices = np.arange(len(keep))
    rows = []
    for endpoint, labels in [("Mixed or AI", ["Mixed", "AI"]), ("AI only", ["AI"])]:
        yes = english.isin(labels)
        counts = yes.groupby(level=language).sum().loc[list(LANGUAGE_CODES)]
        matched = yes.loc[complete].groupby(level=language).mean().loc[list(LANGUAGE_CODES)]
        lo = counts.div(total, axis="index").to_numpy()
        hi = (counts + missing).div(total, axis="index").to_numpy()
        for estimand in ["Slope per rank", "East Asian minus European"]:
            weights = language_weights(estimand, keep)
            for contrast, methods in contrasts.items():
                c = np.outer(weights, methods)
                observed = np.sum(c * matched.to_numpy())
                lower = np.where(c >= 0, c * lo, c * hi).sum()
                upper = np.where(c >= 0, c * hi, c * lo).sum()
                comparable = (
                    language_indices[weights != 0]
                    if estimand != "Slope per rank"
                    else language_indices
                )
                deleted = np.array(
                    [
                        language_weights(estimand, language_indices != i)
                        @ matched.to_numpy()
                        @ methods
                        for i in comparable
                    ]
                )
                rows.append(
                    {
                        "endpoint": endpoint,
                        "estimand": estimand,
                        "method_or_contrast": contrast,
                        "matched_pp": 100 * observed,
                        "full_cohort_bound_min_pp": 100 * lower,
                        "full_cohort_bound_max_pp": 100 * upper,
                        "leave_one_language_min_pp": 100 * deleted.min(),
                        "language_omitted_at_min": LANGUAGE_NAMES[
                            LANGUAGE_CODES[comparable[deleted.argmin()]]
                        ],
                        "leave_one_language_max_pp": 100 * deleted.max(),
                        "language_omitted_at_max": LANGUAGE_NAMES[
                            LANGUAGE_CODES[comparable[deleted.argmax()]]
                        ],
                    }
                )
    dest = OUT / "follow_up"
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "sensitivity_bounds.csv", index=False)


if __name__ == "__main__":
    main()
