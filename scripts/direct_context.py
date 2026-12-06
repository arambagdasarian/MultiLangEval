"""Length, missing-outcome and news-screen comparisons for the direct study.

Run with python scripts/direct_context.py. All inputs are existing results.
"""

import csv
import hashlib
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from multilangeval import DATA
from multilangeval.scoring import bh

if __package__:
    from .direct_language_order import LANGUAGE_CODES
    from .direct_method_names import METHOD_NAMES
    from .direct_paired import ENGINES, FILES, OUT, load
else:
    from direct_language_order import LANGUAGE_CODES
    from direct_method_names import METHOD_NAMES
    from direct_paired import ENGINES, FILES, OUT, load


def length_summary(data, common):
    tables = []
    for name, cohort in [("available", data[data.scored]), ("common", common)]:
        summary = (
            cohort.groupby(["original_language", "translator"])
            .agg(
                n=("doc_id", "size"),
                native_words_min=("original_n_words", "min"),
                native_words_q25=("original_n_words", lambda v: v.quantile(0.25)),
                native_words_median=("original_n_words", "median"),
                native_words_q75=("original_n_words", lambda v: v.quantile(0.75)),
                native_words_max=("original_n_words", "max"),
                native_under50=("original_n_words", lambda v: v.lt(50).sum()),
                native_50_to_149=("original_n_words", lambda v: v.between(50, 149).sum()),
                native_ge150=("original_n_words", lambda v: v.ge(150).sum()),
                scored_text_words_median=("n_words", "median"),
                scored_text_words_q25=("n_words", lambda v: v.quantile(0.25)),
                scored_text_words_q75=("n_words", lambda v: v.quantile(0.75)),
            )
            .reset_index()
            .sort_values(
                "original_language",
                key=lambda col: pd.Categorical(col, categories=LANGUAGE_CODES, ordered=True),
                kind="stable",
            )
        )
        summary.insert(0, "cohort", name)
        tables.append(summary)
    return pd.concat(tables, ignore_index=True)


def russian_length(data, common):
    ru_original = data[data.original_language.eq("ru") & data.translator.eq("Native")]
    cutoff = ru_original.original_n_words.median()
    subset = common[common.original_language.eq("ru")]
    rows = []
    for method in ENGINES:
        cell = subset[subset.translator.eq(method)]
        short = cell[cell.original_n_words.le(cutoff)]
        long = cell[cell.original_n_words.gt(cutoff)]
        short_f = int(short.flagged.sum())
        long_f = int(long.flagged.sum())
        table = [[short_f, len(short) - short_f], [long_f, len(long) - long_f]]
        fisher = stats.fisher_exact(table, alternative="two-sided")
        rows.append(
            {
                "method": method,
                "median_cutoff_all_native_ru": cutoff,
                "short_n_le_cutoff": len(short),
                "short_flagged": short_f,
                "short_rate": short_f / len(short),
                "long_n_gt_cutoff": len(long),
                "long_flagged": long_f,
                "long_rate": long_f / len(long),
                "short_minus_long": short_f / len(short) - long_f / len(long),
                "p_fisher_two_sided": fisher.pvalue,
            }
        )
    result = pd.DataFrame(rows)
    result["q_bh"] = bh(result.p_fisher_two_sided)
    return result


def missing_bounds(data):
    rows = []
    for method in FILES:
        attempt = data[data.translator.eq(method)]
        scored = attempt[attempt.scored]
        missing = len(attempt) - len(scored)
        for name, positive in [("flag", {"AI", "Mixed"}), ("ai_only", {"AI"})]:
            count = int(scored.label.isin(positive).sum())
            rows.append(
                {
                    "method": method,
                    "outcome": name,
                    "planned_n": len(attempt),
                    "scored": len(scored),
                    "missing": missing,
                    "events": count,
                    "available_rate": count / len(scored),
                    "minimum_rate": count / len(attempt),
                    "maximum_rate": (count + missing) / len(attempt),
                }
            )
    return pd.DataFrame(rows)


def screen_comparison(data):
    google = data[data.translator.eq(METHOD_NAMES["Google"]) & data.scored]
    direct = google.groupby("original_language").agg(
        direct_n=("doc_id", "size"), direct_flagged=("flagged", "sum")
    )
    screen = pd.read_csv(DATA / "results" / "screen_stage2_summary.csv").set_index("code")
    combined = direct.join(
        screen[["language", "n", "flagged"]].rename(
            columns={"n": "screen_n", "flagged": "screen_flagged"}
        ),
        how="inner",
    )
    combined.index.name = "language_code"
    combined = combined.reset_index()
    combined["direct_rate"] = combined.direct_flagged / combined.direct_n
    combined["screen_rate"] = combined.screen_flagged / combined.screen_n
    # Center twice the midranks to get integer scores, so ties in the exact tail
    # are counted without floating-point tolerances. Use all code permutations.
    n = len(combined)
    a = np.rint(2 * stats.rankdata(combined.direct_rate) - (n + 1)).astype(int)
    b = np.rint(2 * stats.rankdata(combined.screen_rate) - (n + 1)).astype(int)
    observed = int(a @ b)
    extremes = total = 0
    for perm in itertools.permutations(b):
        extremes += abs(int(a @ perm)) >= abs(observed)
        total += 1
    rho = observed / (np.linalg.norm(a) * np.linalg.norm(b))
    rank_summary = pd.DataFrame(
        [
            {
                "shared_languages": n,
                "spearman_rho": rho,
                "permutations": total,
                "at_least_as_extreme": extremes,
                "p_two_sided_language_exchangeability": extremes / total,
            }
        ]
    )
    combined = combined.sort_values(
        "language_code",
        key=lambda col: pd.Categorical(col, categories=LANGUAGE_CODES, ordered=True),
        kind="stable",
    )
    return combined, rank_summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    data["flagged"] = data.label.isin(["Mixed", "AI"])
    common_ids = data.pivot(index="doc_id", columns="translator", values="scored").all(axis=1)
    common = data[data.doc_id.isin(common_ids.index[common_ids])]
    compare, ranks = screen_comparison(data)
    for name, table in [
        ("input_manifest", input_manifest()),
        ("native_length_summary", length_summary(data, common)),
        ("russian_length_test", russian_length(data, common)),
        ("missing_outcome_bounds", missing_bounds(data)),
        ("cross_study_screen", compare),
        ("cross_study_ranks", ranks),
    ]:
        table.to_csv(OUT / f"{name}.csv", index=False)


def input_manifest():
    paths = [OUT.parent / file for file in FILES.values()]
    paths.extend(
        [
            DATA / "corpus/human_en.jsonl",
            DATA / "corpus/ai.jsonl",
            DATA / "results/screen_stage2_summary.csv",
            DATA / "corpus/human_sources.csv",
        ]
    )
    files = []
    for path in paths:
        raw = path.read_bytes()
        with path.open(encoding="utf-8-sig", newline="") as f:
            count = (
                sum(1 for _ in csv.DictReader(f))
                if path.suffix == ".csv"
                else sum(1 for line in f if line.strip())
            )
        files.append(
            {
                "file": path.relative_to(DATA.parent).as_posix(),
                "records": count,
                "sha256_working_bytes": hashlib.sha256(raw).hexdigest(),
                "sha256_lf_normalized": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
            }
        )
    return pd.DataFrame(files)


if __name__ == "__main__":
    main()
