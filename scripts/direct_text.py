"""English wording agreement in the native-to-English experiment. Runs offline.

Run with no arguments to regenerate results from the four study CSVs and
text_publisher_references.csv. To rebuild the latter from original downloads,
also supply --numdam-pages DIR --anlp-zip PATH. The reference file retains
publisher links, exact source locators, hashes and attribution.
"""

import argparse
import hashlib
import itertools
import re
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer

from multilangeval import DATA
from multilangeval.features import TOKEN
from multilangeval.scoring import bh

if __package__:
    from .direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from .direct_method_names import METHOD_NAMES
else:
    from direct_language_order import LANGUAGE_CODES, LANGUAGE_NAMES
    from direct_method_names import METHOD_NAMES

STUDY = DATA / "results" / "direct_translation"
OUT = STUDY / "analysis"
REFERENCES = OUT / "text_publisher_references.csv"
MODELS = {
    METHOD_NAMES["Google"]: "google_translate.csv",
    METHOD_NAMES["Haiku"]: "claude-haiku-5.5_translation.csv",
    METHOD_NAMES["Terra"]: "gpt-6.1-terra_translation.csv",
}
SEED = 236
N_BOOT = 4000


def display_order(frame):
    return frame.sort_values(
        "original_language",
        key=lambda s: pd.Categorical(s, ("All", *LANGUAGE_CODES), ordered=True),
        kind="stable",
    )


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tex_argument(body, name):
    start = re.search(r"\\" + name + r"\s*\{", body).end()
    depth = 1
    for i in range(start, len(body)):
        if body[i - 1] == "\\":
            continue
        if body[i] == "{":
            depth += 1
        elif body[i] == "}":
            depth -= 1
        if depth == 0:
            return body[start:i]
    raise ValueError(f"Unclosed argument for {name}")


def numdam_text(element):
    # Mirror the original corpus's rendering of publisher-supplied inline math.
    for formula in element.select("span.mathjax-formula"):
        formula.replace_with(formula["data-tex"])
    assert element.find("math") is None
    paragraphs = []
    for child in element.find_all(recursive=False):
        if child.name == "p":
            paragraphs.append(child.get_text().strip())
        elif child.name in {"ul", "ol"}:
            paragraphs.extend(
                item.get_text().strip() for item in child.find_all("li", recursive=False)
            )
        else:
            raise ValueError(f"Unrecognized abstract element {child.name}")
    return "\n\n".join(part for part in paragraphs if part)


def extract_references(pages, archive, baseline):
    from bs4 import BeautifulSoup

    provenance = pd.read_csv(DATA / "corpus" / "human_sources.csv", keep_default_na=False)
    refs = []
    archive_digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as zipped:
        for r in provenance.itertuples():
            original = baseline.loc[r.doc_id]
            lang = original.original_language
            if lang == "fr" and r.text_source_url.startswith("https://www.numdam.org/item/"):
                slug = r.text_source_url.rstrip("/").split("/")[-1]
                page = (pages / (slug + ".html")).read_bytes()
                html = BeautifulSoup(page, "html.parser")
                en = html.select_one('#abstract-en[lang="en"]')
                if en is None:
                    continue
                assert numdam_text(html.select_one('#abstract-fr[lang="fr"]')) == original.text
                text = numdam_text(en)
                locator = "#abstract-en"
                digest = hashlib.sha256(page).hexdigest()
            elif lang == "ja" and "ANLP journal LaTeX corpus" in r.notes:
                assert archive_digest in r.notes
                member = re.search(r"ZIP member (\S+\.tex) \(SHA-256 ([a-f0-9]{64})\)", r.notes)
                raw = zipped.read(member[1])
                digest = hashlib.sha256(raw).hexdigest()
                assert digest == member[2]
                tex = tex_argument(raw.decode("utf-8"), "eabstract").replace(r"\%", "%")
                tex = re.sub(r"\{\\it\s+([^{}]+)\}", r"\1", tex).replace(r"\linebreak", " ")
                assert not re.search(r"[\\{}\x00]", tex)
                text = " ".join(tex.split())
                locator = member[1] + " :: eabstract"
            else:
                continue
            assert sha(original.text) == r.text_sha256 and len(text.split()) >= 25
            refs.append(
                {
                    "doc_id": r.doc_id,
                    "original_language": lang,
                    "year": original["year"],
                    "authors": r.authors,
                    "article_url": r.article_url,
                    "source_url": r.text_source_url,
                    "source_locator": locator,
                    "source_unit_sha256": digest,
                    "license": r.license,
                    "license_url": r.license_url,
                    "rights_source_url": r.rights_source_url,
                    "native_sha256": r.text_sha256,
                    "reference_sha256": sha(text),
                    "english_reference": text,
                }
            )
    display_order(pd.DataFrame(refs)).to_csv(REFERENCES, index=False)


def load():
    base = pd.read_csv(STUDY / "native_baseline.csv", keep_default_na=False).set_index("doc_id")
    assert base.index.is_unique
    corpus_years = {}
    for file in (DATA / "corpus").glob("human_*.jsonl"):
        c = pd.read_json(file, lines=True)
        corpus_years.update(dict(zip(c["doc_id"], c["year"])))
    base["year"] = base.index.map(corpus_years)
    frames = []
    for name, filename in MODELS.items():
        frame = pd.read_csv(STUDY / filename, keep_default_na=False).set_index("doc_id")
        assert frame.index.is_unique and set(frame.index) == set(base.index)
        assert frame.original_language.equals(base.original_language.reindex(frame.index))
        assert frame["target_language"].eq("en").all()
        frame["method"] = name
        frames.append(frame[frame.text.str.strip().ne("")].reset_index())
    return base, pd.concat(frames, ignore_index=True)


def bootstrap_ci(values, languages, rng):
    """Bootstrap source documents inside each language; preserve language weights."""
    vals = np.asarray(values, dtype=float)
    lang = np.asarray(languages)
    totals = np.zeros(N_BOOT)
    for code in sorted(set(lang)):
        group = vals[lang == code]
        totals += rng.choice(group, size=(N_BOOT, len(group)), replace=True).sum(axis=1)
    return np.quantile(totals / len(vals), [0.025, 0.975])


def summarize(df, columns, rng):
    df = df[df[columns].notna().all(axis=1)]
    results = []
    for lang, group in [("All", df), *df.groupby("original_language", sort=True)]:
        for column in columns:
            x = group[column]
            lo, hi = bootstrap_ci(x, group.original_language, rng)
            results.append(
                {
                    "original_language": lang,
                    "comparison": column,
                    "n": len(group),
                    "mean_cosine": x.mean(),
                    "median_cosine": x.median(),
                    "q25": x.quantile(0.25),
                    "q75": x.quantile(0.75),
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return pd.DataFrame(results)


def row_cosines(matrix, left, right, which):
    a = left[which].astype(int).to_numpy()
    b = right[which].astype(int).to_numpy()
    return np.asarray(matrix[a].multiply(matrix[b]).sum(axis=1)).ravel().clip(0, 1)


def lexical_tables(base, translations):
    refs = pd.read_csv(REFERENCES, keep_default_na=False).set_index("doc_id")
    assert refs.index.is_unique and refs.index.isin(base.index).all()
    for doc_id, r in refs.iterrows():
        assert sha(base.at[doc_id, "text"]) == r.native_sha256
        assert sha(r.english_reference) == r.reference_sha256
    all_text = [*translations.text, *refs.english_reference]
    vectorizer = TfidfVectorizer(lowercase=True, sublinear_tf=True, token_pattern=TOKEN)
    matrix = vectorizer.fit_transform(all_text)
    translations = translations.assign(row=np.arange(len(translations)))
    rows = translations.pivot(index="doc_id", columns="method", values="row").reindex(
        index=base.index
    )
    rows["Published"] = pd.Series(np.arange(len(refs)) + len(translations), index=refs.index)
    scores = base[["original_language"]].copy()
    pairs = {}
    against_ref = {}
    for a, b in itertools.combinations(MODELS, 2):
        key = f"{a}–{b}"
        which = rows[[a, b]].notna().all(axis=1)
        scores.loc[which, key] = row_cosines(matrix, rows[a], rows[b], which)
        pairs[key] = (a, b)
    for model in MODELS:
        key = f"{model}–Published"
        which = rows[[model, "Published"]].notna().all(axis=1)
        scores.loc[which, key] = row_cosines(matrix, rows[model], rows.Published, which)
        against_ref[key] = model
    display_order(scores).to_csv(OUT / "text_document_cosines.csv")
    rng = np.random.default_rng(SEED)
    pairs_summary = summarize(scores, list(pairs), rng)
    ref_summary = summarize(scores, list(against_ref), rng)
    display_order(pd.concat([pairs_summary, ref_summary])).to_csv(
        OUT / "text_cosine_summary.csv", index=False
    )

    # Unit of inference is a source document, even when three translations are available.
    published = scores.dropna(subset=list(against_ref)).copy()
    comparisons = []
    for lang, group in [("All", published), *published.groupby("original_language", sort=True)]:
        for a, b in pairs.values():
            delta = group[f"{a}–Published"] - group[f"{b}–Published"]
            tighter = int((delta > 1e-12).sum())
            looser = int((delta < -1e-12).sum())
            lo, hi = bootstrap_ci(delta, group.original_language, rng)
            comparisons.append(
                {
                    "original_language": lang,
                    "first": a,
                    "second": b,
                    "n": len(delta),
                    "first_closer": tighter,
                    "second_closer": looser,
                    "ties": len(delta) - tighter - looser,
                    "mean_delta": delta.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                    "sign_p": binomtest(tighter, tighter + looser).pvalue
                    if tighter + looser
                    else 1.0,
                }
            )
    contrast = pd.DataFrame(comparisons)
    contrast["sign_q_bh"] = bh(contrast.sign_p)
    display_order(contrast).to_csv(OUT / "text_reference_contrasts.csv", index=False)

    labels = translations[translations.status.eq("scored")].pivot(
        index="doc_id", columns="method", values="label"
    )
    flags = labels.reindex(published.index)
    deltas = []
    for i, row in flags[flags.notna().all(axis=1)].iterrows():
        flagged = row.ne("Human")
        if flagged.any() and (~flagged).any():
            vals = pd.Series({m: published.at[i, f"{m}–Published"] for m in MODELS})
            deltas.append(
                {
                    "doc_id": i,
                    "original_language": published.at[i, "original_language"],
                    "delta": vals[flagged].mean() - vals[~flagged].mean(),
                }
            )
    diffs = pd.DataFrame(deltas)
    assoc = []
    for lang, group in [("All", diffs), *diffs.groupby("original_language", sort=True)]:
        lo, hi = bootstrap_ci(group.delta, group.original_language, rng)
        above = int(group.delta.gt(1e-12).sum())
        below = int(group.delta.lt(-1e-12).sum())
        assoc.append(
            {
                "original_language": lang,
                "n_discordant_docs": len(group),
                "positive": above,
                "negative": below,
                "mean_flagged_minus_human_cosine": group.delta.mean(),
                "ci_low": lo,
                "ci_high": hi,
                "sign_p": binomtest(above, above + below).pvalue if above + below else 1.0,
            }
        )
    assoc = pd.DataFrame(assoc)
    assoc["sign_q_bh"] = bh(assoc.sign_p)
    display_order(assoc).to_csv(OUT / "text_reference_flag_association.csv", index=False)
    figure(pairs_summary, ref_summary)


def figure(pairs, references):
    all_pairs = pairs[pairs.original_language.eq("All")]
    pair_names = all_pairs.comparison.tolist()
    rows = [*LANGUAGE_CODES, "All"]
    grid = pairs.pivot(index="original_language", columns="comparison", values="mean_cosine").loc[
        rows, pair_names
    ]
    fig, (ax, bx) = plt.subplots(
        ncols=2, figsize=(12.0, 5.2), gridspec_kw={"width_ratios": [1.05, 1]}
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.83, bottom=0.14, wspace=0.38)
    ax.imshow(grid, cmap="Blues", vmin=0.30, vmax=1.0, aspect="auto", interpolation="nearest")
    for i in range(len(rows)):
        for j in range(len(pair_names)):
            val = grid.iat[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white" if val > 0.67 else "#152d46",
                weight="bold" if i == len(rows) - 1 else "normal",
            )
    ax.set_yticks(range(len(rows)), [LANGUAGE_NAMES.get(code, "All") for code in rows])
    ax.set_xticks(range(len(pair_names)), [n.replace("–", "\n") for n in pair_names])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.axhline(len(rows) - 1.5, color="white", linewidth=2)
    ax.text(
        0,
        1.145,
        "A   Agreement between translators",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        weight="bold",
    )
    for s in ax.spines.values():
        s.set_visible(False)
    colors = {
        METHOD_NAMES["Google"]: "#007e74",
        METHOD_NAMES["Haiku"]: "#a75012",
        METHOD_NAMES["Terra"]: "#5c4392",
    }
    reference_languages = set(references.original_language)
    langs = [code for code in LANGUAGE_CODES if code in reference_languages]
    centers = np.arange(len(langs))[::-1].astype(float)
    for model, offset in zip(MODELS, [0.20, 0.0, -0.20]):
        for i, lang in enumerate(langs):
            r = references[
                (references.original_language == lang)
                & (references.comparison == model + "–Published")
            ].iloc[0]
            bx.errorbar(
                r.mean_cosine,
                centers[i] + offset,
                xerr=[[r.mean_cosine - r.ci_low], [r.ci_high - r.mean_cosine]],
                fmt="o",
                markersize=7,
                capsize=3,
                linewidth=2,
                color=colors[model],
                label=model if i == 0 else None,
            )
    bx.set_yticks(
        centers,
        [
            f"{LANGUAGE_NAMES[l]}\n(n = {references.loc[references.original_language.eq(l), 'n'].iloc[0]})"
            for l in langs
        ],
    )
    bx.set_ylim(-0.55, len(langs) - 0.45)
    low = np.floor(10 * references.ci_low.min()) / 10
    high = np.ceil(10 * references.ci_high.max()) / 10
    bx.set_xlim(low - 0.01, high + 0.01)
    for s in ["top", "right", "left"]:
        bx.spines[s].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="x", alpha=0.22)
    bx.set_axisbelow(True)
    bx.set_xlabel("Mean cosine similarity")
    bx.text(
        0,
        1.145,
        "B   Agreement with published English",
        transform=bx.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        weight="bold",
    )
    bx.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        handletextpad=0.2,
        columnspacing=0.6,
        fontsize=9,
    )
    fig.text(
        0.1,
        0.035,
        "Each comparison uses the same source abstract. Intervals in panel B are 95% document-bootstrap intervals.",
        fontsize=9,
        color="#415464",
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"text_lexical_agreement.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numdam-pages", type=Path)
    parser.add_argument("--anlp-zip", type=Path)
    args = parser.parse_args()
    if bool(args.numdam_pages) != bool(args.anlp_zip):
        parser.error("supply both reference-source paths")
    base, translations = load()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    if args.numdam_pages:
        extract_references(args.numdam_pages, args.anlp_zip, base)
    lexical_tables(base, translations)


if __name__ == "__main__":
    main()
