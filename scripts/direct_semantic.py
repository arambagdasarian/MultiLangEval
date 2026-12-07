"""Compare native abstracts to their English translations with a local multilingual encoder.

Use --download once to obtain the public, pinned model files. Only model files are downloaded.
Install onnxruntime==1.22.1 and tokenizers==0.21.4 alongside the project analysis packages.
"""

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from tokenizers import Tokenizer

if __package__:
    from .direct_language_order import LANGUAGE_CODES, LANGUAGE_ORDER
    from .direct_method_names import METHOD_NAMES
else:
    from direct_language_order import LANGUAGE_CODES, LANGUAGE_ORDER
    from direct_method_names import METHOD_NAMES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/results/direct_translation"
OUT = SOURCE / "analysis"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
ASSETS = {
    "onnx/model_quint8_avx2.onnx": "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}
FILES = {
    METHOD_NAMES["Google"]: "google_translate.csv",
    METHOD_NAMES["Claude"]: "claude-haiku-5.5_translation.csv",
    METHOD_NAMES["GPT"]: "gpt-6.1-terra_translation.csv",
}


def load_encoder(directory, download, threads):
    directory.mkdir(exist_ok=True, parents=True)
    for name, digest in ASSETS.items():
        path = directory / Path(name).name
        if download and not path.exists():
            tmp = path.with_suffix(".part")
            with (
                urlopen(
                    f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=120
                ) as src,
                tmp.open("wb") as f,
            ):
                shutil.copyfileobj(src, f)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Downloaded file failed SHA-256 verification: {name}")
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected model file: {path}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(directory / "model_quint8_avx2.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, session


def embed(texts, tokenizer, session):
    # Balance consecutive chunks to avoid a one-token tail. Reserve two places for CLS/SEP.
    chunks = []
    for pos, doc in enumerate(tokenizer.encode_batch(texts, add_special_tokens=False)):
        ids = np.asarray(doc.ids, dtype=np.int64)
        if not len(ids):
            raise ValueError(f"Empty tokenization at row {pos}")
        for piece in np.array_split(ids, (len(ids) + 125) // 126):
            chunks.append((pos, piece))
    chunks.sort(key=lambda pair: len(pair[1]))
    embeddings = np.zeros((len(texts), 384), dtype=np.float64)
    for start in range(0, len(chunks), 16):
        group = chunks[start : start + 16]
        lengths = np.array([len(piece) + 2 for _, piece in group])
        ids = np.full((len(group), lengths.max()), tokenizer.token_to_id("<pad>"), dtype=np.int64)
        mask = (np.arange(lengths.max())[None, :] < lengths[:, None]).astype(np.int64)
        for i, (_, piece) in enumerate(group):
            ids[i, 0] = tokenizer.token_to_id("<s>")
            ids[i, 1 : lengths[i] - 1] = piece
            ids[i, lengths[i] - 1] = tokenizer.token_to_id("</s>")
        (tokens,) = session.run(
            ["last_hidden_state"],
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
        )
        pooled = (tokens * mask[:, :, None]).sum(axis=1) / lengths[:, None]
        for (pos, piece), vector in zip(group, pooled):
            embeddings[pos] += len(piece) * vector
        if start % 800 == 0:
            print(f"Encoded {start} of {len(chunks)} chunks", flush=True)
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid document embedding")
    return embeddings / norms[:, None]


def compare(args):
    native = pd.read_csv(SOURCE / "native_baseline.csv", keep_default_na=False)
    texts = list(native.text)
    work = []
    for method, name in FILES.items():
        table = pd.read_csv(SOURCE / name, keep_default_na=False).set_index("doc_id")
        assert table.index.is_unique
        assert set(table.index) == set(native.doc_id)
        for idx, row in enumerate(native.itertuples(index=False)):
            tr = table.loc[row.doc_id]
            assert tr.original_language == row.original_language
            if tr.text.strip():
                work.append(
                    (
                        idx,
                        len(texts),
                        row.doc_id,
                        row.original_language,
                        method,
                        tr.status,
                        tr.label,
                    )
                )
                texts.append(tr.text)
    tokenizer, encoder = load_encoder(args.model_dir, args.download, args.threads)
    vectors = embed(texts, tokenizer, encoder)
    source_groups = native.groupby("original_language").indices
    rows = []
    controls = []
    for idx, tidx, doc, lang, method, status, label in work:
        indices = source_groups[lang]
        sim = vectors[indices] @ vectors[tidx]
        own = sim[indices == idx].item()
        others = sim[indices != idx]
        controls.extend(others)
        rows.append(
            (
                doc,
                lang,
                method,
                status,
                label,
                own,
                others.mean(),
                others.max(),
                1 + int(np.count_nonzero(others >= own)),
            )
        )
    df = pd.DataFrame(
        rows,
        columns=[
            "doc_id",
            "language",
            "method",
            "score_status",
            "label",
            "cosine",
            "other_source_mean",
            "other_source_max",
            "source_rank",
        ],
    )
    OUT.mkdir(exist_ok=True)
    order = {code: rank for rank, code in enumerate(["All", *LANGUAGE_CODES])}
    df.sort_values("language", key=lambda s: s.map(order), kind="stable").to_csv(
        OUT / "semantic_pairs.csv", index=False
    )
    summaries = []
    for (lang, method), group in pd.concat([df, df.assign(language="All")]).groupby(
        ["language", "method"]
    ):
        summaries.append(
            {
                "language": lang,
                "method": method,
                "n": len(group),
                "median": group.cosine.median(),
                "q25": group.cosine.quantile(0.25),
                "q75": group.cosine.quantile(0.75),
                "mean": group.cosine.mean(),
                "average_other": group.other_source_mean.mean(),
                "top1": (group.source_rank == 1).sum(),
            }
        )
    summary = pd.DataFrame(summaries).sort_values(
        "language", key=lambda s: s.map(order), kind="stable"
    )
    summary.to_csv(OUT / "semantic_summary.csv", index=False)
    flag_association(df).to_csv(OUT / "semantic_flag_association.csv", index=False)
    plot(df, summary, controls)
    print(summary[summary.language == "All"].to_string(index=False))


def flag_association(versions):
    """Within-paper similarity difference by flag after language-specific method centering."""
    scored = versions[versions.score_status.eq("scored")].copy()
    scored["flag"] = scored.label.isin(["Mixed", "AI"]).astype(float)
    wide = scored.pivot(
        index=["language", "doc_id"], columns="method", values=["cosine", "flag"]
    ).dropna()
    strata = []
    for _, group in wide.groupby(level="language"):
        # Remove paper means and group-specific translator means. One row per independent paper.
        x = group["flag"].to_numpy()
        y = group["cosine"].to_numpy()
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
        strata.append((x - x.mean(axis=0), y - y.mean(axis=0)))
    denom = sum((x * x).sum() for x, _ in strata)
    beta = sum((x * y).sum() for x, y in strata) / denom
    rng = np.random.default_rng(236)
    null = np.zeros(4999)
    numer_boot = np.zeros(4999)
    denom_boot = np.zeros(4999)
    for j in range(len(null)):
        for x, y in strata:
            null[j] += (x[rng.permutation(len(x))] * y).sum() / denom
            pick = rng.integers(len(x), size=len(x))
            xb, yb = x[pick], y[pick]
            xb = xb - xb.mean(axis=0)
            numer_boot[j] += (xb * (yb - yb.mean(axis=0))).sum()
            denom_boot[j] += (xb * xb).sum()
    lo, hi = np.quantile(numer_boot / denom_boot, [0.025, 0.975])
    p = (1 + np.count_nonzero(np.abs(null) >= abs(beta) - 1e-12)) / (len(null) + 1)
    return pd.DataFrame(
        [
            {
                "n_papers": len(wide),
                "n_versions": len(wide) * 3,
                "cosine_change_if_flagged": beta,
                "boot_ci_low": lo,
                "boot_ci_high": hi,
                "shuffle_p_two_sided": p,
                "draws": len(null),
                "seed": 236,
            }
        ]
    )


def plot(df, summary, controls):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.4, 4.9), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    for method, offset, color in zip(FILES, [-0.19, 0, 0.19], ["#007e74", "#a75012", "#5c4392"]):
        g = summary[summary.method == method].set_index("language").loc[list(LANGUAGE_CODES)]
        left.errorbar(
            g["median"],
            np.arange(len(g)) + offset,
            xerr=[g["median"] - g.q25, g.q75 - g["median"]],
            fmt="o",
            markersize=4.5,
            elinewidth=1.7,
            color=color,
            label=method,
        )
    left.set_yticks(range(len(LANGUAGE_ORDER)), LANGUAGE_ORDER)
    left.invert_yaxis()
    left.set(
        xlabel="Native-to-English cosine",
        title="Cosine similarity of the same text\nbefore and after translation",
    )
    left.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=9,
        columnspacing=1.2,
        handlelength=1.6,
        frameon=False,
    )
    for vals, label, c in [
        (controls, "Other papers, same language", "#73808c"),
        (df.cosine, "Corresponding paper", "#005d60"),
    ]:
        v = np.sort(vals)
        right.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, linewidth=2.4, label=label)
    right.set(
        xlabel="Native-to-English cosine",
        ylabel="Cumulative share",
        ylim=(0, 1.01),
        title=(
            "Cosine similarity of a text matched to its source\n"
            "versus matched to the same language"
        ),
    )
    right.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.16)
    fig.tight_layout()
    for letter, ax in zip(("A", "B"), (left, right), strict=True):
        ax.annotate(
            letter,
            xy=(0, 1),
            xycoords=ax.title,
            xytext=(-7, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=13,
            fontweight="bold",
            annotation_clip=False,
        )
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"semantic_similarity.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    compare(args)
