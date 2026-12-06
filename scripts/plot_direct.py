"""Figures for the direct-translation study (no API calls, reads the CSVs).

    report/figures/direct_heatmap.png    share flagged by original language and translator

"Flagged" means Pangram's label is not Human. Only rows with status "scored" count.

    uv run python scripts/plot_direct.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from multilangeval import DATA, ROOT

RESULTS = DATA / "results" / "direct_translation"
FIG = ROOT / "report" / "figures"
ARMS = {
    "Native\n(no translation)": "native_baseline.csv",
    "Google\nTranslate": "google_translate.csv",
    "GPT-6.1\nTerra": "gpt-6.1-terra_translation.csv",
    "Claude\nHaiku 5.5": "claude-haiku-5.5_translation.csv",
}
LANGS = {"zh-CN": "Chinese", "ja": "Japanese", "ko": "Korean", "ru": "Russian", "ar": "Arabic",
         "de": "German", "it": "Italian", "fr": "French", "es": "Spanish"}


def load(fname: str) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / fname)
    d = d[d["status"] == "scored"].copy()
    d["flag"] = d["label"] != "Human"
    return d


def heatmap() -> None:
    arms = {name: load(f) for name, f in ARMS.items()}
    k = pd.DataFrame({n: d.groupby("original_language")["flag"].sum() for n, d in arms.items()})
    n = pd.DataFrame({n: d.groupby("original_language")["flag"].count() for n, d in arms.items()})
    k.loc["all"], n.loc["all"] = k.sum(), n.sum()
    order = list(LANGS) + ["all"]
    k, n = k.loc[order], n.loc[order]
    pct = 100 * k / n

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.imshow(pct.values, cmap="Reds", vmin=0, vmax=80, aspect="auto")
    for i in range(len(order)):
        for j in range(len(arms)):
            v = pct.iat[i, j]
            ax.text(j, i, f"{v:.0f}%\n{k.iat[i, j]}/{n.iat[i, j]}", ha="center", va="center",
                    fontsize=8, color="white" if v > 45 else "black",
                    fontweight="bold" if order[i] == "all" else "normal")
    ax.set_xticks(range(len(arms)), list(arms))
    ax.set_yticks(range(len(order)), [LANGS.get(c, "All") for c in order])
    ax.axhline(len(order) - 1.5, color="black", lw=1)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_title("Human abstracts flagged by Pangram (AI or Mixed)", pad=40)
    fig.tight_layout()
    fig.savefig(FIG / "direct_heatmap.png", dpi=200)


heatmap()
print(f"wrote {FIG.relative_to(ROOT)}/direct_heatmap.png")
