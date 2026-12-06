"""Shared statistics for the analysis scripts.

HCScorer is the Lecture 5 HC classifier used as a continuous AI-likeness score:
per-word two-sample tests between human and AI documents, HC thresholding to
keep the discriminating words, and the score
    L(d) = sum_{j in AI words} u_j - sum_{j in human words} u_j,
where u_j is the document's frequency of word j (per 1,000 words) minus the
training mean. Positive means AI-like.
"""

import json

import numpy as np

from . import DATA
from .hc import hc_select, word_tests


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = p[order] * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1)
    return out


def boot_ci(x, rng, n_boot=2000):
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def madstat_pairs():
    """MADStat (paper_id, human text, AI text) pairs sharing a title."""
    def read(name):
        rows = (json.loads(line) for line in (DATA / "corpus" / name).open())
        return {r["paper_id"]: r for r in rows}

    human, ai = read("human_en.jsonl"), read("ai.jsonl")
    return [(pid, human[pid]["text"], ai[pid]["text"]) for pid in ai if pid in human]


class HCScorer:
    """Lecture 5 HC classifier trained on (human, AI) word frequencies."""

    def __init__(self, vec, human_texts, ai_texts):
        self.vec = vec
        H, A = self.freq(human_texts), self.freq(ai_texts)
        z, p = word_tests(A, H)  # z > 0: word used more by AI
        sel = hc_select(p)
        self.ai_words = sel[z[sel] > 0]
        self.human_words = sel[z[sel] < 0]
        self.center = np.vstack([H, A]).mean(axis=0)

    def freq(self, texts):
        C = self.vec.transform(texts).toarray().astype(float)
        return 1000 * C / np.maximum(C.sum(axis=1, keepdims=True), 1)

    def score(self, texts):
        u = self.freq(texts) - self.center
        return u[:, self.ai_words].sum(axis=1) - u[:, self.human_words].sum(axis=1)
