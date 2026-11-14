"""Higher Criticism tools (Chapter 2.1 and Lecture 5).

Three uses in this project:
  hc_statistic        global test: is there a sparse excess of small p-values?
  hc_select           HC thresholding: which features carry the signal?
  word_tests          per-word two-sample tests between two sets of documents,
                      giving the z-scores and p-values that feed the two above.
"""

import numpy as np
from scipy import stats


def _hc_curve(pvals: np.ndarray, alpha0: float) -> tuple[np.ndarray, np.ndarray]:
    """HC objective at each sorted p-value, using the form from Lecture 5:
    sqrt(p) * (i/p - pi_(i)) / sqrt(pi_(i) * (1 - pi_(i))), for i <= alpha0 * p."""
    p = len(pvals)
    order = np.argsort(pvals)
    sorted_p = np.clip(pvals[order], 1e-300, 1 - 1e-12)
    i = np.arange(1, p + 1)
    curve = np.sqrt(p) * (i / p - sorted_p) / np.sqrt(sorted_p * (1 - sorted_p))
    curve[i > max(1, int(alpha0 * p))] = -np.inf
    # Donoho-Jin HC+ : ignore p-values below 1/p, where the statistic is unstable.
    curve[sorted_p < 1 / p] = -np.inf
    return order, curve


def hc_statistic(pvals, alpha0: float = 0.5) -> float:
    """Higher Criticism statistic of a collection of p-values."""
    _, curve = _hc_curve(np.asarray(pvals, dtype=float), alpha0)
    best = curve.max()
    return float(best) if np.isfinite(best) else 0.0


def hc_select(pvals, alpha0: float = 0.5) -> np.ndarray:
    """Indices of the features kept by HC thresholding (smallest p-values up to
    the maximizer of the HC objective). Empty if the objective is never finite."""
    order, curve = _hc_curve(np.asarray(pvals, dtype=float), alpha0)
    if not np.isfinite(curve.max()):
        return np.array([], dtype=int)
    return np.sort(order[: int(np.argmax(curve)) + 1])


def word_tests(X, Y) -> tuple[np.ndarray, np.ndarray]:
    """Welch two-sample z-score and two-sided p-value per word.

    X and Y are (documents x vocabulary) count or frequency matrices for the two
    groups, dense or scipy-sparse. z > 0 means the word is more used in X.
    Words with zero variance in both groups get z = 0, p = 1.
    """
    X = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X, dtype=float)
    Y = np.asarray(Y.todense()) if hasattr(Y, "todense") else np.asarray(Y, dtype=float)
    se = np.sqrt(X.var(axis=0, ddof=1) / len(X) + Y.var(axis=0, ddof=1) / len(Y))
    diff = X.mean(axis=0) - Y.mean(axis=0)
    z = np.divide(diff, se, out=np.zeros_like(diff, dtype=float), where=se > 0)
    return z, 2 * stats.norm.sf(np.abs(z))
