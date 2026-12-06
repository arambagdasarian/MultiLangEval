import numpy as np

from multilangeval.cache import JsonlCache
from multilangeval.detect import credits_for
from multilangeval.features import count_matrices, paired_tfidf_similarity
from multilangeval.hc import hc_select, hc_statistic, word_tests
from multilangeval.translate import _chunks


def test_hc_separates_null_from_sparse_signal():
    rng = np.random.default_rng(0)
    p = 5000
    null = [hc_statistic(rng.uniform(size=p)) for _ in range(50)]
    z = rng.normal(size=p)
    z[:50] += 3.5  # 1% of features carry a moderate signal
    from scipy import stats

    alt = hc_statistic(2 * stats.norm.sf(np.abs(z)))
    assert alt > max(null)


def test_hc_select_recovers_mostly_true_signals():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2000))
    Y = rng.normal(size=(200, 2000))
    X[:, :40] += 0.6
    z, pvals = word_tests(X, Y)
    selected = hc_select(pvals)
    assert len(selected) > 0
    assert np.mean(selected < 40) > 0.5
    assert (z[selected[selected < 40]] > 0).all()


def test_word_tests_handles_constant_columns():
    X = np.zeros((5, 3))
    Y = np.zeros((5, 3))
    z, pvals = word_tests(X, Y)
    assert (z == 0).all() and (pvals == 1).all()


def test_tfidf_similarity_identity_and_drift():
    docs = ["the cat sat on the mat", "statistics is the study of data"]
    assert np.allclose(paired_tfidf_similarity(docs, docs), 1.0)
    drifted = paired_tfidf_similarity(docs, ["a dog stood near a rug", docs[1]])
    assert drifted[0] < 0.5 and np.isclose(drifted[1], 1.0)


def test_count_matrices_share_vocabulary():
    (A, B), vocab = count_matrices(["a b c", "a b"], ["a d"], min_df=1)
    assert A.shape[1] == B.shape[1] == len(vocab)


def test_chunks_are_lossless_and_bounded():
    text = ("Sentence one is here. " * 300 + "\n\n") * 3 + "x" * 12000
    parts = _chunks(text, limit=4500)
    assert "".join(parts) == text
    assert max(map(len, parts)) <= 4500


def test_credits():
    assert credits_for("word") == 1
    assert credits_for("w " * 1000) == 1
    assert credits_for("w " * 1001) == 2


def test_cache_roundtrip(tmp_path):
    path = tmp_path / "c.jsonl"
    c = JsonlCache(path)
    k = JsonlCache.key("mt", "en", "yo", "hello")
    c.put(k, {"text": "bawo"})
    assert JsonlCache(path)[k] == {"text": "bawo"}


def test_clean_abstract_strips_scrape_artifacts():
    from multilangeval.corpus import clean_abstract

    raw = (
        "Abstract   We study   the \\& and 20\\% case. ``Robust'' methods help. "
        "(C) 2011 Elsevier B.V. All rights reserved."
    )
    assert clean_abstract(raw) == 'We study the & and 20% case. "Robust" methods help.'
    assert clean_abstract("P>We review models. Published in 2008 by John Wiley & Sons, Ltd.") == (
        "We review models."
    )
    # "(c)" as a list item is real text and must stay
    assert clean_abstract("We show (a) x, (b) y and (c) z.") == "We show (a) x, (b) y and (c) z."


def test_is_prose_rejects_math_french_and_cut_starts():
    from multilangeval.corpus import is_prose

    assert is_prose("We propose a test. Simulations with n = 500 show good power.")
    assert is_prose("The Cramér-von Mises statistic is used.")
    assert not is_prose("Let X be iid with mean μ and variance σ.")
    assert not is_prose("We estimate P=Pr{Y<X} when X and Y are normal.")
    assert not is_prose("The estimator (N) over cap is unbiased.")
    assert not is_prose("this article, we propose a method.")
    assert not is_prose("We study X. Les auteurs proposent une méthode dans des cas.")


def test_clean_article_strips_news_headers():
    from multilangeval.news import clean_article

    assert clean_article("LONDON, England (CNN) -- The vote passed .") == "The vote passed."
    assert clean_article(
        "By . Jane Doe . PUBLISHED: . 12:01 EST, 3 May 2013 . | . UPDATED: . 13:02 EST, "
        "3 May 2013 . A dog was found ."
    ) == "A dog was found."
    assert clean_article("Messi scored twice.") == "Messi scored twice."
