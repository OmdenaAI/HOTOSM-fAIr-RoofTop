import numpy as np

from fair_rooftop.postprocess import pool_logits, softmax

RNG = np.random.default_rng(0)


def test_pool_uniform_weights_is_mean():
    cls = RNG.normal(size=(3, 6)).astype(np.float32)
    tok = RNG.normal(size=(3, 6, 16, 16)).astype(np.float32)
    got = pool_logits(cls, tok, np.full((3, 16, 16), 0.5, np.float32))
    np.testing.assert_allclose(got, cls + tok.mean((2, 3)), rtol=1e-5, atol=1e-6)


def test_pool_single_cell():
    cls = RNG.normal(size=(2, 6))
    tok = RNG.normal(size=(2, 6, 16, 16))
    w = np.zeros((2, 16, 16))
    w[:, 3, 5] = 0.2
    np.testing.assert_allclose(pool_logits(cls, tok, w), cls + tok[..., 3, 5])


def test_pool_equals_linear_on_pooled_features():
    n, g, d, c = 4, 16, 8, 6
    feats = RNG.normal(size=(n, g, g, d))
    cls_feat = RNG.normal(size=(n, d))
    wc, wp, b = RNG.normal(size=(c, d)), RNG.normal(size=(c, d)), RNG.normal(size=c)
    w = RNG.random((n, g, g)) * (RNG.random((n, g, g)) > 0.5)
    cls_logits = cls_feat @ wc.T + b
    token_logits = np.einsum("nijd,cd->ncij", feats, wp)
    pooled_feat = (feats * w[..., None]).sum((1, 2)) / w.sum((1, 2))[:, None]
    want = cls_feat @ wc.T + pooled_feat @ wp.T + b
    np.testing.assert_allclose(pool_logits(cls_logits, token_logits, w), want, atol=1e-5)


def test_softmax_rows_sum_to_one_large_logits():
    p = softmax(np.array([[1e4, -1e4, 0.0], [-1e4, -1e4, -1e4]]))
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(-1), 1.0)
    assert p[0, 0] == 1.0


def test_classify_returns_top_class_number_and_confidence():
    from fair_rooftop.postprocess import classify

    probs = np.array([[0.1, 0.7, 0.05, 0.05, 0.05, 0.05], [0.05, 0.05, 0.05, 0.6, 0.2, 0.05]])
    got = classify(probs, np.array([1.0, 0.95]), threshold=0.5)
    assert got == [(1, 0.7), (3, 0.6)]
    assert all(type(k) is int and type(c) is float for k, c in got)


def test_classify_keeps_the_confidence_of_an_unknown_below_the_threshold():
    from fair_rooftop.postprocess import classify

    probs = np.array([[0.4, 0.3, 0.1, 0.1, 0.05, 0.05], [0.9, 0.02, 0.02, 0.02, 0.02, 0.02]])
    assert classify(probs, np.ones(2), threshold=0.5) == [(-1, 0.4), (0, 0.9)]


def test_classify_keeps_confidence_equal_to_threshold():
    from fair_rooftop.postprocess import classify

    probs = np.array([[0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
    assert classify(probs, np.ones(1), threshold=0.5) == [(0, 0.5)]


def test_classify_gives_no_confidence_without_enough_imagery():
    from fair_rooftop.postprocess import classify

    probs = np.array([[0.99, 0.002, 0.002, 0.002, 0.002, 0.002]] * 2)
    assert classify(probs, np.array([0.89, 0.9]), threshold=0.0) == [(-1, None), (0, 0.99)]
