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
