import numpy as np
import pytest
import torch

from fair_rooftop.model import RoofClassifier, pool_logits_torch
from fair_rooftop.postprocess import pool_logits


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return RoofClassifier(pretrained=False).eval()


def fake_features(model, tokens):
    model.backbone.forward_features = lambda image: tokens


def test_forward_shapes(model):
    with torch.no_grad():
        cls, tok = model(torch.randn(2, 3, 224, 224))
    assert model.grid == 16
    assert cls.shape == (2, 6) and tok.shape == (2, 6, 16, 16)


def test_registers_not_in_grid():
    m = RoofClassifier(pretrained=False).eval()
    tokens = torch.randn(1, 261, 384)
    fake_features(m, tokens)
    with torch.no_grad():
        _, before = m(torch.zeros(1, 3, 224, 224))
        tokens[:, 1:5] = 1e3
        _, after = m(torch.zeros(1, 3, 224, 224))
    torch.testing.assert_close(before, after)


def test_patch_order_row_major():
    m = RoofClassifier(pretrained=False).eval()
    tokens = torch.zeros(1, 261, 384)
    fake_features(m, tokens)
    with torch.no_grad():
        _, base = m(torch.zeros(1, 3, 224, 224))
        tokens[0, 1 + 4 + (3 * 16 + 5)] = 5.0
        _, moved = m(torch.zeros(1, 3, 224, 224))
    change = (moved - base).abs().sum(1)[0]
    assert np.unravel_index(int(change.argmax()), (16, 16)) == (3, 5)


def test_torch_pool_matches_numpy():
    rng = np.random.default_rng(0)
    cls = rng.normal(size=(4, 6)).astype(np.float32)
    tok = rng.normal(size=(4, 6, 16, 16)).astype(np.float32)
    w = (rng.random((4, 16, 16)) * (rng.random((4, 16, 16)) > 0.5)).astype(np.float32)
    got = pool_logits_torch(torch.from_numpy(cls), torch.from_numpy(tok), torch.from_numpy(w)).numpy()
    np.testing.assert_allclose(got, pool_logits(cls, tok, w), atol=1e-6)
