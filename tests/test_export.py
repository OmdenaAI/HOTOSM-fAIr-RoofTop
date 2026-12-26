"""ONNX export: onnxruntime + numpy pooling give the same answer as torch (design doc §4 and §10)."""

import io

import numpy as np
import onnxruntime as ort
import torch

from fair_rooftop.model import RoofClassifier, export_checkpoint, export_onnx, pool_logits_torch
from fair_rooftop.postprocess import pool_logits, softmax
from fair_rooftop.train import save_checkpoint


def test_onnx_matches_torch_at_other_batch_size():
    torch.manual_seed(0)
    model = RoofClassifier(pretrained=False).eval()
    buf = io.BytesIO()
    export_onnx(model, buf)

    session = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["image"]
    assert [o.name for o in session.get_outputs()] == ["cls_logits", "token_logits"]

    x = torch.randn(3, 3, 224, 224)
    rng = np.random.default_rng(0)
    w = (rng.random((3, 16, 16)) * (rng.random((3, 16, 16)) > 0.6)).astype(np.float32)
    w[:, 8, 8] += 0.1
    with torch.no_grad():
        want = torch.softmax(pool_logits_torch(*model(x), torch.from_numpy(w)), -1).numpy()
    cls, tok = session.run(None, {"image": x.numpy()})
    got = softmax(pool_logits(cls, tok, w))

    np.testing.assert_allclose(got, want, atol=1e-5)
    assert (got.argmax(1) == want.argmax(1)).all()


def test_export_checkpoint_matches_torch(tmp_path):
    torch.manual_seed(1)
    model = RoofClassifier(pretrained=False).eval()
    save_checkpoint(
        {"model": model.state_dict(), "config": {}, "epoch": 0, "score": 0.0}, tmp_path / "best.pt"
    )
    export_checkpoint(tmp_path / "best.pt", tmp_path / "model.onnx")

    session = ort.InferenceSession(tmp_path / "model.onnx", providers=["CPUExecutionProvider"])
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        want = model(x)
    for got, expected in zip(session.run(None, {"image": x.numpy()}), want, strict=True):
        assert np.abs(got - expected.numpy()).max() < 1e-4
