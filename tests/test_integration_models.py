import ast

import numpy as np
import pytest
import torch

import app
from src.registry import REGISTRY, BPE, Optimal, load


@pytest.mark.parametrize("cls", REGISTRY.values())
def test_real_model(cls):
    if cls.missing():
        pytest.skip(cls.missing())
    torch.manual_seed(42)
    adapter = load(cls.name)
    print(cls.name, adapter.count)
    _, layer, head, *params = app.select_model(cls.name)
    assert len(layer["choices"]) == cls.shape[1]
    assert len(head["choices"]) == cls.shape[2] + 1
    assert params[-4:] == ["", "", None, None]
    for i, (prompt,) in enumerate(app.EXAMPLES):
        assert adapter.decode(adapter.encode(prompt)) == prompt
        code, diag, fig, state = app.run_pipeline(
            cls.name, prompt, i == 0, cls.defaults[0], cls.defaults[1], 2,
            35 if cls is BPE else 80, layer["value"], head["value"])
        print(i, diag.splitlines()[0], flush=True)
        assert code and fig and state == (cls.name, code), diag
        if "Syntaxe valide" in diag:
            ast.parse(code)
        if i == 0:
            weights, labels = adapter.attention(code, cls.shape[1]-1)
            assert weights.shape == (cls.shape[2], len(labels), len(labels))
            assert not np.triu(weights, k=1).any()
            np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-5)
            np.testing.assert_allclose(fig.axes[0].images[0].get_array(), weights.mean(0))
            other = app.update_attention_only(cls.name, state, "Couche 1", "Tête 1")
            first = adapter.attention(code, 0)[0]
            np.testing.assert_allclose(other.axes[0].images[0].get_array(), first[0])
            assert not np.allclose(first[0], first[1])
            assert not np.allclose(first[0], weights[0])
            assert app.update_attention_only("different", state, "Couche 1", "Tête 1") is None
    assert len(adapter.attention("x = 1\n" * 300, 0)[1]) == cls.shape[-1]
    if cls is Optimal:
        with pytest.raises(ValueError, match="hors vocabulaire"):
            adapter.encode("é")


def test_unavailable(monkeypatch, tmp_path):
    import src.registry as registry
    monkeypatch.setattr(registry, "_active", None)
    monkeypatch.setattr(Optimal, "path", tmp_path / "missing.pt")
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    assert "absent" in app.select_model(Optimal.name)[-3]
    assert "absent" in app.run_pipeline(Optimal.name, "x", True, 0, 0, 0, 0, "", "")[1]
    Optimal.path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="incomplet"):
        load(Optimal.name)
