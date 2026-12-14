import pytest
import torch

from src.bertviz_visualization import SessionTrace, viewer_html, visible
from src.registry import REGISTRY, LOCK, load
from src.studio import COUNTS, diagnostic


@pytest.mark.parametrize("cls", REGISTRY.values())
def test_trace(cls):
    if cls.missing():
        pytest.skip(cls.missing())
    with LOCK:
        adapter = load(cls.name)
        assert adapter.count == COUNTS[cls]
        code = "def demo():\n    return '</script><img>'\n"
        cache = SessionTrace()
        trace = cache.get(cls.name, code, 12)
        assert trace is cache.get(cls.name, code, 12)
        ids = adapter.encode(code)[-12:]
        assert trace.tokens == [visible(adapter.label(i)) for i in ids]
        assert trace.weights.shape == (cls.shape[1], 1, cls.shape[2], len(ids), len(ids))
        assert not trace.weights.triu(1).any()
        for layer in range(cls.shape[1]):
            reference = adapter.weights(torch.tensor([ids], device=adapter.device), layer)
            torch.testing.assert_close(trace.weights[layer, 0], reference.cpu(), atol=1e-6, rtol=1e-5)
        for mode in ("head", "model", "neuron"):
            html = viewer_html(trace, mode, local=True)
            assert 'sandbox="allow-scripts"' in html and "DATA_HERE" not in html
            assert "allow-same-origin" not in html
        assert "tronqué" in trace.notice


def test_safe_diagnostic():
    assert "<script>" not in diagnostic("<script>alert(1)</script>")


def test_bertviz_export():
    pytest.importorskip("bertviz")
    pytest.importorskip("mpld3")
    from src.bertviz_visualization import official
    cls = next(iter(REGISTRY.values()))
    if cls.missing():
        pytest.skip(cls.missing())
    trace = SessionTrace().get(cls.name, "def f(): return 1", 16)
    for mode in ("head", "model"):
        assert "require.min.js" not in official(trace, mode)
