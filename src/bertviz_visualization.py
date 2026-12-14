"""Read-only Q/K probes and offline, isolated attention viewers."""
from dataclasses import dataclass
from html import escape
from pathlib import Path
import json
import math
import re

import torch

from .registry import Agbiaa, Optimal, LOCK, load


@dataclass
class Trace:
    tokens: list[str]
    total: int
    q: torch.Tensor
    k: torch.Tensor
    weights: torch.Tensor  # layer, 1, head, query, key

    @property
    def notice(self):
        n = len(self.tokens)
        suffix = " · début tronqué, contexte recalculé sur la fin" if n < self.total else ""
        return f"{n} / {self.total} tokens du code affiché{suffix}"


def visible(token):
    return token.replace(" ", "␠").replace("\n", "↵").replace("\t", "⇥")


@torch.inference_mode()
def capture(adapter, code, limit):
    """Caller holds LOCK. Never retain a hook or GPU tensor after return."""
    ids = adapter.encode(code)
    if not ids:
        raise ValueError("Séquence vide")
    tail = ids[-min(max(1, int(limit)), adapter.shape[-1]):]
    size, heads = len(tail), adapter.shape[2]
    net = adapter.net
    blocks = net.blocks if isinstance(adapter, Agbiaa) else net.transformer.h
    projections, handles = [], []

    def probe(module, args, output):
        projections.append(output.detach().cpu())

    try:
        for block in blocks:
            attn = block.attn
            proj = attn.qkv if isinstance(adapter, Agbiaa) else attn.c_attn
            handles.append(proj.register_forward_hook(probe))
        x = torch.tensor([tail], device=adapter.device)
        if isinstance(adapter, Optimal):
            native = torch.stack(net(x, return_attentions=True)[2]).cpu()
        else:
            net(x)
    finally:
        for handle in handles:
            handle.remove()
        if isinstance(adapter, Optimal):
            for block in blocks:
                block.attn.last_attn_weights = None
    q, k, _ = torch.stack(projections).chunk(3, -1)
    q, k = (t.reshape(len(blocks), 1, size, heads, -1).transpose(2, 3) for t in (q, k))
    if not isinstance(adapter, Optimal):
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        scores.masked_fill_(torch.ones(size, size, dtype=torch.bool).triu(1), -torch.inf)
        native = scores.softmax(-1)
    return Trace([visible(adapter.label(i)) for i in tail], len(ids), q, k, native)


class SessionTrace:
    """A single bounded, CPU-only trace per Gradio session."""
    def __init__(self):
        self.key = self.trace = None

    def get(self, name, code, limit):
        with LOCK:
            key = (name, code, int(limit))
            if self.key != key:
                self.trace = capture(load(name), code, limit)
                self.key = key
            return self.trace


def frame(body):
    policy = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:"
    doc = (f'<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="{policy}">' + body)
    return ('<iframe title="Explorateur d’attention" sandbox="allow-scripts" '
            'style="width:100%;height:610px;border:0;border-radius:12px" srcdoc="'
            + escape(doc, quote=True) + '"></iframe>')


def official(trace, kind):
    """Run the official BertViz renderer with its two AMD dependencies offline."""
    from bertviz import head_view, model_view
    from mpld3 import urls
    from xstatic.pkg import jquery

    jq = (Path(jquery.BASE_DIR) / "jquery.min.js").read_text(encoding="utf-8")
    d3 = Path(urls.D3_LOCAL).read_text(encoding="utf-8")
    viewer = head_view if kind == "head" else model_view
    # Only safe placeholders enter the HTML generator. Substitute JSON string
    # literals after export, never inject token text into executable markup.
    keys = [f"__TOKEN_{i}__" for i in range(len(trace.tokens))]
    html = viewer(attention=list(trace.weights), tokens=keys, prettify_tokens=False,
                  html_action="return").data
    html = re.sub(r'<script[^>]+src=[^>]+></script>', '', html)
    html = re.sub(r'"__TOKEN_(\d+)__"', lambda m: json.dumps(
        trace.tokens[int(m[1])]).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026"), html)
    # The pinned renderer registers CDN paths and makes one synchronous AMD call.
    # Resolve only the named modules in the order requested by the renderer.
    html = re.sub(r'require\.config\(\{.*?\}\);', '', html, flags=re.S)
    fallback = json.dumps(local_document(trace, kind)).replace("<", r"\u003c")
    layers, _, heads, length, _ = trace.weights.shape
    guard = Path(__file__).with_name("bertviz_guard.js").read_text(encoding="utf-8")
    return frame('<style>body{background:white;font:14px system-ui;padding:12px}</style>'
                 '<div role="status" id="bv-status">Chargement de BertViz… '
                 'Si cette étape persiste, activez les vues locales.</div>'
                 f'<script>const expected = {json.dumps([kind, layers, heads, length])};'
                 f'const localDocument = {fallback};\n{guard}</script>'
                 f'<script>{jq}\n</script><script>{d3}\n</script>' + html
                 + '<script>checkBertViz()</script>')


def viewer_html(trace, kind, local=False):
    if kind not in ("head", "model", "neuron"):
        raise ValueError("Vue inconnue")
    if kind != "neuron" and not local:
        try:
            return official(trace, kind)
        except (ImportError, OSError, AttributeError, TypeError, ValueError, RuntimeError) as error:
            reason = f"BertViz indisponible ({type(error).__name__}) · "
    else:
        reason = ""
    return f'<p>{reason}Visualisation locale personnalisée</p>' + frame(local_document(trace, kind))


def local_document(trace, kind):
    data = dict(mode=kind, tokens=trace.tokens, weights=trace.weights[:, 0].tolist())
    if kind == "neuron":
        data.update(q=trace.q[:, 0].tolist(), k=trace.k[:, 0].tolist())
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    return template.replace("DATA_HERE", payload)
