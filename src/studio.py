"""Presentation helpers. No model is loaded to build the landing page."""
from html import escape

from . import registry
from .registry import BPE, Optimal, Agbiaa

MODEL_LABELS = {
    BPE.name: "nanoGPT BPE",
    Optimal.name: "nanoGPT Char-Level - 6 couches",
    Agbiaa.name: "nanoGPT Char-Level - 8 couches",
}
# Checked against strict loads in tests/test_studio.py.
COUNTS = {BPE: 27542528, Optimal: 2773632, Agbiaa: 6433280}
FIELDS = ["Paramètres", "Tokenisation", "Vocabulaire", "Couches", "Têtes / couche",
          "Embedding", "Contexte", "Périphérique"]


def values(cls):
    vocab, layers, heads, width, window = cls.shape
    return [f"{COUNTS[cls]:,}".replace(",", " "), "BPE" if cls is BPE else "Caractère",
            f"{vocab:,}".replace(",", " "), layers, heads, width, window]


def description(cls):
    active = registry._active
    loaded = isinstance(active, cls)
    device = active.device.upper() if loaded else registry.DEVICE.upper() + " prévu"
    cards = "".join(f'<div><small>{key}</small><strong>{value}</strong></div>'
                    for key, value in zip(FIELDS, [*values(cls), device]))
    missing = f'<p class="warn">{escape(cls.missing())}</p>' if cls.missing() else ""
    return f'<section class="specs" aria-label="{MODEL_LABELS[cls.name]}">{cards}</section>{missing}'


def comparison():
    columns = "".join(f"<th>{name}</th>" for name in MODEL_LABELS.values())
    rows = ""
    for field, row in zip(FIELDS, zip(*(values(cls) for cls in COUNTS))):
        rows += f"<tr><td>{field}</td>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>"
    bars = ""
    for cls, count in COUNTS.items():
        bars += (f'<div>{MODEL_LABELS[cls.name]}<b>{count/1e6:.2f} M</b></div>'
                 f'<div class="rail"><i style="width:{100*count/max(COUNTS.values())}%"></i></div>')
    return (f'<div class="compare"><div><table><thead><tr><th>Architecture</th>{columns}</tr></thead>'
            f'<tbody>{rows}</tbody></table></div><aside><h3>Nombre de paramètres</h3>{bars}</aside></div>')


def diagnostic(text):
    if not text:
        return '<div class="quiet">Le diagnostic apparaîtra après la génération.</div>'
    lines = text.splitlines()
    valid = "Syntaxe valide" in lines[0]
    color = "ok" if valid else "warn"
    parts = lines[0].split(" · ")
    badges = "".join(f"<span>{escape(part)}</span>" for part in parts)
    notes = "".join(f"<div>{escape(line)}</div>" for line in lines[1:])
    return f'<div class="diagnostic {color}"><section>{badges}</section>{notes}</div>'


HEADER = """
<div class="brand">
<svg width="48" height="48" viewBox="0 0 48 48" fill="none" aria-hidden="true">
<rect width="48" height="48" rx="13" fill="#225de2"/>
<path d="m17 17-7 7 7 7m14-14 7 7-7 7M27 12l-6 24" stroke="white" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
<div><h1>nanoGPT <span>Studio</span></h1><p>Génération de code Python &amp; Interprétabilité mécaniste</p></div>
</div>
"""
