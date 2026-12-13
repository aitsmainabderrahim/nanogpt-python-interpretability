import time

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.registry import Agbiaa, BPE, LOCK, Optimal, REGISTRY, load
from src.selection import select


MODEL_LABELS = {
    BPE.name: "nanoGPT BPE",
    Optimal.name: "nanoGPT Char-Level - 6 couches",
    Agbiaa.name: "nanoGPT Char-Level - 8 couches",
}


def generate(adapter, prompt, temp, k, n, length):
    if not (0.2 <= temp <= 1.1 and 1 <= k <= 60 and 1 <= n <= 12 and 1 <= length <= 400):
        raise ValueError("Paramètres hors limites")
    return select(adapter.sample(prompt, length, n, temp, k), prompt)


def plot_attention_map(adapter, code, layer_choice, head_choice):
    layer = int(layer_choice.split()[-1]) - 1
    att_heads, labels = adapter.attention(code, layer)
    tokens_lbl = [v.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥") for v in labels]
    if head_choice.startswith("Moyenne"):
        mat = att_heads.mean(axis=0)
    else:
        mat = att_heads[int(head_choice.split()[-1]) - 1]

    entropy = float(-np.sum(mat * np.log2(mat + 1e-9), axis=-1).mean())

    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=min(1.0, float(mat.max()) + 0.05))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1", fontsize=8)
    cbar.set_label(f"Poids d'attention ({layer_choice} | {head_choice})", color="#e2e8f0", fontsize=9)

    step = max(1, len(tokens_lbl) // 24)
    ticks = list(range(0, len(tokens_lbl), step))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([tokens_lbl[i] for i in ticks], rotation=60, ha="right", color="#e2e8f0", fontsize=8, parse_math=False)
    ax.set_yticklabels([tokens_lbl[i] for i in ticks], color="#e2e8f0", fontsize=8, parse_math=False)

    ax.set_title(
        f"{MODEL_LABELS[adapter.name]} · {len(labels)} tokens - {layer_choice} | {head_choice} (Entropie = {entropy:.2f} bits)",
        color="#f8fafc", fontsize=9, fontweight="bold", pad=10
    )
    ax.set_xlabel("Tokens Clés (Key — contexte passé)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Tokens Requêtes (Query — position prédite)", color="#94a3b8", fontsize=9)
    plt.tight_layout()
    plt.close(fig)
    return fig


def error_message(exc):
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)) or "allocate memory" in str(exc):
        return "Mémoire insuffisante. Réduisez le nombre de candidats ou la longueur."
    return str(exc)[:350]


def run_pipeline(name, prompt, auto_mode, temp, top_k, n_cand, max_toks, layer_choice, head_choice):
    with LOCK:
        try:
            adapter = load(name)
            if not prompt or not prompt.strip():
                prompt = EXAMPLES[0][0]
            if auto_mode:
                long_prompt = sum(bool(l.strip()) for l in prompt.splitlines()) >= 3
                temp, top_k, n_cand, max_toks = adapter.auto[int(long_prompt)]
            start = time.perf_counter()
            code, status = generate(adapter, prompt, temp, int(top_k), int(n_cand), int(max_toks))
            elapsed = time.perf_counter() - start
            diag = (f"{MODEL_LABELS[name]} · {adapter.device.upper()} · {status}\nT={temp:.2f} · K={top_k} · N={n_cand} · "
                    f"{max_toks} {adapter.unit} · {elapsed:.2f} s\n"
                    "L’AST ne garantit pas la correction fonctionnelle.")
            if adapter.fallback:
                diag += "\n" + adapter.fallback
        except Exception as exc:
            return "", f"{MODEL_LABELS.get(name, name)} - {error_message(exc)}", None, None
        try:
            fig = plot_attention_map(adapter, code, layer_choice, head_choice)
        except Exception as exc:
            fig = None
            diag += "\nAttention indisponible — " + error_message(exc)
        return code, diag, fig, (name, code)


def update_attention_only(name, result, layer, head):
    if not result or result[0] != name or not result[1]:
        return None
    with LOCK:
        try:
            return plot_attention_map(load(name), result[1], layer, head)
        except Exception as exc:
            gr.Warning(error_message(exc))
            return None


def description(cls):
    vocab, layers, heads, width, window = cls.shape
    return (f"**{MODEL_LABELS[cls.name]}** · {cls.info} · vocabulaire de **{vocab} tokens** · "
            f"**{layers} couches × {heads} têtes** · dimension {width} · contexte de {window} {cls.unit}"
            + (f"\n\n⚠️ {cls.missing()}" if cls.missing() else ""))


def select_model(name):
    cls = REGISTRY[name]
    _, layers, heads, _, window = cls.shape
    temp, k, n, length = cls.defaults
    choices = [f"Couche {i+1}" for i in range(layers)]
    heads_list = [f"Moyenne ({heads} têtes)"] + [f"Tête {i+1}" for i in range(heads)]
    return (description(cls), gr.update(choices=choices, value=choices[-1]),
            gr.update(choices=heads_list, value=heads_list[0]), temp, k, n,
            gr.update(value=length, maximum=150 if cls is BPE else min(window, 400),
                      label=f"Nouveaux tokens ({cls.unit})"),
            "", cls.missing(), None, None)


EXAMPLES = [
    ["def to_bytes(data, encoding='utf-8'):\n    if isinstance(data, bytes):\n        return data\n"],
    ["def parse_headers(lines):\n    headers = {}\n    for line in lines:\n"],
    ["def safe_int(value, default=0):\n    try:\n"],
    ["def ensure_dir(path):\n    import os\n    if not os.path.exists(path):\n"],
    ["class BufferReader:\n    def __init__(self, stream, size=1024):\n"],
]


TITLE = "nanoGPT — Génération Python & Interprétabilité Mécaniste"
theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
modern = int(gr.__version__.split(".")[0]) >= 6

with gr.Blocks(title=TITLE, **({} if modern else {"theme": theme})) as demo:
    gr.Markdown("# 🐍 " + TITLE)
    details = gr.Markdown(description(BPE))
    result = gr.State(None)
    with gr.Row():
        with gr.Column(scale=1):
            selector = gr.Dropdown(choices=[(label, key) for key, label in MODEL_LABELS.items()],
                                   value=BPE.name, label="Modèle")
            prompt_box = gr.Code(
                label="</> Amorce de code Python (Prompt)",
                language="python",
                value=EXAMPLES[0][0],
                lines=7,
            )
            auto_chk = gr.Checkbox(value=True, label="⚡ Réglage automatique intelligent (recommandé)")

            with gr.Accordion("⚙️ Réglages manuels avancés (optionnel)", open=False):
                temp_sl = gr.Slider(0.2, 1.1, value=0.52, step=0.02, label="Température")
                topk_sl = gr.Slider(5, 60, value=20, step=1, label="Top-K")
                ncand_sl = gr.Slider(2, 12, value=8, step=1, label="Candidats parallèles (Best-of-N)")
                maxtok_sl = gr.Slider(30, 150, value=75, step=5, label="Nouveaux tokens BPE (~3.3 car/token)")

            run_btn = gr.Button("🚀 Générer et analyser", variant="primary", size="lg")
            gr.Examples(examples=EXAMPLES, inputs=[prompt_box], label="Exemples prêts à tester (1 clic)")

        with gr.Column(scale=1):
            code_out_box = gr.Code(label="</> Code Python généré (Réparé & Filtré AST)", language="python", lines=9)
            diag_box = gr.Textbox(label="Diagnostic de génération & Analyse de portée AST", interactive=False)

            with gr.Row():
                layer_dd = gr.Dropdown(
                    choices=[f"Couche {i}" for i in range(1, 9)],
                    value="Couche 8",
                    label="Couche Transformer",
                )
                head_dd = gr.Dropdown(
                    choices=["Moyenne (8 têtes)"] + [f"Tête {i}" for i in range(1, 9)],
                    value="Moyenne (8 têtes)",
                    label="Tête d'attention",
                )

            attn_plot = gr.Plot(label="Carte d'attention réelle · fin du code affiché, dans la fenêtre du modèle")


    events = dict(concurrency_id="inference", concurrency_limit=1)
    outputs = [code_out_box, diag_box, attn_plot, result]
    selector.input(select_model, [selector],
                   [details, layer_dd, head_dd, temp_sl, topk_sl, ncand_sl, maxtok_sl, *outputs],
                   **events)
    run_btn.click(run_pipeline,
                  [selector, prompt_box, auto_chk, temp_sl, topk_sl, ncand_sl,
                   maxtok_sl, layer_dd, head_dd], outputs, **events)
    for dropdown in (layer_dd, head_dd):
        dropdown.input(update_attention_only, [selector, result, layer_dd, head_dd],
                       [attn_plot], **events)

if __name__ == "__main__":
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    # Gradio starts at 7860 and selects a free port if another instance is running.
    demo.launch(server_name="127.0.0.1", **({"theme": theme} if modern else {}))
