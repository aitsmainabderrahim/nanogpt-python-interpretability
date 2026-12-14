"""Matplotlib rendering of a cached causal trace."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .bertviz_visualization import SessionTrace
from .studio import MODEL_LABELS


def plot_attention_map(adapter, code, layer_choice, head_choice, cache=None, limit=512):
    layer = int(layer_choice.split()[-1]) - 1
    trace = (cache or SessionTrace()).get(adapter.name, code, limit)
    att_heads = trace.weights[layer, 0].numpy()
    tokens_lbl = [token.replace("␠", "·") for token in trace.tokens]
    if head_choice.startswith("Moyenne"):
        mat = att_heads.mean(axis=0)
    else:
        mat = att_heads[int(head_choice.split()[-1]) - 1]

    entropy = float(-np.sum(mat * np.log2(mat + 1e-9), axis=-1).mean())

    fig, ax = plt.subplots(figsize=(10, 6.4), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=min(1.0, float(mat.max()) + 0.05))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1", fontsize=8)
    cbar.set_label(f"Poids d'attention ({layer_choice} | {head_choice})", color="#e2e8f0", fontsize=9)

    step = max(1, (len(tokens_lbl) + 17) // 18)
    ticks = list(range(0, len(tokens_lbl), step))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([tokens_lbl[i] for i in ticks], rotation=60, ha="right", color="#e2e8f0", fontsize=8, parse_math=False)
    ax.set_yticklabels([tokens_lbl[i] for i in ticks], color="#e2e8f0", fontsize=8, parse_math=False)

    ax.set_title(
        f"{MODEL_LABELS[adapter.name]} · {trace.notice}\n {layer_choice} | {head_choice} (Entropie = {entropy:.2f} bits)",
        color="#f8fafc", fontsize=9, fontweight="bold", pad=10
    )
    ax.set_xlabel("Tokens Clés (Key — contexte passé)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Tokens Requêtes (Query — position prédite)", color="#94a3b8", fontsize=9)
    plt.tight_layout()
    plt.close(fig)
    return fig
