"""
Module d'interprétabilité Attention :
- Extraction des cartes d'attention sur des extraits de code Python
- Calcul de métriques de profilage des têtes (entropie de Shannon, score diagonal/positionnel,
  score d'attention sur les retours à la ligne / indentation)
- Visualisation des cartes d'attention.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from src.model import NanoGPT
from src.tokenizer import CharTokenizer


@torch.no_grad()
def extract_attention_maps(
    model: NanoGPT,
    tokenizer: CharTokenizer,
    code_snippet: str,
    device: torch.device,
) -> Tuple[List[str], List[torch.Tensor]]:
    """Extrait les matrices d'attention (1, n_head, T, T) pour chaque couche."""
    model.eval()
    ids = tokenizer.encode(code_snippet)
    tokens = [repr(c)[1:-1] if c in ("\n", "\t", " ") else c for c in code_snippet]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, _, attentions = model(x, return_attentions=True)
    return tokens, [att[0].cpu() for att in attentions]


def compute_head_metrics(att_matrix: torch.Tensor, tokens: List[str]) -> Dict[str, float]:
    """
    Calcule des métriques de profilage pour une tête d'attention (T, T) :
    - entropy : entropie moyenne des distributions d'attention (plus faible = tête plus focalisée)
    - prev_token_score : attention moyenne portée au token immédiatement précédent (t-1)
    - newline_score : attention moyenne portée aux caractères de saut de ligne ('\\n')
    """
    att = att_matrix.numpy()
    T = att.shape[0]
    eps = 1e-9
    entropy = -np.sum(att * np.log(att + eps), axis=-1).mean()

    # Score "previous token" (sous-diagonale k=-1)
    if T > 1:
        prev_token_score = float(np.mean(np.diag(att, k=-1)))
    else:
        prev_token_score = 0.0

    # Score d'attention sur les retours à la ligne
    nl_indices = [i for i, tok in enumerate(tokens) if tok in ("\\n", "\n")]
    if nl_indices:
        newline_score = float(att[:, nl_indices].sum(axis=-1).mean())
    else:
        newline_score = 0.0

    return {
        "entropy": float(entropy),
        "prev_token_score": prev_token_score,
        "newline_score": newline_score,
    }


def profile_all_heads(
    attentions: List[torch.Tensor],
    tokens: List[str],
) -> List[Dict[str, float]]:
    """Profile toutes les têtes de toutes les couches."""
    profiles = []
    for layer_idx, layer_att in enumerate(attentions):
        n_head = layer_att.shape[0]
        for head_idx in range(n_head):
            metrics = compute_head_metrics(layer_att[head_idx], tokens)
            metrics["layer"] = layer_idx
            metrics["head"] = head_idx
            profiles.append(metrics)
    return profiles


def plot_attention_head(
    att_matrix: torch.Tensor,
    tokens: List[str],
    layer_idx: int,
    head_idx: int,
    save_path: Optional[Path] = None,
) -> None:
    """Affiche et sauvegarde la heatmap d'attention pour une tête donnée."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        att_matrix.numpy(),
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        square=True,
    )
    plt.title(f"Carte d'attention — Couche {layer_idx}, Tête {head_idx}")
    plt.xlabel("Clés (Tokens source)")
    plt.ylabel("Requêtes (Tokens cible)")
    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()
