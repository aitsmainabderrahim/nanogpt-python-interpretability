"""
Module d'Ablation de têtes d'attention (Interprétabilité causale) :
Mesure la dégradation de la perte (delta_loss) et de la perplexité lorsqu'on
désactive (zero-ablation) chaque tête individuellement.
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from src.model import NanoGPT
from src.train import get_batch


@torch.no_grad()
def evaluate_with_ablation(
    model: NanoGPT,
    test_data: np.memmap,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
    ablate_config: Optional[Dict[int, List[int]]] = None,
) -> float:
    """Calcule la perte moyenne sur test_data (test.bin) avec une configuration d'ablation donnée."""
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        X, Y = get_batch(test_data, block_size, batch_size, device)
        _, loss, _ = model(X, Y, ablate_config=ablate_config)
        losses[k] = loss.item()
    return losses.mean().item()


def run_systematic_head_ablation(
    model: NanoGPT,
    test_data: np.memmap,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> np.ndarray:
    """
    Effectue une ablation systématique de chaque tête (couche l, tête h) sur test.bin
    et retourne une matrice (n_layer, n_head) des deltas de perte (loss_ablated - loss_base).
    """
    base_loss = evaluate_with_ablation(model, test_data, block_size, batch_size, eval_iters, device, ablate_config=None)
    n_layer = model.config.n_layer
    n_head = model.config.n_head
    delta_matrix = np.zeros((n_layer, n_head), dtype=np.float32)

    for layer_idx in range(n_layer):
        for head_idx in range(n_head):
            abl_loss = evaluate_with_ablation(
                model,
                test_data,
                block_size,
                batch_size,
                eval_iters,
                device,
                ablate_config={layer_idx: [head_idx]},
            )
            delta_matrix[layer_idx, head_idx] = abl_loss - base_loss

    return delta_matrix


def plot_ablation_heatmap(
    delta_matrix: np.ndarray,
    save_path: Optional[Path] = None,
) -> None:
    """Visualise l'impact causal (delta_loss) de chaque tête sous forme de heatmap."""
    plt.figure(figsize=(10, 6))
    sns.heatmap(
        delta_matrix,
        annot=True,
        fmt=".4f",
        cmap="Reds",
        xticklabels=[f"H{i}" for i in range(delta_matrix.shape[1])],
        yticklabels=[f"L{i}" for i in range(delta_matrix.shape[0])],
    )
    plt.title("Impact causal de l'ablation par tête (Δ Loss sur Validation)")
    plt.xlabel("Tête d'attention")
    plt.ylabel("Couche Transformer")
    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def run_progressive_pruning(
    model: NanoGPT,
    delta_matrix: np.ndarray,
    test_data: np.memmap,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
    ratios: Optional[List[float]] = None,
    save_path: Optional[Path] = Path("results/figures/progressive_pruning_curve.png"),
) -> List[Dict[str, float]]:
    """
    Masque cumulativement les têtes ayant le plus faible ΔLoss (10%, 20%, 30%, 50%, 70%, 85%),
    mesure la perplexité résultante sur test.bin et trace la courbe d'élagage progressif.
    """
    import math

    if ratios is None:
        ratios = [0.0, 0.10, 0.20, 0.30, 0.50, 0.70, 0.85]

    n_layer, n_head = delta_matrix.shape
    total_heads = n_layer * n_head

    # Trier toutes les têtes par ΔLoss croissant (les moins importantes en premier)
    flat_heads = [
        (float(delta_matrix[l, h]), l, h)
        for l in range(n_layer)
        for h in range(n_head)
    ]
    flat_heads.sort(key=lambda item: item[0])

    results: List[Dict[str, float]] = []
    for ratio in ratios:
        k = int(round(ratio * total_heads))
        ablate_cfg: Dict[int, List[int]] = {}
        for _, l, h in flat_heads[:k]:
            ablate_cfg.setdefault(l, []).append(h)

        loss = evaluate_with_ablation(
            model, test_data, block_size, batch_size, eval_iters, device,
            ablate_config=ablate_cfg if k > 0 else None,
        )
        ppl = math.exp(loss)
        results.append({"pruned_ratio": ratio, "pruned_heads": k, "test_loss": loss, "test_ppl": ppl})

    if save_path is not None:
        plt.figure(figsize=(8, 5))
        xs = [r["pruned_ratio"] * 100 for r in results]
        ys = [r["test_ppl"] for r in results]
        plt.plot(xs, ys, marker="o", linewidth=2)
        plt.title("Élagage progressif des têtes d'attention (test.bin)")
        plt.xlabel("Pourcentage de têtes masquées (%)")
        plt.ylabel("Perplexité (PPL)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()

    return results
