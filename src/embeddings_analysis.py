"""
Module d'interprétabilité des Embeddings :
- Extraction de la matrice d'embeddings des tokens (wte)
- Similarité cosinus entre caractères (ex. parenthèses, mots-clés, opérateurs)
- Projection 2D par PCA et t-SNE pour visualiser l'organisation géométrique.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.model import NanoGPT
from src.tokenizer import CharTokenizer


def get_token_embeddings(model: NanoGPT) -> np.ndarray:
    """Extrait la matrice d'embeddings (vocab_size, n_embd) en numpy."""
    return model.transformer.wte.weight.detach().cpu().numpy()


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Calcule la matrice de similarité cosinus (vocab_size, vocab_size)."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
    normed = embeddings / norms
    return normed @ normed.T


def most_similar_chars(
    char: str,
    tokenizer: CharTokenizer,
    sim_matrix: np.ndarray,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Retourne les top_k caractères les plus proches d'un caractère donné."""
    idx = tokenizer.stoi.get(char, tokenizer.unk_id)
    sims = sim_matrix[idx]
    top_indices = np.argsort(-sims)[1 : top_k + 1]
    return [(tokenizer.itos[i], float(sims[i])) for i in top_indices]


def project_embeddings_2d(
    embeddings: np.ndarray,
    method: str = "pca",
    seed: int = 42,
) -> np.ndarray:
    """Projette les embeddings en 2D via PCA ou t-SNE."""
    if method.lower() == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(embeddings)
    if method.lower() == "tsne":
        perplexity = min(30, max(2, embeddings.shape[0] - 1))
        return TSNE(n_components=2, perplexity=perplexity, random_state=seed).fit_transform(embeddings)
    raise ValueError(f"Méthode inconnue : {method}. Utilisez 'pca' ou 'tsne'.")


def plot_embeddings_2d(
    coords: np.ndarray,
    tokenizer: CharTokenizer,
    title: str = "Projection 2D des embeddings de caractères",
    save_path: Optional[Path] = None,
) -> None:
    """Affiche et sauvegarde la projection 2D avec étiquettes de caractères."""
    plt.figure(figsize=(12, 9))
    plt.scatter(coords[:, 0], coords[:, 1], alpha=0.6, s=40)
    for idx, (x, y) in enumerate(coords):
        ch = tokenizer.itos[idx]
        if ch in ("\n", "\t", " "):
            label = repr(ch)[1:-1]
        elif 32 <= ord(ch) <= 126:
            label = ch
        else:
            continue
        plt.annotate(label, (x, y), fontsize=9, alpha=0.85)
    plt.title(title)
    plt.xlabel("Composante 1")
    plt.ylabel("Composante 2")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()
