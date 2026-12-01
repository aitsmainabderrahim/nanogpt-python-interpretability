"""
Modèle Bigramme de référence (baseline) pour l'évaluation quantitative (perplexité).
Estime la probabilité P(x_{t+1} | x_t) directement par comptage avec lissage de Laplace.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    """Modèle bigramme tabulaire PyTorch compatible avec la même interface que NanoGPT."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        logits = self.token_embedding_table(idx)  # (B, T, vocab_size)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def fit_from_counts(self, train_ids: np.ndarray, smoothing: float = 1.0) -> None:
        """Estime analytiquement les log-probabilités bigrammes par comptage + lissage de Laplace."""
        counts = np.full((self.vocab_size, self.vocab_size), smoothing, dtype=np.float64)
        # Comptage vectorisé des paires (x_t, x_{t+1})
        np.add.at(counts, (train_ids[:-1], train_ids[1:]), 1.0)
        probs = counts / counts.sum(axis=1, keepdims=True)
        log_probs = np.log(probs)
        self.token_embedding_table.weight.copy_(torch.tensor(log_probs, dtype=torch.float32))
