"""
Tests unitaires pour les hooks d'interprétabilité et l'ablation de nanoGPT.
"""

import torch

from src.model import GPTConfig, NanoGPT


def test_attention_extraction_shapes():
    cfg = GPTConfig(block_size=32, vocab_size=50, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model = NanoGPT(cfg)
    model.eval()

    x = torch.randint(0, 50, (2, 16))
    logits, loss, attentions = model(x, return_attentions=True)

    assert logits.shape == (2, 16, 50)
    assert loss is None
    assert attentions is not None
    assert len(attentions) == 2
    assert attentions[0].shape == (2, 4, 16, 16)
    # Vérifie que chaque ligne d'attention somme à 1.0
    row_sums = attentions[0].sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_head_ablation_changes_output():
    cfg = GPTConfig(block_size=32, vocab_size=50, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model = NanoGPT(cfg)
    model.eval()

    x = torch.randint(0, 50, (1, 12))
    logits_base, _, _ = model(x)
    logits_ablated, _, _ = model(x, ablate_config={0: [0, 1]})

    assert not torch.allclose(logits_base, logits_ablated)
