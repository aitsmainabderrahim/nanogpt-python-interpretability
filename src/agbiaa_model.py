"""Inference compatible with Agbiaa/nanoGPT_char_level, src/model.py (067763d)."""
import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads, window):
        super().__init__()
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.heads = heads
        self.register_buffer("mask", torch.ones(1, 1, window, window).tril())

    def forward(self, x, capture):
        b, t, width = x.shape
        q, k, v = (u.reshape(b, t, self.heads, -1).transpose(1, 2)
                   for u in self.qkv(x).chunk(3, dim=-1))
        scores = (q @ k.transpose(-1, -2)) / (q.size(-1) ** 0.5)
        weights = scores.masked_fill(self.mask[:, :, :t, :t] == 0, -torch.inf).softmax(-1)
        y = (weights @ v).transpose(1, 2).reshape(b, t, width)
        return self.proj(y), weights if capture else None


class Block(nn.Module):
    def __init__(self, width, heads, window):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.attn = Attention(width, heads, window)
        self.ln2 = nn.LayerNorm(width)
        self.ffn = nn.Module()
        self.ffn.net = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                     nn.Linear(4 * width, width))

    def forward(self, x, capture):
        delta, weights = self.attn(self.ln1(x), capture)
        x = x + delta
        return x + self.ffn.net(self.ln2(x)), weights


class CharGPT(nn.Module):
    """Dropout is inactive during inference. Embeddings and output are independent."""
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(Block(n_embd, n_head, block_size) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, ids, layer=None):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        for i, block in enumerate(self.blocks):
            x, weights = block(x, i == layer)
            if i == layer:
                return weights
        return self.lm_head(self.ln_f(x[:, -1:]))
