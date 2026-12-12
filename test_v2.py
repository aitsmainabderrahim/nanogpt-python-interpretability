import ast
import math
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

# ==============================================================================
# 1. CHEMINS VERS LES ARTEFACTS TÉLÉCHARGÉS
# ==============================================================================
CKPT_PATH = Path("models_v2/ckpt_best_30m.pt")
TOK_PATH = Path("models_v2/tokenizer_bpe_4096.json")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Exécution du test sur : {device.upper()}")

# ==============================================================================
# 2. ARCHITECTURE IDENTIQUE À L'ENTRAÎNEMENT KAGGLE
# ==============================================================================
@dataclass(kw_only=True)
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.15
    label_smoothing: float = 0.05
    bias: bool = False

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        hs = C // self.n_head
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.resid_dropout(self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C)))

class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))

class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))

class NanoGPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        return self.lm_head(x[:, [-1], :])

# ==============================================================================
# 3. CHARGEMENT DU CHECKPOINT ET DU TOKENIZER BPE
# ==============================================================================
tokenizer = Tokenizer.from_file(str(TOK_PATH))
ckpt = torch.load(CKPT_PATH, map_location=device)
config = GPTConfig(**ckpt["config"])
model = NanoGPT(config).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

val_ppl = math.exp(ckpt["val_loss"])
print(f"Modèle chargé (Iter {ckpt['iter_num']}, Val PPL = {val_ppl:.2f})\n")

# ==============================================================================
# 4. GÉNÉRATION PARALLÈLE BEST-OF-8 + VALIDATION AST
# ==============================================================================
@torch.no_grad()
def generate_python_bpe(prompt: str, max_new_tokens: int = 80, n_candidates: int = 8,
                        temperature: float = 0.55, top_k: int = 20) -> tuple[str, int]:
    prompt_ids = tokenizer.encode(prompt).ids
    idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).repeat(n_candidates, 1)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -config.block_size:]
        logits = model(idx_cond)[:, -1, :] / temperature

        # Pénalité anti-répétition légère sur les 40 derniers tokens BPE
        recent = idx[:, -40:]
        for b in range(n_candidates):
            vals, counts = torch.unique(recent[b], return_counts=True)
            pen = 1.15 + 0.05 * torch.clamp(counts.float(), max=5.0)
            logits[b, vals] = torch.where(logits[b, vals] > 0, logits[b, vals] / pen, logits[b, vals] * pen)

        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("Inf")
        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_tok), dim=1)

    valid_outputs = []
    for row in idx.tolist():
        text = tokenizer.decode(row)
        # Couper proprement avant la prochaine définition de fonction/classe au niveau 0
        lines = text.splitlines()
        kept = [lines[0]]
        for line in lines[1:]:
            if line.startswith(("def ", "class ", "# ===")) and len(kept) > 2:
                break
            kept.append(line)
        clean_code = "\n".join(kept).rstrip()
        try:
            ast.parse(clean_code)
            valid_outputs.append(clean_code)
        except SyntaxError:
            pass

    best = max(valid_outputs, key=len) if valid_outputs else tokenizer.decode(idx[0].tolist())
    return best, len(valid_outputs)

# ==============================================================================
# 5. TEST SUR 3 AMORCES PYTHON
# ==============================================================================
prompts = [
    "def to_bytes(data, encoding='utf-8'):\n    if isinstance(data, bytes):\n        return data\n",
    "def parse_headers(lines):\n    headers = {}\n    for line in lines:\n",
    "def safe_int(value, default=0):\n    try:\n"
]

for p in prompts:
    print("=" * 60)
    code, n_ok = generate_python_bpe(p)
    print(f"Candidats valides (ast.parse) : {n_ok}/8")
    print("-" * 60)
    print(code)
    print()