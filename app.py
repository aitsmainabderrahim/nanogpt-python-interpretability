import ast
import builtins
import math
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

# ==============================================================================
# 1. CONFIGURATION ET CHARGEMENT DES ARTEFACTS BPE 27.54M
# ==============================================================================
CKPT_PATH = Path("models_v2/ckpt_best_30m.pt")
TOK_PATH = Path("models_v2/tokenizer_bpe_4096.json")

device = "cuda" if torch.cuda.is_available() else "cpu"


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
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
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


tokenizer = Tokenizer.from_file(str(TOK_PATH))
ckpt = torch.load(CKPT_PATH, map_location=device)
config = GPTConfig(**ckpt["config"])
model = NanoGPT(config).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
VAL_PPL = math.exp(ckpt["val_loss"])
ITER_NUM = ckpt["iter_num"]


# ==============================================================================
# 2. RÉPARATION SYNTAXIQUE AST & ANALYSE DE PORTÉE (VARIABLES NON DÉFINIES)
# ==============================================================================
PYTHON_BUILTINS = set(dir(builtins)) | {
    "self", "cls", "True", "False", "None", "__name__", "__file__"
}


def trim_to_current_scope(raw_code: str) -> str:
    """Coupe proprement la génération avant la déclaration d'une nouvelle fonction/classe top-level."""
    lines = raw_code.splitlines()
    if not lines:
        return raw_code
    kept = [lines[0]]
    for line in lines[1:]:
        stripped = line.strip()
        if (line.startswith(("def ", "class ", "# ===")) or stripped.startswith("@")) and len(kept) >= 2:
            break
        kept.append(line)
    return "\n".join(kept).rstrip()


def fix_indentation_and_brackets(code: str) -> str:
    """Normalise l'indentation modulo 4, supprime les délimiteurs en excès et ferme ceux ouverts."""
    lines = code.splitlines()
    fixed_lines = []
    for line in lines:
        if not line.strip():
            fixed_lines.append("")
            continue
        leading = len(line) - len(line.lstrip(" "))
        norm_indent = " " * (round(leading / 4) * 4)
        fixed_lines.append(norm_indent + line.lstrip(" "))

    repaired = "\n".join(fixed_lines).rstrip()

    # Équilibrage des parenthèses, crochets et accolades (hors chaînes simples)
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}
    stack = []
    out_chars = []
    in_str = None

    for ch in repaired:
        if ch in ("'", '"'):
            if in_str == ch:
                in_str = None
            elif in_str is None:
                in_str = ch
            out_chars.append(ch)
        elif in_str is not None:
            out_chars.append(ch)
        elif ch in pairs:
            stack.append(pairs[ch])
            out_chars.append(ch)
        elif ch in closing:
            if stack and stack[-1] == ch:
                stack.pop()
                out_chars.append(ch)
        else:
            out_chars.append(ch)

    repaired = "".join(out_chars).rstrip()
    if stack:
        repaired += "".join(reversed(stack))
    if repaired.endswith(":"):
        repaired += "\n        pass"
    return repaired


def count_undefined_vars(tree: ast.AST) -> tuple[int, list[str]]:
    """Détecte les variables lues (ast.Load) qui n'ont jamais été définies dans la portée."""
    defined = set(PYTHON_BUILTINS)
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.alias):
            defined.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Param)):
            defined.add(node.id)

    undef_list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in defined and node.id not in undef_list:
                undef_list.append(node.id)
    return len(undef_list), undef_list


def score_candidate(code: str, prompt_len: int) -> tuple[float, int, list[str]]:
    """Évalue un candidat : syntaxe AST + richesse structurelle - pénalité variables fantômes."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return -1e9, 0, []

    gen_part = code[prompt_len:].strip()
    if not gen_part:
        return -1e9, 0, []

    lines = [l.strip() for l in gen_part.splitlines() if l.strip() and not l.strip().startswith("#")]
    if not lines:
        return -1e9, 0, []

    undef_count, undef_names = count_undefined_vars(tree)
    ast_nodes = sum(1 for _ in ast.walk(tree))
    score = float(ast_nodes) + 3.5 * len(lines) - 25.0 * undef_count

    if len(lines) == 1 and lines[0].startswith(("return None", "pass")):
        score -= 12.0
    return score, undef_count, undef_names


# ==============================================================================
# 3. GÉNÉRATION PARALLÈLE BATCH (BEST-OF-N) & RÉGLAGE AUTO
# ==============================================================================
def auto_select_params(prompt: str):
    lines = [l for l in prompt.splitlines() if l.strip()]
    if len(lines) >= 3:
        return 0.50, 18, 8, 75
    return 0.58, 22, 8, 85


@torch.no_grad()
def generate_batch_bpe(prompt: str, max_new_tokens: int, n_candidates: int,
                       temperature: float, top_k: int) -> tuple[str, str]:
    prompt_ids = tokenizer.encode(prompt).ids
    idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).repeat(n_candidates, 1)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -config.block_size:]
        logits = model(idx_cond)[:, -1, :] / max(temperature, 1e-5)

        recent = idx[:, -45:]
        for b in range(n_candidates):
            vals, counts = torch.unique(recent[b], return_counts=True)
            pen = 1.15 + 0.05 * torch.clamp(counts.float(), max=5.0)
            logits[b, vals] = torch.where(logits[b, vals] > 0, logits[b, vals] / pen, logits[b, vals] * pen)

        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")

        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_tok), dim=1)

    scored = []
    valid_count = 0
    for row in idx.tolist():
        raw_text = tokenizer.decode(row)
        trimmed = trim_to_current_scope(raw_text)
        repaired = fix_indentation_and_brackets(trimmed)
        sc, u_cnt, u_names = score_candidate(repaired, len(prompt))
        if sc > -1e8:
            valid_count += 1
        scored.append((sc, repaired, u_cnt, u_names))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_code, best_undef, undef_names = scored[0]

    if best_score > -1e8:
        var_msg = "0 variable non définie" if best_undef == 0 else f"{best_undef} var(s) externe(s): {', '.join(undef_names)}"
        diag = f"✅ Syntaxe VALIDE (ast.parse OK) — {valid_count}/{n_candidates} candidats valides | {var_msg}"
    else:
        diag = f"⚠️ Syntaxe partielle (0/{n_candidates} valides) — Affichage du meilleur candidat brut"
    return best_code, diag


# ==============================================================================
# 4. INTERPRÉTABILITÉ GRANULAIRE : 8 COUCHES × 8 TÊTES (HOOK PYTORCH)
# ==============================================================================
@torch.no_grad()
def plot_attention_map(code_text: str, layer_choice: str, head_choice: str):
    layer_idx = int(layer_choice.split()[-1]) - 1
    enc = tokenizer.encode(code_text)
    ids = enc.ids[:64]
    if len(ids) < 2:
        ids = tokenizer.encode("def f(x): return x").ids

    tokens_lbl = [
        tokenizer.decode([tid]).replace("\n", "↵").replace(" ", "·") or "<tok>"
        for tid in ids
    ]
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    captured = {}
    target_attn = model.transformer.h[layer_idx].attn

    def hook_fn(module, inp, out):
        B, T, C = inp[0].size()
        q, k, _ = module.c_attn(inp[0]).split(module.n_embd, dim=2)
        nh = module.n_head
        hs = C // nh
        q = q.view(B, T, nh, hs).transpose(1, 2)
        k = k.view(B, T, nh, hs).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs))
        mask = torch.tril(torch.ones(T, T, device=device)).view(1, 1, T, T)
        att = att.masked_fill(mask == 0, float("-inf"))
        captured["att"] = F.softmax(att, dim=-1)[0].cpu().numpy()

    handle = target_attn.register_forward_hook(hook_fn)
    model(x)
    handle.remove()

    att_heads = captured["att"]  # (8, T, T)
    if head_choice == "Moyenne (8 têtes)":
        mat = att_heads.mean(axis=0)
    else:
        h_idx = int(head_choice.split()[-1]) - 1
        mat = att_heads[h_idx]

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
    ax.set_xticklabels([tokens_lbl[i] for i in ticks], rotation=60, ha="right", color="#e2e8f0", fontsize=8)
    ax.set_yticklabels([tokens_lbl[i] for i in ticks], color="#e2e8f0", fontsize=8)

    ax.set_title(
        f"Attention Causale BPE — {layer_choice} | {head_choice} (Entropie = {entropy:.2f} bits)",
        color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10
    )
    ax.set_xlabel("Tokens Clés (Key — contexte passé)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Tokens Requêtes (Query — position prédite)", color="#94a3b8", fontsize=9)
    plt.tight_layout()
    return fig


# ==============================================================================
# 5. INTERFACE GRADIO COMPLÈTE
# ==============================================================================
def run_pipeline(prompt, auto_mode, temp, top_k, n_cand, max_toks, layer_choice, head_choice):
    if not prompt.strip():
        prompt = "def to_bytes(data, encoding='utf-8'):\n    if isinstance(data, bytes):\n        return data\n"
    if auto_mode:
        temp, top_k, n_cand, max_toks = auto_select_params(prompt)
    code_out, diag = generate_batch_bpe(prompt, int(max_toks), int(n_cand), float(temp), int(top_k))
    diag_full = f"{diag} | Paramètres: T={temp:.2f}, K={int(top_k)}, N={int(n_cand)}"
    fig = plot_attention_map(code_out, layer_choice, head_choice)
    return code_out, diag_full, fig


def update_attention_only(code_out, layer_choice, head_choice):
    if not code_out or not code_out.strip():
        return None
    return plot_attention_map(code_out, layer_choice, head_choice)


EXAMPLES = [
    ["def to_bytes(data, encoding='utf-8'):\n    if isinstance(data, bytes):\n        return data\n"],
    ["def parse_headers(lines):\n    headers = {}\n    for line in lines:\n"],
    ["def safe_int(value, default=0):\n    try:\n"],
    ["def ensure_dir(path):\n    import os\n    if not os.path.exists(path):\n"],
    ["class BufferReader:\n    def __init__(self, stream, size=1024):\n"],
]

with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), title="nanoGPT BPE 27.54M") as demo:
    gr.Markdown(
        f"## 🐍 nanoGPT BPE ({sum(p.numel() for p in model.parameters())/1e6:.2f}M) — Génération Python & Interprétabilité\n"
        f"Modèle entraîné *from scratch* (**Iter {ITER_NUM}**, **Val PPL = {VAL_PPL:.2f}**, vocabulaire **BPE 4 096 sous-mots**) "
        f"avec **réparation syntaxique AST**, **filtre de variables non définies** et **inspection granulaire 8 couches × 8 têtes**."
    )

    with gr.Row():
        with gr.Column(scale=1):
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
            diag_box = gr.Textbox(label="Diagnostic du compilateur & Analyse de portée AST", interactive=False)

            with gr.Row():
                layer_dd = gr.Dropdown(
                    choices=[f"Couche {i}" for i in range(1, 9)],
                    value="Couche 8",
                    label="Couche Transformer (1..8)",
                )
                head_dd = gr.Dropdown(
                    choices=["Moyenne (8 têtes)"] + [f"Tête {i}" for i in range(1, 9)],
                    value="Moyenne (8 têtes)",
                    label="Tête d'attention (Moyenne ou 1..8)",
                )

            attn_plot = gr.Plot(label="Carte d'attention réelle BPE (Couche & Tête sélectionnées)")

    run_btn.click(
        fn=run_pipeline,
        inputs=[prompt_box, auto_chk, temp_sl, topk_sl, ncand_sl, maxtok_sl, layer_dd, head_dd],
        outputs=[code_out_box, diag_box, attn_plot],
    )
    layer_dd.change(fn=update_attention_only, inputs=[code_out_box, layer_dd, head_dd], outputs=[attn_plot])
    head_dd.change(fn=update_attention_only, inputs=[code_out_box, layer_dd, head_dd], outputs=[attn_plot])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)