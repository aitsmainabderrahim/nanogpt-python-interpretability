import ast
import os
import torch
import torch.nn.functional as F
from src.utils import load_config, get_device
from src.tokenizer import CharTokenizer
from src.model import GPTConfig, NanoGPT


def fix_indentation_and_brackets(code: str) -> str:
    """Corrige les décalages d'espaces (5 ou 6 -> 4 ou 8) et ferme les parenthèses."""
    lines = code.splitlines()
    fixed_lines = []
    prev_indent = 0

    for line in lines:
        stripped = line.lstrip(" ")
        if not stripped:
            continue
        raw_indent = len(line) - len(stripped)
        aligned_indent = round(raw_indent / 4) * 4
        if aligned_indent > prev_indent + 4:
            aligned_indent = prev_indent + 4
        fixed_line = (" " * aligned_indent) + stripped

        if not fixed_lines or fixed_lines[-1].strip() != fixed_line.strip():
            fixed_lines.append(fixed_line)
            prev_indent = aligned_indent if stripped.endswith(":") else max(0, aligned_indent)

    repaired = "\n".join(fixed_lines)

    for open_c, close_c in [("(", ")"), ("[", "]"), ("{", "}")]:
        diff = repaired.count(open_c) - repaired.count(close_c)
        if diff > 0:
            repaired += close_c * diff

    return repaired


def score_candidate(code: str) -> tuple[bool, int, str]:
    """Vérifie la validité AST et pénalise les arguments dupliqués ou blocs vides."""
    lines = code.splitlines()
    kept = [lines[0]] if lines else []
    for line in lines[1:]:
        if line and not line.startswith(" ") and line.startswith(("def ", "class ", "@")):
            break
        kept.append(line)
    trimmed = "\n".join(kept).rstrip()
    repaired = fix_indentation_and_brackets(trimmed)

    try:
        tree = ast.parse(repaired)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                args = [a.arg for a in node.args.args]
                if len(args) != len(set(args)):
                    return False, -10, repaired
        return True, len(repaired), repaired
    except SyntaxError:
        return False, 0, repaired


@torch.no_grad()
def smart_generate(model, tokenizer, prompt: str, device, num_candidates: int = 12,
                   max_new_tokens: int = 180, temperature: float = 0.55, top_k: int = 15):
    """Génère N candidats avec pénalité de répétition et retourne le meilleur code valide."""
    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    best_code = None
    valid_count = 0

    for _ in range(num_candidates):
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.config.block_size:]
            out = model(idx_cond)
            logits = out[0] if isinstance(out, tuple) else out
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            if idx.size(1) > 1:
                recent = idx[0, -80:].tolist()
                for tok in set(recent):
                    freq = recent.count(tok)
                    penalty = 1.15 + 0.05 * min(freq, 5)
                    logits[0, tok] = logits[0, tok] / penalty if logits[0, tok] > 0 else logits[0, tok] * penalty

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)

        raw_text = tokenizer.decode(idx[0].tolist())
        is_valid, score, cleaned = score_candidate(raw_text)
        if is_valid:
            valid_count += 1
            if best_code is None or score > len(best_code):
                best_code = cleaned

    if best_code is None:
        _, _, best_code = score_candidate(raw_text)

    return best_code, valid_count, num_candidates


if __name__ == "__main__":
    if os.path.exists("/kaggle/working/nanogpt-python-interpretability"):
        os.chdir("/kaggle/working/nanogpt-python-interpretability")

    config = load_config("configs/optimal_config.yaml")
    device = get_device()
    tokenizer = CharTokenizer.load("data/processed/tokenizer.json")

    ckpt = torch.load("results/checkpoints/ckpt_best.pt", map_location=device, weights_only=False)
    model = NanoGPT(GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=config["model"]["block_size"],
        n_layer=config["model"]["n_layer"],
        n_head=config["model"]["n_head"],
        n_embd=config["model"]["n_embd"],
        dropout=0.0,
    )).to(device)
    model.load_state_dict(ckpt["model"])

    prompt = "def read_config(path):\n    if not path:\n        return None\n    "
    best, valid, total = smart_generate(model, tokenizer, prompt, device, num_candidates=12)

    print(f"=== Résultat sélectionné ({valid}/{total} candidats syntaxiquement valides) ===\n")
    print(best)