"""
Analyse quantitative des erreurs syntaxiques générées par nanoGPT :
- Charge le meilleur checkpoint (ckpt_best.pt)
- Génère des complétions à partir des amorces de data/test_snippets/code_snippets.json
- Classe les erreurs : parenthèses/crochets non fermés, erreurs d'indentation,
  syntaxe invalide (ast.parse) et mots-clés corrompus.
- Exporte un rapport JSON et Markdown dans results/metrics/.
"""

import argparse
import ast
import json
import keyword
import re
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, List

import torch

from src.model import GPTConfig, NanoGPT
from src.tokenizer import CharTokenizer
from src.utils import get_device, load_config, load_latest_checkpoint, set_seed

PYTHON_KEYWORDS = set(keyword.kwlist)


def has_unclosed_brackets(code: str) -> bool:
    """Vérifie si le code contient des parenthèses, crochets ou accolades non fermés."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for ch in code:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack[-1] != ch:
                return True
            stack.pop()
    return len(stack) > 0


def find_corrupted_keywords(code: str) -> List[str]:
    """Détecte les identifiants qui ressemblent fortement à un mot-clé Python corrompu (distance d'édition = 1)."""
    tokens = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", code)
    corrupted = []
    for tok in tokens:
        if tok in PYTHON_KEYWORDS or len(tok) < 3:
            continue
        matches = get_close_matches(tok, PYTHON_KEYWORDS, n=1, cutoff=0.8)
        if matches and matches[0] != tok:
            corrupted.append(f"{tok}->{matches[0]}")
    return sorted(set(corrupted))


def classify_code_errors(code: str) -> Dict[str, object]:
    """Classe les erreurs syntaxiques d'un extrait de code généré."""
    unclosed = has_unclosed_brackets(code)
    corrupted_kw = find_corrupted_keywords(code)
    indentation_err = False
    syntax_err = False
    ast_valid = True
    error_msg = None

    try:
        ast.parse(code)
    except IndentationError as e:
        ast_valid = False
        indentation_err = True
        error_msg = str(e)
    except SyntaxError as e:
        ast_valid = False
        syntax_err = True
        error_msg = str(e)

    return {
        "ast_valid": ast_valid,
        "unclosed_brackets": unclosed,
        "indentation_error": indentation_err,
        "syntax_error": syntax_err,
        "corrupted_keywords": corrupted_kw,
        "error_message": error_msg,
    }


def run_error_analysis(
    config_path: str,
    snippets_path: str = "data/test_snippets/code_snippets.json",
    max_new_tokens: int = 120,
    temperature: float = 0.8,
) -> Dict[str, object]:
    """Exécute l'analyse d'erreurs sur toutes les amorces et sauvegarde les rapports JSON et Markdown."""
    config = load_config(config_path)
    set_seed(config["seed"])
    device = get_device()

    processed_dir = Path(config["data"]["processed_dir"])
    tokenizer = CharTokenizer.load(processed_dir / "tokenizer.json")
    ckpt = load_latest_checkpoint(config["paths"]["checkpoint_dir"], filename="ckpt_best.pt", device=device)
    if ckpt is None:
        raise FileNotFoundError("Aucun checkpoint 'ckpt_best.pt' trouvé. Lancez d'abord src/train.py.")

    gpt_cfg = GPTConfig(vocab_size=tokenizer.vocab_size, **config["model"])
    model = NanoGPT(gpt_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    snippets = json.loads(Path(snippets_path).read_text(encoding="utf-8"))["snippets"]

    summary = {
        "total_snippets": len(snippets),
        "ast_valid_count": 0,
        "unclosed_brackets_count": 0,
        "indentation_error_count": 0,
        "syntax_error_count": 0,
        "corrupted_keywords_count": 0,
    }
    details = []

    for item in snippets:
        prompt = item["code"]
        idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        out_ids = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=40)
        generated = tokenizer.decode(out_ids[0].tolist())

        classification = classify_code_errors(generated)
        if classification["ast_valid"]:
            summary["ast_valid_count"] += 1
        if classification["unclosed_brackets"]:
            summary["unclosed_brackets_count"] += 1
        if classification["indentation_error"]:
            summary["indentation_error_count"] += 1
        if classification["syntax_error"]:
            summary["syntax_error_count"] += 1
        if classification["corrupted_keywords"]:
            summary["corrupted_keywords_count"] += 1

        details.append({"id": item["id"], "category": item["category"], **classification})

    report = {"summary": summary, "details": details}
    metrics_dir = Path(config["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    json_path = metrics_dir / "error_analysis.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Rapport d'analyse quantitative des erreurs syntaxiques",
        "",
        f"- **Total d'amorces testées** : {summary['total_snippets']}",
        f"- **Code AST valide** : {summary['ast_valid_count']}",
        f"- **Parenthèses/crochets non fermés** : {summary['unclosed_brackets_count']}",
        f"- **Erreurs d'indentation** : {summary['indentation_error_count']}",
        f"- **Erreurs de syntaxe (`SyntaxError`)** : {summary['syntax_error_count']}",
        f"- **Mots-clés corrompus détectés** : {summary['corrupted_keywords_count']}",
    ]
    md_path = metrics_dir / "error_analysis.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[error_analysis] Rapport sauvegardé dans {json_path} et {md_path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse quantitative des erreurs de génération")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--snippets", type=str, default="data/test_snippets/code_snippets.json")
    args = parser.parse_args()
    run_error_analysis(args.config, args.snippets)
