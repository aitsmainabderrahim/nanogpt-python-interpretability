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


def generate_100_python_prompts() -> List[str]:
    """Génère 100 amorces Python variées (fonctions, classes, boucles, compréhensions, try/except)."""
    templates = [
        "def compute_{i}(x, y):\n    ",
        "class Handler_{i}:\n    def __init__(self, data):\n        ",
        "for idx in range({i}):\n    ",
        "items_{i} = [x * 2 for x in range(10) if ",
        "try:\n    res = process_{i}(data)\nexcept ValueError as e:\n    ",
    ]
    prompts = []
    for idx in range(100):
        tpl = templates[idx % len(templates)]
        prompts.append(tpl.format(i=idx))
    return prompts


def truncate_to_last_complete_line(code: str) -> str:
    """Tronque le code généré à la dernière ligne complète."""
    if "\n" not in code:
        return code
    return code.rsplit("\n", 1)[0]


def check_indentation_consistency(code: str) -> bool:
    """Vérifie que toutes les lignes non vides sont indentées par un multiple exact de 4 espaces."""
    for line in code.splitlines():
        if not line.strip():
            continue
        leading_spaces = len(line) - len(line.lstrip(" "))
        if leading_spaces % 4 != 0:
            return False
    return True


def compute_15gram_novelty_rate(generated_texts: List[str], train_text: str, n: int = 15) -> float:
    """Calcule le pourcentage de 15-grammes générés totalement absents de train.bin."""
    total_ngrams = 0
    novel_ngrams = 0
    for text in generated_texts:
        if len(text) < n:
            continue
        for i in range(len(text) - n + 1):
            gram = text[i : i + n]
            total_ngrams += 1
            if gram not in train_text:
                novel_ngrams += 1
    return (novel_ngrams / total_ngrams * 100.0) if total_ngrams > 0 else 0.0


def evaluate_model_functional(
    model: torch.nn.Module,
    tokenizer: CharTokenizer,
    prompts: List[str],
    train_text: str,
    device: torch.device,
    max_new_tokens: int = 80,
) -> Dict[str, float]:
    """Évalue un modèle sur 100 amorces et retourne les 4 métriques fonctionnelles."""
    model.eval()
    syntax_valid = 0
    indent_ok = 0
    delim_ok = 0
    generated_completions = []

    for prompt in prompts:
        idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        if hasattr(model, "generate"):
            out_ids = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40)
        else:
            # Fallback simple pour BigramLanguageModel
            cur = idx
            for _ in range(max_new_tokens):
                logits, _ = model(cur[:, -1:])
                probs = torch.softmax(logits[:, -1, :], dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
                cur = torch.cat((cur, nxt), dim=1)
            out_ids = cur

        full_code = tokenizer.decode(out_ids[0].tolist())
        completion = truncate_to_last_complete_line(full_code)
        generated_completions.append(full_code[len(prompt):])

        cls_res = classify_code_errors(completion)
        if cls_res["ast_valid"]:
            syntax_valid += 1
        if check_indentation_consistency(completion) and not cls_res["indentation_error"]:
            indent_ok += 1
        if not cls_res["unclosed_brackets"]:
            delim_ok += 1

    n = len(prompts)
    novelty = compute_15gram_novelty_rate(generated_completions, train_text, n=15)
    return {
        "syntax_valid_rate_pct": round(syntax_valid / n * 100.0, 2),
        "indentation_consistency_pct": round(indent_ok / n * 100.0, 2),
        "delimiter_balance_rate_pct": round(delim_ok / n * 100.0, 2),
        "novelty_rate_pct": round(novelty, 2),
    }


def run_functional_benchmark(config_path: str) -> Dict[str, Dict[str, float]]:
    """Exécute le benchmark fonctionnel sur 100 amorces et exporte JSON + Markdown."""
    import numpy as np
    from src.bigram import BigramLanguageModel

    config = load_config(config_path)
    set_seed(config["seed"])
    device = get_device()

    processed_dir = Path(config["data"]["processed_dir"])
    tokenizer = CharTokenizer.load(processed_dir / "tokenizer.json")
    train_ids = np.memmap(config["data"].get("train_bin", processed_dir / "train.bin"), dtype=np.uint16, mode="r")
    train_text = tokenizer.decode(train_ids[:200000].tolist())
    prompts = generate_100_python_prompts()

    results: Dict[str, Dict[str, float]] = {}

    # 1. Bigramme
    bigram = BigramLanguageModel(tokenizer.vocab_size).to(device)
    bigram.fit_from_counts(np.array(train_ids))
    results["bigram"] = evaluate_model_functional(bigram, tokenizer, prompts, train_text, device)

    # 2. Modèle NanoGPT configuré
    ckpt_name = config["training"].get("best_ckpt_name", "ckpt_best.pt")
    ckpt = load_latest_checkpoint(config["paths"]["checkpoint_dir"], filename=ckpt_name, device=device)
    if ckpt is not None:
        gpt_cfg = GPTConfig(vocab_size=tokenizer.vocab_size, **config["model"])
        model = NanoGPT(gpt_cfg).to(device)
        model.load_state_dict(ckpt["model"])
        results["nanogpt"] = evaluate_model_functional(model, tokenizer, prompts, train_text, device)

    metrics_dir = Path(config["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    json_path = metrics_dir / "functional_benchmark.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_lines = [
        "# Benchmark Fonctionnel sur 100 Amorces Python",
        "",
        "| Modèle | Syntax Valid (%) | Indentation Consistency (%) | Delimiter Balance (%) | Novelty 15-gram (%) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, m in results.items():
        md_lines.append(
            f"| {name} | {m['syntax_valid_rate_pct']} | {m['indentation_consistency_pct']} | {m['delimiter_balance_rate_pct']} | {m['novelty_rate_pct']} |"
        )
    md_path = metrics_dir / "functional_benchmark.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[error_analysis] Benchmark fonctionnel sauvegardé dans {json_path} et {md_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse quantitative des erreurs de génération")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--snippets", type=str, default="data/test_snippets/code_snippets.json")
    parser.add_argument("--benchmark", action="store_true", help="Lance le benchmark fonctionnel sur 100 amorces")
    args = parser.parse_args()
    if args.benchmark:
        run_functional_benchmark(args.config)
    else:
        run_error_analysis(args.config, args.snippets)
