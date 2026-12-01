"""
Évaluation quantitative : calcul de la perte (cross-entropy) et de la perplexité
de nanoGPT comparée au modèle Bigramme de référence.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.bigram import BigramLanguageModel
from src.model import GPTConfig, NanoGPT
from src.tokenizer import CharTokenizer
from src.train import estimate_loss
from src.utils import get_device, load_config, load_latest_checkpoint, set_seed


def evaluate(config_path: str) -> dict:
    config = load_config(config_path)
    set_seed(config["seed"])
    device = get_device()

    processed_dir = Path(config["data"]["processed_dir"])
    tokenizer = CharTokenizer.load(processed_dir / "tokenizer.json")
    train_data = np.memmap(config["data"].get("train_bin", processed_dir / "train.bin"), dtype=np.uint16, mode="r")
    test_data = np.memmap(config["data"].get("test_bin", processed_dir / "test.bin"), dtype=np.uint16, mode="r")

    # 1. Évaluation du modèle Bigramme de référence exclusivement sur test.bin
    bigram = BigramLanguageModel(tokenizer.vocab_size).to(device)
    bigram.fit_from_counts(np.array(train_data))
    bigram_losses = estimate_loss(
        bigram, train_data, test_data, config["model"]["block_size"], config["training"]["batch_size"], config["training"]["eval_iters"], device
    )

    # 2. Évaluation de nanoGPT (meilleur checkpoint) exclusivement sur test.bin
    ckpt = load_latest_checkpoint(config["paths"]["checkpoint_dir"], filename="ckpt_best.pt", device=device)
    if ckpt is None:
        raise FileNotFoundError("Aucun checkpoint 'ckpt_best.pt' trouvé. Lancez d'abord src/train.py.")

    gpt_cfg = GPTConfig(vocab_size=tokenizer.vocab_size, **config["model"])
    model = NanoGPT(gpt_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    gpt_losses = estimate_loss(
        model, train_data, test_data, gpt_cfg.block_size, config["training"]["batch_size"], config["training"]["eval_iters"], device
    )

    results = {
        "eval_split": "test.bin",
        "bigram": {
            "train_loss": bigram_losses["train"],
            "test_loss": bigram_losses["val"],
            "test_perplexity": math.exp(bigram_losses["val"]),
        },
        "nanogpt": {
            "train_loss": gpt_losses["train"],
            "test_loss": gpt_losses["val"],
            "test_perplexity": math.exp(gpt_losses["val"]),
        },
    }

    out_path = Path(config["paths"]["metrics_dir"]) / "eval_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"[evaluate] Bigramme -> test_loss: {results['bigram']['test_loss']:.4f} | PPL: {results['bigram']['test_perplexity']:.2f}")
    print(f"[evaluate] nanoGPT  -> test_loss: {results['nanogpt']['test_loss']:.4f} | PPL: {results['nanogpt']['test_perplexity']:.2f}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation nanoGPT vs Bigramme")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    args = parser.parse_args()
    evaluate(args.config)
