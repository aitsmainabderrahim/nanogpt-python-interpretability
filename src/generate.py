"""
Génération de code Python à partir d'un prompt texte avec nanoGPT entraîné.
"""

import argparse
from pathlib import Path

import torch

from src.model import GPTConfig, NanoGPT
from src.tokenizer import CharTokenizer
from src.utils import get_device, load_config, load_latest_checkpoint, set_seed


def generate_code(
    config_path: str,
    prompt: str = "def ",
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    config = load_config(config_path)
    set_seed(config["seed"])
    device = get_device()

    processed_dir = Path(config["data"]["processed_dir"])
    tokenizer = CharTokenizer.load(processed_dir / "tokenizer.json")
    ckpt = load_latest_checkpoint(config["paths"]["checkpoint_dir"], filename="ckpt_best.pt", device=device)
    if ckpt is None:
        raise FileNotFoundError("Aucun checkpoint 'ckpt_best.pt' trouvé.")

    gpt_cfg = GPTConfig(vocab_size=tokenizer.vocab_size, **config["model"])
    model = NanoGPT(gpt_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out_ids = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(out_ids[0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Génération de code Python avec nanoGPT")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--prompt", type=str, default="def fibonacci(n):\n    ")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    generated = generate_code(args.config, args.prompt, args.max_tokens, args.temperature, args.top_k)
    print(generated)
