"""
Script d'entraînement de nanoGPT avec :
- Reproductibilité stricte (graines fixées)
- Mixed Precision (AMP) compatible GPU T4/P100
- Scheduler Cosine avec Warmup
- Sauvegarde fréquente (toutes les 500 itérations) et reprise automatique après coupure.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from tqdm import tqdm

from src.model import GPTConfig, NanoGPT
from src.tokenizer import CharTokenizer
from src.utils import (
    ensure_dirs,
    get_device,
    load_config,
    load_latest_checkpoint,
    save_checkpoint,
    set_seed,
)


def get_batch(data: np.memmap, block_size: int, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Échantillonne un batch aléatoire (x, y) depuis un fichier binaire memmap."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def get_lr(it: int, warmup_iters: int, lr_decay_iters: int, learning_rate: float, min_lr: float) -> float:
    """Calcul du learning rate avec warmup linéaire puis décroissance cosinus."""
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


@torch.no_grad()
def estimate_loss(
    model: NanoGPT,
    train_data: np.memmap,
    val_data: np.memmap,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> Dict[str, float]:
    """Évalue la perte moyenne sur train et val."""
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data, block_size, batch_size, device)
            _, loss, _ = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(config_path: str, checkpoint_dir: str = None, resume: bool = True) -> None:
    config = load_config(config_path)
    set_seed(config["seed"])
    ensure_dirs(config)
    device = get_device()

    processed_dir = Path(config["data"]["processed_dir"])
    tokenizer = CharTokenizer.load(processed_dir / "tokenizer.json")
    train_data = np.memmap(config["data"].get("train_bin", processed_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(config["data"].get("val_bin", processed_dir / "val.bin"), dtype=np.uint16, mode="r")

    gpt_cfg = GPTConfig(vocab_size=tokenizer.vocab_size, **config["model"])
    model = NanoGPT(gpt_cfg).to(device)
    print(f"[train] Modèle initialisé sur {device} ({model.count_parameters():,} paramètres)")

    t_cfg = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg["learning_rate"],
        betas=(t_cfg["beta1"], t_cfg["beta2"]),
        weight_decay=t_cfg["weight_decay"],
    )
    use_amp = t_cfg.get("use_amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = checkpoint_dir or config["paths"]["checkpoint_dir"]
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    best_ckpt_name = t_cfg.get("best_ckpt_name", "ckpt_best.pt")
    patience = t_cfg.get("early_stopping_patience", 5)
    no_improve_count = 0
    start_iter = 0
    best_val_loss = float("inf")
    history = []

    # Reprise automatique si resume=True et qu'un checkpoint existe
    ckpt = load_latest_checkpoint(ckpt_dir, device=device) if resume else None
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = ckpt["iter_num"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        history = ckpt.get("history", [])
        print(f"[train] Reprise automatique depuis l'itération {start_iter} (best_val_loss={best_val_loss:.4f})")

    pbar = tqdm(range(start_iter, t_cfg["max_iters"]), initial=start_iter, total=t_cfg["max_iters"])
    for iter_num in pbar:
        lr = get_lr(iter_num, t_cfg["warmup_iters"], t_cfg["lr_decay_iters"], t_cfg["learning_rate"], t_cfg["min_lr"])
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if iter_num % t_cfg["eval_interval"] == 0 or iter_num == t_cfg["max_iters"] - 1:
            losses = estimate_loss(model, train_data, val_data, gpt_cfg.block_size, t_cfg["batch_size"], t_cfg["eval_iters"], device)
            history.append({"iter": iter_num, "train_loss": losses["train"], "val_loss": losses["val"], "lr": lr})
            pbar.set_description(f"train {losses['train']:.3f} | val {losses['val']:.3f}")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                no_improve_count = 0
                save_checkpoint(
                    {"model": model.state_dict(), "config": config, "vocab_size": tokenizer.vocab_size, "iter_num": iter_num, "best_val_loss": best_val_loss},
                    ckpt_dir,
                    filename=best_ckpt_name,
                )
            else:
                no_improve_count += 1
                if patience and no_improve_count >= patience:
                    print(f"[train] Early stopping déclenché à l'itération {iter_num} (patience={patience}).")
                    break

        xb, yb = get_batch(train_data, gpt_cfg.block_size, t_cfg["batch_size"], device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            _, loss, _ = model(xb, yb)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        if (iter_num + 1) % t_cfg["save_interval"] == 0 or iter_num == t_cfg["max_iters"] - 1:
            save_checkpoint(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "iter_num": iter_num,
                    "best_val_loss": best_val_loss,
                    "history": history,
                    "config": config,
                    "vocab_size": tokenizer.vocab_size,
                },
                ckpt_dir,
                filename="ckpt_latest.pt",
            )

    metrics_path = Path(config["paths"]["metrics_dir"]) / "training_history.json"
    metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[train] Entraînement terminé. Historique sauvegardé dans {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement nanoGPT char-level")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true", help="Désactive la reprise automatique")
    args = parser.parse_args()
    train(args.config, checkpoint_dir=args.checkpoint_dir, resume=not args.no_resume)
