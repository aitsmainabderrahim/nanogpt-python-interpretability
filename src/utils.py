"""
Utilitaires communs : reproductibilité (graines aléatoires), chargement de config YAML,
gestion du device (CPU/CUDA) et sauvegarde/reprise de checkpoints.
"""

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """Fixe toutes les graines aléatoires pour garantir une reproductibilité à 100%."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> Dict[str, Any]:
    """Charge un fichier de configuration YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    """Retourne le meilleur device disponible (CUDA si présent, sinon CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dirs(config: Dict[str, Any]) -> None:
    """Crée les répertoires nécessaires s'ils n'existent pas."""
    for key in ("raw_dir", "processed_dir"):
        Path(config["data"][key]).mkdir(parents=True, exist_ok=True)
    for key in ("checkpoint_dir", "figures_dir", "metrics_dir"):
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    state: Dict[str, Any],
    checkpoint_dir: str,
    filename: str = "ckpt_latest.pt",
) -> Path:
    """Sauvegarde un checkpoint de manière atomique (évite la corruption en cas de coupure)."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target_path = ckpt_dir / filename
    tmp_path = ckpt_dir / f".tmp_{filename}"
    torch.save(state, tmp_path)
    os.replace(tmp_path, target_path)
    return target_path


def load_latest_checkpoint(
    checkpoint_dir: str,
    filename: str = "ckpt_latest.pt",
    device: Optional[torch.device] = None,
) -> Optional[Dict[str, Any]]:
    """Charge le dernier checkpoint s'il existe, sinon retourne None."""
    ckpt_path = Path(checkpoint_dir) / filename
    if not ckpt_path.exists():
        return None
    map_location = device if device is not None else "cpu"
    return torch.load(ckpt_path, map_location=map_location, weights_only=False)
