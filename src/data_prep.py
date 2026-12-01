"""
Préparation des données : collecte/nettoyage du corpus Python (< 5 Mo),
séparation stricte Train / Val / Test (80 / 10 / 10) au niveau des fichiers entiers
(pour éviter toute fuite de données), encodage en tableaux binaires numpy
(train.bin, val.bin, test.bin) et sauvegarde du tokenizer.
"""

import argparse
import os
import random
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np

from src.augmentation import augment_python_code
from src.tokenizer import CharTokenizer
from src.utils import ensure_dirs, load_config, set_seed

EXCLUDED_DIRS = {"test", "tests", "idle_test", "__pycache__", "site-packages", "idlelib", "tkinter", "turtledemo"}


def clean_python_text(text: str) -> str:
    """
    Supprime les docstrings multi-lignes massives et filtre strictement les caractères
    pour ne conserver que l'ASCII imprimable (32 <= ord(c) <= 126), '\\n' et '\\t'.
    """
    # Suppression des docstrings multi-lignes ("""...""" ou '''...''')
    text = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', '', text)
    # Filtrage ASCII strict
    return "".join(c for c in text if c in ("\n", "\t") or (32 <= ord(c) <= 126))


def collect_python_file_contents(
    source_dir: Path,
    max_bytes: int,
    seed: int = 42,
    min_file_bytes: int = 2 * 1024,
    max_file_bytes: int = 80 * 1024,
) -> List[str]:
    """
    Collecte les fichiers .py d'un répertoire de manière déterministe (tri + seed fixe)
    en excluant les dossiers de tests/cache et en filtrant par taille (2 Ko à 80 Ko),
    jusqu'à atteindre max_bytes (< 5 Mo).
    """
    py_files = [
        p
        for p in sorted(source_dir.rglob("*.py"))
        if not any(part in EXCLUDED_DIRS for part in p.parts)
    ]
    rng = random.Random(seed)
    rng.shuffle(py_files)

    file_contents: List[str] = []
    total_bytes = 0
    for py_file in py_files:
        try:
            content = py_file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if not content.strip():
            continue
        content = clean_python_text(content)
        if not content.strip():
            continue
        encoded_len = len(content.encode("utf-8"))
        if encoded_len < min_file_bytes or encoded_len > max_file_bytes:
            continue
        if total_bytes + encoded_len > max_bytes:
            break
        file_contents.append(content)
        total_bytes += encoded_len

    return file_contents


def split_files_80_10_10(
    file_contents: List[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Découpe une liste de fichiers entiers en 3 ensembles strictement isolés :
    train (80 %), val (10 %) et test (10 %).
    """
    n = len(file_contents)
    if n < 3:
        raise ValueError(
            f"Au moins 3 fichiers Python sont requis pour une séparation 80/10/10 par fichier (trouvé : {n})."
        )

    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_files = file_contents[:n_train]
    val_files = file_contents[n_train : n_train + n_val]
    test_files = file_contents[n_train + n_val :]
    return train_files, val_files, test_files


def prepare_data(config_path: str, source_dir: str = None) -> Tuple[Path, Path, Path]:
    """Prépare train.bin, val.bin, test.bin et tokenizer.json à partir de fichiers entiers."""
    config = load_config(config_path)
    seed = config["seed"]
    set_seed(seed)
    ensure_dirs(config)

    raw_dir = Path(config["data"]["raw_dir"])
    processed_dir = Path(config["data"]["processed_dir"])
    max_mb = min(float(config["data"].get("max_corpus_mb", 3.8)), 4.99)
    max_bytes = int(max_mb * 1024 * 1024)
    block_size = int(config["model"]["block_size"])

    # Vérifie si data/raw/ contient déjà au moins 1 Mo de fichiers .py
    raw_py_bytes = sum(p.stat().st_size for p in raw_dir.rglob("*.py") if p.is_file())
    if source_dir is not None:
        src = Path(source_dir)
    elif raw_py_bytes >= 1024 * 1024:
        src = raw_dir
    else:
        # Collecte fiable depuis la bibliothèque standard Python
        src = Path(os.path.dirname(os.__file__))
        print(f"[data_prep] data/raw/ < 1 Mo, collecte depuis la stdlib Python : {src}")

    file_contents = collect_python_file_contents(src, max_bytes=max_bytes, seed=seed)
    if not file_contents:
        raise RuntimeError(f"Aucun fichier .py valide trouvé dans {src}.")

    # Sauvegarde du corpus brut concaténé (< 5 Mo) pour traçabilité
    corpus_path = raw_dir / config["data"]["corpus_filename"]
    full_text = "\n\n".join(file_contents)
    corpus_path.write_text(full_text, encoding="utf-8")

    # Séparation stricte par fichiers entiers (80 / 10 / 10)
    train_files, val_files, test_files = split_files_80_10_10(
        file_contents,
        train_ratio=config["data"].get("train_split", 0.8),
        val_ratio=config["data"].get("val_split", 0.1),
    )

    # Augmentation syntaxique uniquement sur le split d'entraînement (jamais sur val/test)
    augmented_train = [
        augment_python_code(code, seed=seed + idx)
        for idx, code in enumerate(train_files)
    ]
    train_text = "\n\n".join(train_files + augmented_train)
    val_text = "\n\n".join(val_files)
    test_text = "\n\n".join(test_files)

    tokenizer = CharTokenizer.from_text(full_text)
    tokenizer.save(processed_dir / "tokenizer.json")

    train_ids = np.array(tokenizer.encode(train_text), dtype=np.uint16)
    val_ids = np.array(tokenizer.encode(val_text), dtype=np.uint16)
    test_ids = np.array(tokenizer.encode(test_text), dtype=np.uint16)

    assert len(train_ids) > block_size, f"train.bin trop petit ({len(train_ids)} <= block_size={block_size})"
    assert len(val_ids) > block_size, f"val.bin trop petit ({len(val_ids)} <= block_size={block_size})"
    assert len(test_ids) > block_size, f"test.bin trop petit ({len(test_ids)} <= block_size={block_size})"

    train_path = Path(config["data"].get("train_bin", processed_dir / "train.bin"))
    val_path = Path(config["data"].get("val_bin", processed_dir / "val.bin"))
    test_path = Path(config["data"].get("test_bin", processed_dir / "test.bin"))

    train_ids.tofile(train_path)
    val_ids.tofile(val_path)
    test_ids.tofile(test_path)

    total_mb = len(full_text.encode("utf-8")) / (1024 * 1024)
    print(f"[data_prep] Corpus : {len(file_contents)} fichiers ({total_mb:.2f} Mo < 5 Mo)")
    print(f"[data_prep] Vocabulaire : {tokenizer.vocab_size} caractères")
    print(
        f"[data_prep] Fichiers -> Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}"
    )
    print(
        f"[data_prep] Tokens   -> Train: {len(train_ids):,} | Val: {len(val_ids):,} | Test: {len(test_ids):,}"
    )
    return train_path, val_path, test_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Préparation du corpus Python char-level (80/10/10)")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--source-dir", type=str, default=None)
    args = parser.parse_args()
    prepare_data(args.config, args.source_dir)
