"""
Tokenizer au niveau caractère (char-level) pour le code Python.
Construit le vocabulaire à partir d'un corpus et fournit encode/decode + persistance JSON.
"""

import json
from pathlib import Path
from typing import Dict, List, Union


class CharTokenizer:
    """Tokenizer caractère déterministe avec gestion des caractères inconnus (<UNK>)."""

    UNK_TOKEN = "\ufffd"

    def __init__(self, chars: List[str]):
        # Tri déterministe pour garantir la reproductibilité du mapping
        unique_chars = sorted(set(chars))
        if self.UNK_TOKEN not in unique_chars:
            unique_chars.append(self.UNK_TOKEN)

        self.chars: List[str] = unique_chars
        self.vocab_size: int = len(self.chars)
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}
        self.unk_id: int = self.stoi[self.UNK_TOKEN]

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """Construit un CharTokenizer directement depuis une chaîne de texte."""
        return cls(list(text))

    def encode(self, text: str) -> List[int]:
        """Convertit une chaîne de caractères en liste d'identifiants entiers."""
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: List[int]) -> str:
        """Convertit une liste d'identifiants entiers en chaîne de caractères."""
        return "".join(self.itos.get(i, self.UNK_TOKEN) for i in ids)

    def save(self, path: Union[str, Path]) -> None:
        """Sauvegarde le vocabulaire au format JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.chars}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CharTokenizer":
        """Charge un CharTokenizer depuis un fichier JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["chars"])
