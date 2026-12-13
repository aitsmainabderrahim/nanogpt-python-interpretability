"""One resident model, accessed under the Gradio inference lock."""
import math
from pathlib import Path
from threading import RLock

import torch
from tokenizers import Tokenizer

from . import bpe_model, model
from .agbiaa_model import CharGPT
from .tokenizer import CharTokenizer
from .selection import scope_end

ROOT = Path(__file__).resolve().parents[1]
LOCK = RLock()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Adapter:
    tokenizer = None
    unk = None
    unit = "caractères"
    penalty = (1.01, .006)

    @classmethod
    def missing(cls):
        if not cls.path.is_file():
            return f"Checkpoint absent — {cls.path.relative_to(ROOT)}"
        if cls.tokenizer and not cls.tokenizer.is_file():
            return f"Tokenizer absent — {cls.tokenizer.relative_to(ROOT)}"
        return ""

    def __init__(self):
        if self.missing():
            raise FileNotFoundError(self.missing())
        try:
            ck = torch.load(self.path, map_location="cpu", weights_only=True)
        except (MemoryError, torch.OutOfMemoryError):
            raise
        except Exception as e:
            raise ValueError(f"Checkpoint incomplet ou chargement sécurisé refusé — {str(e)[:240]}") from e
        try:
            net, state = self.build(ck)
            net.load_state_dict(state, strict=True)
        except (RuntimeError, KeyError, TypeError, ValueError) as e:
            raise ValueError(f"Architecture, poids ou tokenizer incompatibles — {str(e)[:240]}") from e
        self.device = DEVICE
        self.net = net.eval()
        self.fallback = ""
        if DEVICE == "cuda":
            try:
                self.net.to(DEVICE)
            except RuntimeError as exc:
                self.net.cpu()
                self.device = "cpu"
                self.fallback = f"CUDA indisponible, calcul sur CPU ({str(exc)[:100]})"
        self.count = sum(x.numel() for x in net.parameters())

    def check(self, cfg):
        actual = tuple(cfg[k] for k in ("vocab_size", "n_layer", "n_head", "n_embd", "block_size"))
        if actual != self.shape:
            raise ValueError(f"Configuration reçue {actual}, attendue {self.shape}")

    def encode(self, text):
        unknown = set(text).difference(self.stoi)
        if unknown:
            raise ValueError(f"Caractères hors vocabulaire — {sorted(unknown)[:12]!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def label(self, i):
        return self.itos[i]

    def logits(self, ids):
        return self.net(ids)[:, -1, :]

    @torch.inference_mode()
    def sample(self, prompt, length, n, temp, k):
        ids = self.encode(prompt)
        if not ids:
            raise ValueError("Amorce vide après tokenisation")
        idx = torch.tensor(ids, device=self.device).repeat(n, 1)
        base, slope = self.penalty
        for step in range(1, length + 1):
            logits = self.logits(idx[:, -self.shape[-1]:]) / temp
            if self.unk is not None:
                logits[:, self.unk] = -torch.inf
            for b, recent in enumerate(idx[:, -45:]):
                values, counts = recent.unique(return_counts=True)
                pen = base + slope * counts.float().clamp(max=5)
                v = logits[b, values]
                logits[b, values] = torch.where(v > 0, v / pen, v * pen)
            cutoff = logits.topk(k).values[:, -1:]
            probs = logits.masked_fill(logits < cutoff, -torch.inf).softmax(-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
            # Keep the batch and RNG order intact until every row has ended.
            if step % 16 == 0 and step < length:
                rows = [self.decode(row) for row in idx.tolist()]
                if all(scope_end(row, prompt)[0] != row for row in rows):
                    return rows
        return [self.decode(row) for row in idx.tolist()]

    @torch.inference_mode()
    def attention(self, code, layer):
        ids = self.encode(code)[-self.shape[-1]:]
        if not ids or not 0 <= layer < self.shape[1]:
            raise ValueError("Séquence vide ou couche invalide")
        x = torch.tensor([ids], device=self.device)
        return self.weights(x, layer).cpu().numpy(), [self.label(i) for i in ids]


class BPE(Adapter):
    name = "nanoGPT BPE"
    shape = (4096, 8, 8, 512, 512)
    path = ROOT / "models_v2/ckpt_best_30m.pt"
    tokenizer = ROOT / "models_v2/tokenizer_bpe_4096.json"
    unit = "sous-mots BPE"
    penalty = (1.15, .05)
    defaults = (.52, 20, 8, 75)
    auto = ((.58, 22, 8, 85), (.50, 18, 8, 75))
    info = "27,54 M · itération 2 250 · perplexité de validation 17,30"

    def build(self, ck):
        self.check(ck["config"])
        self.tok = Tokenizer.from_file(str(self.tokenizer))
        if self.tok.get_vocab_size() != self.shape[0]:
            raise ValueError("Vocabulaire BPE incompatible")
        return bpe_model.NanoGPT(bpe_model.GPTConfig(**ck["config"])), ck["model_state_dict"]

    def encode(self, text):
        ids = self.tok.encode(text).ids
        if self.decode(ids) != text:
            raise ValueError("Texte non représentable sans perte par le tokenizer BPE")
        return ids

    def decode(self, ids):
        return self.tok.decode(ids)

    def label(self, i):
        return self.tok.id_to_token(i)

    def weights(self, x, layer):
        # Recover the causal SDPA probabilities from the actual projection output.
        captured = []
        proj = self.net.transformer.h[layer].attn.c_attn
        handle = proj.register_forward_hook(lambda mod, args, out: captured.append(out))
        try:
            self.net(x)
        finally:
            handle.remove()
        q, k, _ = captured[0].chunk(3, dim=-1)
        q, k = (u[0].reshape(x.size(1), self.shape[2], -1).transpose(0, 1) for u in (q, k))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
        mask = torch.ones_like(scores[0], dtype=torch.bool).triu(1)
        return scores.masked_fill(mask, -torch.inf).softmax(-1)


class Optimal(Adapter):
    name = "nanoGPT Optimal · caractères"
    shape = (97, 6, 6, 192, 512)
    path = ROOT / "results/checkpoints/ckpt_optimal_best.pt"
    tokenizer = ROOT / "data/processed/tokenizer.json"
    defaults = (.68, 10, 6, 160)
    auto = ((.70, 12, 6, 180), (.64, 9, 6, 150))
    info = "2,77 M · itération 5 999 · 96 caractères + 1 symbole inconnu"

    def build(self, ck):
        cfg = dict(ck["config"]["model"], vocab_size=ck["vocab_size"])
        self.check(cfg)
        tok = CharTokenizer.load(self.tokenizer)
        if tok.chars != ["\n", *map(chr, range(32, 127)), tok.UNK_TOKEN]:
            raise ValueError("Vocabulaire Optimal incompatible")
        self.stoi, self.itos, self.unk = tok.stoi.copy(), tok.itos, tok.unk_id
        del self.stoi[tok.UNK_TOKEN]
        return model.NanoGPT(model.GPTConfig(**cfg)), ck["model"]

    def logits(self, ids):
        return self.net(ids)[0][:, -1, :]

    def weights(self, x, layer):
        try:
            return self.net(x, return_attentions=True)[2][layer][0]
        finally:
            for block in self.net.transformer.h:
                block.attn.last_attn_weights = None


class Agbiaa(Adapter):
    name = "CharGPT · Agbiaa"
    shape = (96, 8, 4, 256, 256)
    path = ROOT / "models_agbiaa/ckpt_best.pt"
    defaults = (.8, 15, 6, 180)
    auto = ((.78, 16, 6, 200), (.72, 12, 6, 160))
    info = "6,43 M · itération 4 500 · vocabulaire embarqué"

    def build(self, ck):
        self.check(ck["config"])
        self.stoi, self.itos = ck["stoi"], ck["itos"]
        if len(self.stoi) != self.shape[0] or any(
            len(self.itos[i]) != 1 or self.stoi[self.itos[i]] != i for i in range(self.shape[0])
        ):
            raise ValueError("Tables stoi/itos incompatibles")
        return CharGPT(**ck["config"]), ck["model"]

    def weights(self, x, layer):
        return self.net(x, layer)[0]


REGISTRY = {cls.name: cls for cls in (BPE, Optimal, Agbiaa)}
_active = None


def load(name):
    global _active
    with LOCK:
        cls = REGISTRY[name]
        if not isinstance(_active, cls):
            _active = None
            _active = cls()
        return _active
