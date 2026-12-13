"""Run with python -m tests.evaluate_optimal_local from the project root."""
import math

import numpy as np
import torch

from src.registry import ROOT, Optimal, load


@torch.inference_mode()
def evaluate():
    adapter = load(Optimal.name)
    window = adapter.shape[-1]
    data = np.fromfile(ROOT / "data/processed/test.bin", dtype=np.uint16)
    ids = torch.tensor(data.astype(np.int64), device=adapter.device)
    size = len(ids) - 1
    total = 0.0
    for start in range(0, size, 8 * window):
        count = min(size - start, 8 * window)
        # Right padding cannot affect earlier positions under the causal mask.
        batch = torch.nn.functional.pad(ids[start:start + count], (0, (-count) % window))
        logits = adapter.net(batch.view(-1, window))[0].flatten(0, 1)[:count]
        targets = ids[start + 1:start + 1 + count]
        total += torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
    print(f"{size} predictions, loss={total / size:.6f}, PPL={math.exp(total / size):.6f}")


if __name__ == "__main__":
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    evaluate()
