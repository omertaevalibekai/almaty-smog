"""Scores used by the benchmark."""

import numpy as np

from .config import DIRTY


def score(y, p) -> dict:
    """MAE plus detection of dirty days (PM2.5 >= DIRTY)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    dirty, said = y >= DIRTY, p >= DIRTY
    tp = int((dirty & said).sum())
    return {
        "n_days": int(len(y)),
        "mae": round(float(np.mean(np.abs(y - p))), 2),
        "dirty_days": int(dirty.sum()),
        "dirty_caught": tp,
        "false_alarms": int((~dirty & said).sum()),
        "recall": round(tp / max(int(dirty.sum()), 1), 3),
        "precision": round(tp / max(int(said.sum()), 1), 3),
    }


def skill(mae: float, mae_reference: float) -> float:
    """MAE skill score vs a reference forecast: 1 = perfect, 0 = as good as the reference."""
    return round(1 - mae / mae_reference, 3)


def block_bootstrap(y, p, base, n=2000, block=7, seed=0) -> list[float]:
    """95% interval for MAE(p) - MAE(base), resampling whole weeks (keeps autocorrelation)."""
    rng = np.random.default_rng(seed)
    y, p, base = (np.asarray(a, float) for a in (y, p, base))
    err = np.abs(y - p) - np.abs(y - base)
    blocks = [err[i : i + block] for i in range(0, len(err), block)]
    stats = [np.mean(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])) for _ in range(n)]
    return [round(float(np.percentile(stats, 2.5)), 2), round(float(np.percentile(stats, 97.5)), 2)]
