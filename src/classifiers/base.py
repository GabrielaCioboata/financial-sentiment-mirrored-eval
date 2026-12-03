"""Shared runner: predict the original and the modified sentence of every pair of one test."""
from __future__ import annotations

import argparse
from typing import Callable

import pandas as pd
from tqdm import tqdm

from src.common import ATTACKS, PREDICTIONS, RUNS, load_pairs, write_run


def cli(models: list[str], description: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--attack", choices=list(ATTACKS), required=True)
    ap.add_argument("--models", nargs="+", choices=models, default=models)
    ap.add_argument("--limit", type=int, help="only the first N pairs (a quick check)")
    return ap.parse_args()


def predict_pairs(attack: str, model: str, predict: Callable[[str], str], limit: int | None) -> pd.DataFrame:
    pairs = load_pairs(attack).head(limit)
    texts = list(pairs.original) + list(pairs.modified)
    labels = [predict(t) for t in tqdm(texts, desc=f"{model} on {attack}")]
    n = len(pairs)
    return pd.DataFrame({"pair_id": pairs.pair_id, "model": model,
                         "pred_original": labels[:n], "pred_modified": labels[n:]})


def save_and_compare(attack: str, frames: list[pd.DataFrame]) -> None:
    """Merge with any earlier re-run of the same test, then report agreement with the released predictions."""
    name = ATTACKS[attack]["file"] + ".csv"
    new = pd.concat(frames)
    old = RUNS / "predictions" / name
    if old.exists():
        prev = pd.read_csv(old, keep_default_na=False)
        new = pd.concat([prev[~prev.model.isin(new.model.unique())], new])
    write_run(new, "predictions", name)
    released = pd.read_csv(PREDICTIONS / name, keep_default_na=False)
    m = new.merge(released, on=["pair_id", "model"], suffixes=("", "_released"))
    for model, g in m.groupby("model"):
        same = ((g.pred_original == g.pred_original_released) & (g.pred_modified == g.pred_modified_released)).mean()
        print(f"{model}: {100 * same:.1f}% of {len(g)} pairs identical to the released predictions")
