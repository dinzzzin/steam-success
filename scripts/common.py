"""Shared helpers for the modeling scripts: data loading, model inputs, metrics, saving results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

DATA = Path("data/games.parquet")
RESULTS = Path("outputs/results")
TIERS = ["aaa", "mid", "indie"]


def load_games(path: Path = DATA) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found: run scripts/prepare_data.py first.")
    df = pd.read_parquet(path)
    for col in ("genres", "tags", "developers", "publishers"):
        if col in df:
            df[col] = df[col].map(lambda v: [] if v is None else list(v))
    return df


def game_text(row, with_tier: bool = True) -> str:
    """Model input text. Uses only what the developer controls: name, chosen genres, description.

    Steam *user tags* are deliberately left out: players apply them, so popular games collect
    more and more specific tags, which would leak the success label into the input.
    """
    parts = []
    if with_tier:
        parts.append(f"[{row['tier']}]")
    parts.append(f"{row['name']}.")
    if row["genres"]:
        parts.append(f"Genres: {', '.join(row['genres'])}.")
    parts.append(row["about"])
    return " ".join(parts)


def _metrics(y_pct: np.ndarray, y_hit: np.ndarray, pred: np.ndarray) -> dict:
    out = {"n": int(len(y_pct)),
           "spearman": float(spearmanr(y_pct, pred).statistic) if len(y_pct) > 2 else float("nan"),
           "mae": float(np.mean(np.abs(y_pct - pred)))}
    out["auc_hit"] = float(roc_auc_score(y_hit, pred)) if len(set(y_hit)) == 2 else float("nan")
    return out


def evaluate(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """Overall and per-tier metrics. Spearman / AUC are the headline numbers (ranking quality)."""
    pred = np.asarray(pred, dtype=float)
    res = {"all": _metrics(df["success_pct"].to_numpy(), df["hit"].to_numpy(), pred)}
    for tier in TIERS:
        m = (df["tier"] == tier).to_numpy()
        if m.sum():
            res[tier] = _metrics(df["success_pct"].to_numpy()[m], df["hit"].to_numpy()[m], pred[m])
    return res


def format_metrics(res: dict) -> str:
    lines = [f"{'':6} {'n':>6} {'spearman':>9} {'auc_hit':>8} {'mae':>6}"]
    for key, m in res.items():
        lines.append(f"{key:6} {m['n']:>6} {m['spearman']:>9.3f} {m['auc_hit']:>8.3f} {m['mae']:>6.3f}")
    return "\n".join(lines)


def save_results(name: str, config: dict, val: dict, test: dict, test_df: pd.DataFrame,
                 test_pred: np.ndarray) -> Path:
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"config": config, "val": val, "test": test}, indent=2))
    preds = test_df[["appid", "name", "tier", "genres", "success_pct", "hit"]].copy()
    preds["pred"] = test_pred
    preds.to_parquet(out / "test_predictions.parquet", index=False)
    return out
