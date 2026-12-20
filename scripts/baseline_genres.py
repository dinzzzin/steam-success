"""Non-deep-learning baseline: ridge regression on genres, tier, price and description length.

This is the "traditional statistics" reference point. The deep models should beat it to show
that the text and images carry signal beyond the genre labels.

    uv run python scripts/baseline_genres.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from common import TIERS, evaluate, format_metrics, load_games, save_results


def features(df: pd.DataFrame, vocab: list[str]) -> np.ndarray:
    genre = np.array([[g in set(gs) for g in vocab] for gs in df["genres"]], dtype=float)
    tier = np.stack([(df["tier"] == t).to_numpy(float) for t in TIERS], axis=1)
    price = np.log1p(df["price"].fillna(0).to_numpy(float))[:, None]
    length = np.log1p(df["about"].str.split().str.len().to_numpy(float))[:, None]
    return np.hstack([genre, tier, price, length])


def main() -> None:
    df = load_games()
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    vocab = sorted({g for gs in train["genres"] for g in gs})

    best = None
    for alpha in (0.1, 1, 10, 100):
        model = Ridge(alpha=alpha).fit(features(train, vocab), train["success_pct"])
        res = evaluate(val, model.predict(features(val, vocab)))
        print(f"alpha={alpha:<5} val spearman={res['all']['spearman']:.3f}")
        if best is None or res["all"]["spearman"] > best[1]["all"]["spearman"]:
            best = (model, res, alpha)

    model, val_res, alpha = best
    test_pred = model.predict(features(test, vocab))
    test_res = evaluate(test, test_pred)
    print(f"\nBest alpha={alpha}\nTest:\n{format_metrics(test_res)}")

    coefs = pd.Series(model.coef_[: len(vocab)], index=vocab).sort_values(ascending=False)
    print("\nGenre coefficients (higher = more successful, all tiers pooled):")
    print(coefs.round(3).to_string())

    out = save_results("baseline_genres", {"alpha": alpha, "features": "genres+tier+price+length"},
                       val_res, test_res, test, test_pred)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
