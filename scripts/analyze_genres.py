"""Answer the project question: which kinds of games succeed at each development scale?

Part A - Steam genres by tier. For each tier, rank genres by mean success_pct (0.5 = an
         average game *for that tier and year*), with bootstrap 95% confidence intervals.
Part B - Learned "genres". Cluster the text-model embeddings (KMeans), name each cluster by
         the user tags most over-represented in it, and rank clusters by tier the same way.
Part C - Model comparison with bootstrap 95% CIs on the test set, overall and per tier.

    uv run python scripts/analyze_genres.py
    uv run python scripts/analyze_genres.py --clusters 15 --min-games 30

Outputs: outputs/analysis/ (CSV tables, PNG charts, summary.md)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401  (log-axis tick labels)
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

from common import RESULTS, TIERS, load_games

OUT = Path("outputs/analysis")
TIER_LABEL = {"aaa": "AAA (big publishers)", "mid": "Mid-size", "indie": "Indie"}
BLUE, GRAY, TEXT2 = "#257de0", "#b0b0b0", "#666666"
SEED = 0


def boot_ci(values: np.ndarray, stat=np.mean, n_boot: int = 1000, rng=None) -> tuple[float, float]:
    rng = rng or np.random.default_rng(SEED)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = np.array([stat(values[i]) for i in idx])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def rank_groups(df: pd.DataFrame, group_col: str, min_games: int) -> pd.DataFrame:
    """Mean success_pct, hit rate and CI for each (tier, group) with enough games."""
    rows, rng = [], np.random.default_rng(SEED)
    for (tier, group), g in df.groupby(["tier", group_col]):
        if len(g) < min_games:
            continue
        y = g["success_pct"].to_numpy()
        lo, hi = boot_ci(y, rng=rng)
        rows.append({"tier": tier, group_col: group, "games": len(g), "mean_success": y.mean(),
                     "ci_low": lo, "ci_high": hi, "hit_rate": g["hit"].mean(),
                     "median_reviews": g["reviews_total"].median()})
    res = pd.DataFrame(rows)
    res["rank_in_tier"] = res.groupby("tier")["mean_success"].rank(ascending=False, method="min").astype(int)
    return res.sort_values(["tier", "rank_in_tier"])


# Short hand-picked labels for the auto-named clusters (KMeans is seeded, so the auto names are
# stable). A cluster not listed here keeps its auto name. Re-check this if --clusters changes.
CLUSTER_LABELS = {
    "Classic / Co-op / Third Person / FPS": "Co-op shooters",
    "Base-Building / Crafting / Open World / Survival": "Survival crafting",
    "PvP / Multiplayer / Free to Play / Online Co-Op": "Online multiplayer",
    "Economy / City Builder / Management / Life Sim": "Management sims",
    "Mystery / Point & Click / Dark / Story Rich": "Story adventures",
    "World War II / Wargame / Military / War": "War games",
    "Comedy / Funny / Arcade / Platformer": "Comedy games",
    "Walking Simulator / Mystery / Psychological Horror / Point & Click": "Horror exploration",
    "Romance / Drama / Visual Novel / Anime": "Romance visual novels",
    "Drama / Dating Sim / Visual Novel / Anime": "Dating sims",
    "Rogue-lite / Rogue-like / Fantasy / RPG": "Roguelikes",
    "Arcade / Free to Play / Multiplayer / Retro": "Retro arcade",
    "Hidden Object / Mystery / Visual Novel / Psychological Horror": "Hidden object",
    "Arcade / Platformer / Difficult / Casual": "Hard platformers",
    "Relaxing / Family Friendly / Casual / Arcade": "Cozy casual",
}

# Categorical slots 1-3 of the validated default palette; marker shape is the secondary encoding.
TIER_STYLE = {"aaa": ("#257de0", "o"), "mid": ("#f47230", "s"), "indie": ("#00b894", "D")}


def plot_ranking(table: pd.DataFrame, group_col: str, title: str, path: Path) -> list[str]:
    """Within-tier success percentile: one row per group, one dot + 95% CI per tier.

    Rows are sorted by the indie mean (the largest tier), so a tier whose dot sits left or right
    of the others is where that group does unusually badly or well *for that scale*.
    Returns the row order so the absolute chart can reuse it.
    """
    tiers = [t for t in TIERS if t in set(table["tier"])]
    order = (table.pivot_table(index=group_col, columns="tier", values="mean_success")
             .reindex(columns=tiers))
    sort_key = order["indie"] if "indie" in order else order.mean(axis=1)
    groups = sort_key.fillna(order.mean(axis=1)).sort_values().index.tolist()
    plot_dots(table, group_col, groups, "mean_success", "ci_low", "ci_high", title, path,
              "mean success percentile within tier  (0.5 = typical for that tier; bars = 95% CI)",
              ref=0.5)
    return groups


def plot_dots(table, group_col, groups, value, lo, hi, title, path, xlabel, ref=None, log=False):
    """Shared dot-and-interval chart: one row per group, one dot per tier."""
    tiers = [t for t in TIERS if t in set(table["tier"])]
    table = table[table[group_col].isin(groups)]
    ypos = {g: i for i, g in enumerate(groups)}
    offsets = dict(zip(tiers, np.linspace(-0.25, 0.25, len(tiers))))

    fig, ax = plt.subplots(figsize=(11, 1.4 + 0.42 * len(groups)))
    for i in range(0, len(groups), 2):  # light banding to guide the eye across a row
        ax.axhspan(i - 0.5, i + 0.5, color="#f6f6f6", zorder=0)
    for tier in tiers:
        color, marker = TIER_STYLE[tier]
        t = table[table["tier"] == tier]
        y = np.array([ypos[g] for g in t[group_col]]) + offsets[tier]
        ax.hlines(y, t[lo], t[hi], color=color, linewidth=2, alpha=0.45, zorder=2)
        ax.plot(t[value], y, marker, color=color, markersize=8, markeredgecolor="white",
                markeredgewidth=1.5, linestyle="none", label=TIER_LABEL[tier], zorder=3)
    if ref is not None:
        ax.axvline(ref, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    if log:
        ax.set_xscale("log")
        lo_v, hi_v = table[lo].min(), table[hi].max()
        ticks = [t for t in (50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
                 if lo_v / 1.5 <= t <= hi_v * 1.5]
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(groups)), groups, fontsize=10)
    ax.set_ylim(-0.6, len(groups) - 0.4)
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(axis="x", color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(tiers), frameon=False, fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def median_reviews(df: pd.DataFrame, group_col: str, min_games: int) -> pd.DataFrame:
    """Absolute scale: median total reviews per (tier, group), with a bootstrap 95% CI."""
    rows, rng = [], np.random.default_rng(SEED)
    for (tier, group), g in df.groupby(["tier", group_col]):
        if len(g) < min_games:
            continue
        r = g["reviews_total"].to_numpy(float)
        lo, hi = boot_ci(r, stat=np.median, n_boot=500, rng=rng)
        rows.append({"tier": tier, group_col: group, "games": len(g),
                     "median_reviews": float(np.median(r)), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def name_clusters(df: pd.DataFrame, labels: np.ndarray, top: int = 4) -> dict[int, str]:
    """Label each cluster by the user tags with the highest lift (cluster share / overall share)."""
    overall = Counter(t for tags in df["tags"] for t in set(tags))
    n_all = len(df)
    names = {}
    for c in sorted(set(labels)):
        sub = df["tags"][labels == c]
        cnt = Counter(t for tags in sub for t in set(tags))
        scored = [(cnt[t] / len(sub)) / (overall[t] / n_all) for t in cnt]
        cands = [(s, t) for s, t in zip(scored, cnt)
                 if cnt[t] >= max(10, 0.15 * len(sub)) and t.lower() != "indie"]  # indie is a tier
        best = [t for _, t in sorted(cands, reverse=True)[:top]]
        names[c] = " / ".join(best) if best else f"cluster {c}"
    return names


def model_comparison(n_boot: int = 1000) -> pd.DataFrame:
    rows, rng = [], np.random.default_rng(SEED)
    for d in sorted(RESULTS.glob("*/test_predictions.parquet")):
        name = d.parent.name
        if name in {"smoke", "tiny_test"}:
            continue
        p = pd.read_parquet(d)
        for tier in ["all"] + TIERS:
            g = p if tier == "all" else p[p["tier"] == tier]
            if len(g) < 10:
                continue
            y, yhat = g["success_pct"].to_numpy(), g["pred"].to_numpy()
            idx = rng.integers(0, len(g), size=(n_boot, len(g)))
            boots = [spearmanr(y[i], yhat[i]).statistic for i in idx]
            rows.append({"model": name, "tier": tier, "n": len(g),
                         "spearman": spearmanr(y, yhat).statistic,
                         "ci_low": np.nanpercentile(boots, 2.5), "ci_high": np.nanpercentile(boots, 97.5)})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, cols: list[str], floatfmt: str = "{:.3f}") -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)
                                       for v in r.values) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-name", default="text_distilbert")
    ap.add_argument("--clusters", type=int, default=15)
    ap.add_argument("--min-games", type=int, default=30, help="minimum games per (tier, group) to rank it")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_games().reset_index(drop=True)
    md = ["# Which kinds of games succeed at each development scale?\n",
          f"{len(df):,} games. success_pct is a game's review-count percentile among games of the same "
          "tier and release year, so 0.5 is typical *for that tier*. Intervals are bootstrap 95% CIs.\n",
          "Because success is ranked within each tier, it compares styles inside a tier, not tiers "
          "with each other. On the absolute scale (median total reviews per game, a proxy for units "
          "sold): " + ", ".join(f"{TIER_LABEL[t]} {df.loc[df['tier'] == t, 'reviews_total'].median():,.0f}"
                               for t in TIERS) +
          ". See genre_reviews_by_tier.png and cluster_reviews_by_tier.png.\n"]

    # Part A: Steam genres by tier
    gen = df.explode("genres").dropna(subset=["genres"]).rename(columns={"genres": "genre"})
    genre_rank = rank_groups(gen, "genre", args.min_games)
    genre_rank.to_csv(OUT / "genre_rank_by_tier.csv", index=False)
    genre_order = plot_ranking(genre_rank, "genre", "Steam genres: success by development tier",
                               OUT / "genre_rank_by_tier.png")
    genre_abs = median_reviews(gen, "genre", args.min_games)
    genre_abs.to_csv(OUT / "genre_reviews_by_tier.csv", index=False)
    plot_dots(genre_abs, "genre", genre_order, "median_reviews", "ci_low", "ci_high",
              "Steam genres: median review count by tier (absolute scale)", OUT / "genre_reviews_by_tier.png",
              "median total reviews per game, log scale  (reviews ≈ proxy for units sold; bars = 95% CI)",
              log=True)
    md.append("## A. Steam genres by tier\n")
    for tier in TIERS:
        t = genre_rank[genre_rank["tier"] == tier]
        md += [f"### {TIER_LABEL[tier]}\n",
               md_table(t, ["rank_in_tier", "genre", "games", "mean_success", "ci_low", "ci_high", "hit_rate"]), ""]

    # Part B: learned clusters from the text embeddings
    emb_path = Path("outputs/embeddings") / f"{args.text_name}.npy"
    if emb_path.exists():
        emb = np.load(emb_path)
        ids = pd.read_parquet(emb_path.with_name(f"{args.text_name}_index.parquet"))["appid"].to_numpy()
        emb = emb[pd.Series(np.arange(len(ids)), index=ids).loc[df["appid"]].to_numpy()]
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-8)
        labels = KMeans(n_clusters=args.clusters, n_init=10, random_state=SEED).fit_predict(emb)
        names = name_clusters(df, labels)
        df["cluster_tags"] = [names[c] for c in labels]
        df["cluster"] = df["cluster_tags"].map(lambda n: CLUSTER_LABELS.get(n, n))
        df[["appid", "name", "tier", "cluster", "cluster_tags"]].to_csv(OUT / "game_clusters.csv", index=False)
        tags_of = df.drop_duplicates("cluster").set_index("cluster")["cluster_tags"]
        clus_rank = rank_groups(df, "cluster", args.min_games)
        clus_rank["top_tags"] = clus_rank["cluster"].map(tags_of)
        clus_rank.to_csv(OUT / "cluster_rank_by_tier.csv", index=False)
        key = tags_of.reset_index().rename(columns={"cluster_tags": "most over-represented tags"})
        key["games"] = key["cluster"].map(df["cluster"].value_counts())
        clus_order = plot_ranking(clus_rank, "cluster", "Learned clusters (text embeddings): success by tier",
                                  OUT / "cluster_rank_by_tier.png")
        clus_abs = median_reviews(df, "cluster", args.min_games)
        clus_abs.to_csv(OUT / "cluster_reviews_by_tier.csv", index=False)
        plot_dots(clus_abs, "cluster", clus_order, "median_reviews", "ci_low", "ci_high",
                  "Learned clusters: median review count by tier (absolute scale)",
                  OUT / "cluster_reviews_by_tier.png",
                  "median total reviews per game, log scale  (reviews ≈ proxy for units sold; bars = 95% CI)",
                  log=True)
        md += ["## B. Learned clusters by tier\n",
               "Clusters come from the fine-tuned text model's embeddings and are named by their most "
               "over-represented user tags. The embeddings were trained to predict success, so clusters "
               "group games by style *and* by success-related language.\n",
               "Cluster key (short label = what the tags describe):\n",
               md_table(key.sort_values("cluster"), ["cluster", "most over-represented tags", "games"]), ""]
        for tier in TIERS:
            t = clus_rank[clus_rank["tier"] == tier]
            md += [f"### {TIER_LABEL[tier]}\n",
                   md_table(t, ["rank_in_tier", "cluster", "games", "mean_success", "ci_low", "ci_high"]), ""]
    else:
        print(f"[skip] {emb_path} not found: run train_text.py first for Part B.")

    # Part C: model comparison
    comp = model_comparison()
    if len(comp):
        comp.to_csv(OUT / "model_comparison.csv", index=False)
        md += ["## C. Model comparison (test set, Spearman with 95% CI)\n",
               md_table(comp, ["model", "tier", "n", "spearman", "ci_low", "ci_high"]), ""]

    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved tables and charts to {OUT}/")


if __name__ == "__main__":
    main()