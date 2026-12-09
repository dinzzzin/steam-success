"""Data feasibility checks for the Steam game-success project.

Answers five questions before committing to the proposal:
  1. Success signal  - how are estimated owners / review counts distributed?
  2. Tier sizes      - how many games fall into AAA / indie / other, overall and per genre?
  3. Image access    - do the screenshot and header image URLs still load?
  4. Snapshot date   - how recent is the data, and how are releases spread over years?
  5. Content filter  - how many titles carry adult-content tags?

Run from the repo root:
    uv run python scripts/explore_data.py
    uv run python scripts/explore_data.py --image-sample 200 --min-reviews 100
    uv run python scripts/explore_data.py --parquet data/games.parquet   # use a local copy

Outputs go to outputs/explore/: summary.md, CSV tables and PNG charts.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests

DATASET = "FronkonGames/steam-games-dataset"

# Hand-curated list of large publishers, matched as lowercase substrings of the
# Publishers field. This is the noisiest part of the project: review and extend it.
AAA_PUBLISHERS = [
    "electronic arts",
    "ubisoft",
    "activision",
    "blizzard",
    "bethesda",
    "square enix",
    "capcom",
    "bandai namco",
    "sega",
    "warner bros",
    "2k",
    "take-two",
    "rockstar games",
    "xbox game studios",
    "microsoft studios",
    "playstation publishing",
    "sony interactive entertainment",
    "cd projekt",
    "konami",
    "koei tecmo",
    "deep silver",
    "plaion",
    "focus entertainment",
    "paradox interactive",
    "krafton",
    "nexon",
    "netease",
    "tencent",
]

ADULT_TAGS = {"nudity", "sexual content", "hentai", "nsfw"}

# Logical field -> candidate column names in the dataset (matched case-insensitively).
FIELDS = {
    "name": ["Name"],
    "release": ["Release date", "release_date"],
    "owners": ["Estimated owners", "estimated_owners"],
    "positive": ["Positive"],
    "negative": ["Negative"],
    "price": ["Price"],
    "about": ["About the game", "about_the_game", "Detailed description"],
    "developers": ["Developers"],
    "publishers": ["Publishers"],
    "genres": ["Genres"],
    "tags": ["Tags"],
    "screenshots": ["Screenshots", "scrennshots"],
    "header": ["Header image", "header_image"],
}


# ----------------------------------------------------------------------------- loading


def load_games(parquet: str | None) -> pd.DataFrame:
    if parquet:
        df = pd.read_parquet(parquet)
    else:
        from datasets import load_dataset

        df = load_dataset(DATASET, split="train").to_pandas()
    df.columns = [str(c).strip() for c in df.columns]
    return standardize(df)


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the columns we need to short logical names; warn about missing ones."""
    lower = {c.lower(): c for c in df.columns}
    rename, missing = {}, []
    for key, candidates in FIELDS.items():
        found = next((lower[c.lower()] for c in candidates if c.lower() in lower), None)
        if found:
            rename[found] = key
        else:
            missing.append(key)
    if missing:
        print(f"[warn] columns not found, related checks will be skipped: {missing}")
        print(f"[info] available columns: {list(df.columns)}")
    return df.rename(columns=rename)


def to_list(value) -> list[str]:
    """Genres / tags / screenshots come as comma-separated strings or arrays."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    try:
        return [str(v).strip() for v in value if str(v).strip()]
    except TypeError:
        return []


def owners_lower(bucket) -> int:
    """'20000 - 50000' -> 20000, used to sort the owner buckets."""
    m = re.match(r"\s*([\d,]+)", str(bucket))
    return int(m.group(1).replace(",", "")) if m else -1


# ----------------------------------------------------------------------------- derived columns


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for key in ("genres", "tags", "developers", "publishers", "screenshots"):
        if key in df:
            df[key + "_list"] = df[key].map(to_list)

    if {"positive", "negative"} <= set(df.columns):
        df["reviews_total"] = df["positive"].fillna(0) + df["negative"].fillna(0)
        df["positive_ratio"] = df["positive"] / df["reviews_total"].where(df["reviews_total"] > 0)

    if "release" in df:
        df["release_dt"] = pd.to_datetime(df["release"], errors="coerce", format="mixed")
        df["release_year"] = df["release_dt"].dt.year

    if "about" in df:
        df["about_len"] = df["about"].fillna("").astype(str).str.split().str.len()

    df["tier"] = assign_tiers(df)
    return df


def assign_tiers(df: pd.DataFrame) -> pd.Series:
    """Heuristic developer tier: aaa (big publisher) / indie (tagged Indie) / other."""
    pubs = df.get("publishers_list", pd.Series([[]] * len(df), index=df.index))
    genres = df.get("genres_list", pd.Series([[]] * len(df), index=df.index))
    tags = df.get("tags_list", pd.Series([[]] * len(df), index=df.index))

    def is_aaa(publishers: list[str]) -> bool:
        joined = " | ".join(publishers).lower()
        return any(p in joined for p in AAA_PUBLISHERS)

    def tier(i) -> str:
        if is_aaa(pubs[i]):
            return "aaa"
        labels = {g.lower() for g in genres[i]} | {t.lower() for t in tags[i]}
        return "indie" if "indie" in labels else "other"

    return pd.Series([tier(i) for i in df.index], index=df.index)


# ----------------------------------------------------------------------------- checks


def check_success(df: pd.DataFrame, out: Path, lines: list[str]) -> None:
    lines.append("## 1. Success signal\n")
    if "owners" in df:
        counts = df["owners"].value_counts()
        counts = counts.reindex(sorted(counts.index, key=owners_lower))
        counts.to_csv(out / "owners_buckets.csv", header=["games"])
        bottom = counts.iloc[0] / counts.sum() if len(counts) else 0
        lines.append(f"- Owner buckets: {len(counts)}; {bottom:.0%} of games sit in the lowest bucket ({counts.index[0]}).")
        ax = counts.plot(kind="barh", figsize=(7, 5), title="Games per estimated-owners bucket")
        ax.set_xscale("log")
        ax.set_xlabel("games (log scale)")
        plt.tight_layout()
        plt.savefig(out / "owners_buckets.png", dpi=120)
        plt.close()

    if "reviews_total" in df:
        r = df["reviews_total"]
        q = r.quantile([0.5, 0.75, 0.9, 0.99]).astype(int)
        lines.append(
            f"- Total reviews: median {q[0.5]}, p75 {q[0.75]}, p90 {q[0.9]}, p99 {q[0.99]}."
        )
        for k in (10, 50, 100, 500):
            lines.append(f"  - games with >= {k} reviews: {(r >= k).sum():,}")
        by_tier = df.groupby("tier")["reviews_total"].describe(percentiles=[0.5, 0.9])
        by_tier.to_csv(out / "reviews_by_tier.csv")
    lines.append("")


def check_tiers(df: pd.DataFrame, out: Path, lines: list[str], min_reviews: int) -> None:
    lines.append("## 2. Tier sizes\n")
    all_counts = df["tier"].value_counts()
    has_reviews = "reviews_total" in df
    kept = df[df["reviews_total"] >= min_reviews] if has_reviews else df
    kept_counts = kept["tier"].value_counts()
    lines.append(f"| tier | all games | games with >= {min_reviews} reviews |")
    lines.append("|---|---|---|")
    for t in ["aaa", "other", "indie"]:
        lines.append(f"| {t} | {all_counts.get(t, 0):,} | {kept_counts.get(t, 0):,} |")
    lines.append("")

    if "genres_list" in kept:
        exploded = kept.explode("genres_list").rename(columns={"genres_list": "genre"})
        # "Indie" defines the tier itself, so it is not treated as a genre here.
        exploded = exploded[exploded["genre"].notna() & (exploded["genre"].str.lower() != "indie")]
        stats = {"games": ("tier", "size")}
        if has_reviews:
            stats["median_reviews"] = ("reviews_total", "median")
            stats["median_positive_ratio"] = ("positive_ratio", "median")
        table = exploded.groupby(["genre", "tier"]).agg(**stats)
        table.to_csv(out / "genre_by_tier.csv")
        pivot = table["games"].unstack(fill_value=0)
        sort_key = pivot["aaa"] if "aaa" in pivot else pivot.sum(axis=1)
        pivot = pivot.loc[sort_key.sort_values(ascending=False).index]
        pivot.to_csv(out / "genre_by_tier_counts.csv")
        lines.append(f"Games per genre and tier (>= {min_reviews} reviews), top 12 by AAA count:\n")
        lines.append("| genre | " + " | ".join(pivot.columns) + " |")
        lines.append("|---|" + "---|" * len(pivot.columns))
        for genre, row in pivot.head(12).iterrows():
            lines.append(f"| {genre} | " + " | ".join(f"{v:,}" for v in row.values) + " |")
        thin = (pivot.get("aaa", pd.Series(dtype=int)) < 30).sum()
        lines.append(f"\n- Genres with fewer than 30 AAA games: {thin} of {len(pivot)} (per-genre AAA claims there will be weak).")

    sample = df[df["tier"] == "aaa"].sample(min(25, (df["tier"] == "aaa").sum()), random_state=0)
    cols = [c for c in ("name", "developers", "publishers", "price") if c in sample]
    sample[cols].to_csv(out / "aaa_sample_for_manual_check.csv", index=False)
    lines.append("- 25 random AAA-tier games saved to aaa_sample_for_manual_check.csv: eyeball them for false positives.\n")


def url_ok(url: str, timeout: float = 8.0) -> bool:
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True)
        if r.status_code in (403, 405):  # some CDNs refuse HEAD; fall back to a small GET
            r = requests.get(url, timeout=timeout, stream=True)
        return r.status_code == 200 and r.headers.get("content-type", "").startswith("image")
    except requests.RequestException:
        return False


def check_images(df: pd.DataFrame, out: Path, lines: list[str], n: int, seed: int) -> None:
    lines.append("## 3. Image access\n")
    if n <= 0:
        lines.append("- Skipped (--image-sample 0).\n")
        return
    rows = []
    rng = random.Random(seed)
    pool = df.index.tolist()
    rng.shuffle(pool)
    for i in pool[:n]:
        shots = df.at[i, "screenshots_list"] if "screenshots_list" in df else []
        header = df.at[i, "header"] if "header" in df else None
        rows.append({
            "name": df.at[i, "name"] if "name" in df else i,
            "n_screenshots": len(shots),
            "screenshot_ok": url_ok(shots[0]) if shots else None,
            "header_ok": url_ok(header) if isinstance(header, str) and header else None,
        })
    res = pd.DataFrame(rows)
    res.to_csv(out / "image_check.csv", index=False)
    for col in ("screenshot_ok", "header_ok"):
        tested = res[col].dropna()
        if len(tested):
            lines.append(f"- {col.replace('_ok', '')}: {tested.mean():.0%} of {len(tested)} sampled URLs loaded.")
        else:
            lines.append(f"- {col.replace('_ok', '')}: no URLs in the sample.")
    if "screenshots_list" in df:
        lines.append(f"- Games with no screenshots at all: {(df['screenshots_list'].str.len() == 0).mean():.1%}.")
    lines.append("")


def check_snapshot(df: pd.DataFrame, out: Path, lines: list[str]) -> None:
    lines.append("## 4. Snapshot date\n")
    if "release_dt" not in df:
        lines.append("- Release date column missing.\n")
        return
    dt = df["release_dt"]
    lines.append(f"- Release dates parsed: {dt.notna().mean():.1%}; range {dt.min():%Y-%m-%d} to {dt.max():%Y-%m-%d}.")
    by_year = df["release_year"].value_counts().sort_index()
    by_year.to_csv(out / "games_by_year.csv", header=["games"])
    if "reviews_total" in df:
        med = df.groupby("release_year")["reviews_total"].median()
        med.to_csv(out / "median_reviews_by_year.csv", header=["median_reviews"])
        lines.append("- Median reviews by release year saved (older games accumulate more reviews: control for year).")
    ax = by_year[by_year.index >= 2005].plot(kind="bar", figsize=(9, 4), title="Games released per year")
    ax.set_ylabel("games")
    plt.tight_layout()
    plt.savefig(out / "games_by_year.png", dpi=120)
    plt.close()
    lines.append("")


def check_content(df: pd.DataFrame, lines: list[str]) -> None:
    lines.append("## 5. Content filter and text\n")
    if "tags_list" in df or "genres_list" in df:
        labels = df.get("tags_list", pd.Series([[]] * len(df), index=df.index)).map(
            lambda xs: {x.lower() for x in xs}
        )
        adult = labels.map(lambda s: bool(s & ADULT_TAGS))
        lines.append(f"- Games with adult tags {sorted(ADULT_TAGS)}: {adult.sum():,} ({adult.mean():.1%}).")
    if "about_len" in df:
        a = df["about_len"]
        lines.append(
            f"- Description length (words): median {int(a.median())}, p90 {int(a.quantile(0.9))}; "
            f"empty: {(a == 0).mean():.1%}."
        )
    lines.append("")


# ----------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", help="local parquet/CSV export instead of downloading from Hugging Face")
    ap.add_argument("--image-sample", type=int, default=100, help="games to test image URLs for (0 = skip)")
    ap.add_argument("--min-reviews", type=int, default=50, help="review threshold for the per-genre tables")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/explore")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = add_derived(load_games(args.parquet))
    print(f"Loaded {len(df):,} games.")

    lines = [f"# Data exploration: {DATASET}\n", f"Games loaded: {len(df):,}\n"]
    check_success(df, out, lines)
    check_tiers(df, out, lines, args.min_reviews)
    print(f"Checking {args.image_sample} image URLs (this takes a minute)...")
    check_images(df, out, lines, args.image_sample, args.seed)
    check_snapshot(df, out, lines)
    check_content(df, lines)

    summary = "\n".join(lines)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"Saved tables and charts to {out}/")


if __name__ == "__main__":
    main()
