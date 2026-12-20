"""Build the clean modeling dataset: filters, developer tiers, success labels, splits, images.

Steps
  1. Load the Steam Games Dataset (Hugging Face) or a local parquet copy.
  2. Filter: >= MIN_REVIEWS reviews, released 2007 or later and at least RECENT_DAYS before
     the snapshot date, no adult tags, non-empty description.
  3. Developer tier: aaa (known large publisher) / indie (Indie genre or tag) / mid (everything else).
  4. Success labels, computed within each (tier, release year) group so AAA and indie games
     and old and new games are only compared to their peers:
       success_pct  - percentile of log(1 + total reviews), 0..1   (main regression target)
       hit          - 1 if success_pct >= 0.75                      (classification target)
       positive_ratio - share of positive reviews                   (secondary target)
  5. Train / val / test split (80/10/10), stratified by tier.
  6. Download the header image and first screenshot for each game, resized (optional).

Run from the repo root:
    uv run python scripts/prepare_data.py                    # full run with images
    uv run python scripts/prepare_data.py --no-images        # table only, fast
    uv run python scripts/prepare_data.py --max-games 2000   # small dev subset

Outputs (in data/, which git ignores):
    data/games.parquet             one row per game with text, tier, labels, split, image paths
    data/images/header/<appid>.jpg
    data/images/shot/<appid>.jpg
"""

from __future__ import annotations

import argparse
import io
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

DATASET = "FronkonGames/steam-games-dataset"

MIN_REVIEWS = 50
MIN_YEAR = 2007
RECENT_DAYS = 180          # games newer than this have not had time to collect reviews
HIT_THRESHOLD = 0.75
IMAGE_MAX_SIDE = 384       # keeps the image folder small; models resize to 224 anyway
SEED = 0

# Large publishers, matched on word boundaries against the Publishers field.
# Review data/aaa_check.csv after a run and extend or prune this list.
AAA_PUBLISHERS = [
    "electronic arts", "ubisoft", "activision", "blizzard entertainment", "bethesda softworks",
    "square enix", "capcom", "bandai namco", "sega", "warner bros", "2k", "2k games",
    "take-two interactive", "rockstar games", "xbox game studios", "microsoft studios",
    "playstation publishing", "sony interactive entertainment", "cd projekt red", "konami",
    "koei tecmo", "deep silver", "plaion", "focus entertainment", "paradox interactive",
    "krafton", "nexon", "netease games", "tencent", "thq nordic", "nintendo",
]
AAA_RE = re.compile(r"\b(" + "|".join(re.escape(p) for p in AAA_PUBLISHERS) + r")\b", re.I)

ADULT_TAGS = {"nudity", "sexual content", "hentai", "nsfw"}

# Steam also sells software. An app with one of these genres and no actual game genre is dropped.
SOFTWARE_GENRES = {
    "accounting", "web publishing", "video production", "game development", "utilities",
    "animation & modeling", "design & illustration", "software training", "photo editing",
    "education", "audio production",
}
GAME_GENRES = {
    "action", "adventure", "rpg", "strategy", "simulation", "casual", "sports", "racing",
    "massively multiplayer",
}

FIELDS = {
    "appid": ["AppID", "app_id"],
    "name": ["Name"],
    "release": ["Release date", "release_date"],
    "positive": ["Positive"],
    "negative": ["Negative"],
    "price": ["Price"],
    "about": ["About the game", "about_the_game"],
    "developers": ["Developers"],
    "publishers": ["Publishers"],
    "genres": ["Genres"],
    "tags": ["Tags"],
    "screenshots": ["Screenshots", "scrennshots"],
    "header": ["Header image", "header_image"],
}


# ----------------------------------------------------------------------------- loading


def load_raw(parquet: str | None) -> pd.DataFrame:
    if parquet:
        df = pd.read_parquet(parquet)
    else:
        from datasets import load_dataset

        df = load_dataset(DATASET, split="train").to_pandas()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    rename, missing = {}, []
    for key, cands in FIELDS.items():
        hit = next((lower[c.lower()] for c in cands if c.lower() in lower), None)
        if hit:
            rename[hit] = key
        else:
            missing.append(key)
    required = {"appid", "name", "release", "positive", "negative", "about", "publishers", "genres"}
    if required & set(missing):
        raise SystemExit(f"Missing required columns {sorted(required & set(missing))}; "
                         f"available: {list(df.columns)}")
    if missing:
        print(f"[warn] optional columns not found: {missing}")
    return df.rename(columns=rename)[[k for k in FIELDS if k not in missing]]


def to_list(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    try:
        return [str(v).strip() for v in value if str(v).strip()]
    except TypeError:
        return []


def clean_text(text) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text or ""))
    return re.sub(r"\s+", " ", text).strip()


# ----------------------------------------------------------------------------- cleaning and labels


def build_table(df: pd.DataFrame, max_games: int | None) -> pd.DataFrame:
    df = df.copy()
    for key in ("genres", "tags", "publishers", "developers", "screenshots"):
        if key in df:
            df[key] = df[key].map(to_list)
        else:
            df[key] = [[] for _ in range(len(df))]

    df["positive"] = df["positive"].fillna(0).astype(int)
    df["negative"] = df["negative"].fillna(0).astype(int)
    df["reviews_total"] = df["positive"] + df["negative"]
    df["release_dt"] = pd.to_datetime(df["release"], errors="coerce", format="mixed")
    df["release_year"] = df["release_dt"].dt.year
    df["about"] = df["about"].map(clean_text)

    n0 = len(df)
    snapshot = df["release_dt"].max()
    cutoff = snapshot - pd.Timedelta(days=RECENT_DAYS)
    labels = (df["genres"] + df["tags"]).map(lambda xs: {x.lower() for x in xs})
    genre_set = df["genres"].map(lambda xs: {x.lower() for x in xs})
    is_software = genre_set.map(lambda s: bool(s & SOFTWARE_GENRES) and not (s & GAME_GENRES))
    print(f"Software apps (non-games) dropped: {is_software.sum():,}")
    keep = (
        ~is_software
        &
        (df["reviews_total"] >= MIN_REVIEWS)
        & df["release_dt"].notna()
        & (df["release_year"] >= MIN_YEAR)
        & (df["release_dt"] <= cutoff)
        & ~labels.map(lambda s: bool(s & ADULT_TAGS))
        & (df["about"].str.split().str.len() >= 10)
    )
    df, labels = df[keep].copy(), labels[keep]
    df = df.drop_duplicates("appid")
    print(f"Filtered {n0:,} -> {len(df):,} games "
          f"(>= {MIN_REVIEWS} reviews, {MIN_YEAR} to {cutoff:%Y-%m-%d}, no adult tags, has description)")

    is_aaa = df["publishers"].map(lambda ps: bool(AAA_RE.search(" | ".join(ps))))
    is_indie = labels.loc[df.index].map(lambda s: "indie" in s)
    df["tier"] = np.where(is_aaa, "aaa", np.where(is_indie, "indie", "mid"))
    # "Indie" is a tier, not a genre, from here on.
    df["genres"] = df["genres"].map(lambda gs: [g for g in gs if g.lower() != "indie"])

    if max_games and len(df) > max_games:
        frac = max_games / len(df)
        picked = [g.sample(max(1, round(frac * len(g))), random_state=SEED).index
                  for _, g in df.groupby("tier")]
        df = df.loc[np.concatenate(picked)]
        print(f"Subsampled to {len(df):,} games (--max-games)")

    # Success: percentile of log reviews within (tier, release year).
    df["log_reviews"] = np.log1p(df["reviews_total"])
    df["success_pct"] = df.groupby(["tier", "release_year"])["log_reviews"].rank(pct=True)
    group_size = df.groupby(["tier", "release_year"])["appid"].transform("size")
    df["small_group"] = group_size < 20  # percentiles in tiny groups are noisy; flag for analysis
    df["hit"] = (df["success_pct"] >= HIT_THRESHOLD).astype(int)
    df["positive_ratio"] = df["positive"] / df["reviews_total"]

    df["split"] = assign_splits(df)
    return df.reset_index(drop=True)


def assign_splits(df: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(SEED)
    split = pd.Series("train", index=df.index)
    for _, idx in df.groupby("tier").groups.items():
        idx = rng.permutation(np.asarray(idx))
        n = len(idx)
        n_val, n_test = int(round(0.1 * n)), int(round(0.1 * n))
        split.loc[idx[:n_val]] = "val"
        split.loc[idx[n_val:n_val + n_test]] = "test"
    return split


# ----------------------------------------------------------------------------- images


def fetch_image(url: str, dest: Path, session: requests.Session) -> bool:
    if dest.exists():
        return True
    for _ in range(2):
        try:
            r = session.get(url, timeout=15)
            if r.status_code != 200:
                continue
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            img.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest, "JPEG", quality=85)
            return True
        except (requests.RequestException, OSError):
            continue
    return False


def download_images(df: pd.DataFrame, root: Path, workers: int) -> pd.DataFrame:
    jobs = []
    for i, row in df.iterrows():
        if isinstance(row.get("header"), str) and row["header"]:
            jobs.append((i, "header_path", row["header"], root / "header" / f"{row['appid']}.jpg"))
        if row["screenshots"]:
            jobs.append((i, "shot_path", row["screenshots"][0], root / "shot" / f"{row['appid']}.jpg"))

    df["header_path"], df["shot_path"] = None, None
    session = requests.Session()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_image, url, dest, session): (i, col, dest)
                   for i, col, url, dest in jobs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="images"):
            i, col, dest = futures[fut]
            if fut.result():
                df.at[i, col] = dest.as_posix()
    return df


# ----------------------------------------------------------------------------- main


def report(df: pd.DataFrame) -> None:
    print("\nGames per tier and split:")
    print(pd.crosstab(df["tier"], df["split"], margins=True).to_string())
    print("\nMedian reviews / hit rate / small-group share by tier:")
    print(df.groupby("tier").agg(median_reviews=("reviews_total", "median"),
                                 hit_rate=("hit", "mean"),
                                 small_group=("small_group", "mean")).round(3).to_string())
    for col in ("header_path", "shot_path"):
        if col in df:
            print(f"{col}: {df[col].notna().mean():.1%} available")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", help="local copy of the raw dataset instead of Hugging Face")
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-games", type=int, help="tier-proportional subsample, for quick iteration")
    ap.add_argument("--no-images", action="store_true", help="skip image download")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = build_table(load_raw(args.parquet), args.max_games)

    aaa = df[df["tier"] == "aaa"]
    aaa.sample(min(50, len(aaa)), random_state=SEED)[
        ["name", "publishers", "developers", "release_year", "reviews_total"]
    ].to_csv(out / "aaa_check.csv", index=False)

    if not args.no_images:
        df = download_images(df, out / "images", args.workers)

    keep = ["appid", "name", "release_year", "price", "about", "genres", "tags", "developers",
            "publishers", "tier", "reviews_total", "positive", "negative", "positive_ratio",
            "log_reviews", "success_pct", "hit", "small_group", "split", "header_path", "shot_path"]
    df[[c for c in keep if c in df]].to_parquet(out / "games.parquet", index=False)

    report(df)
    print(f"\nSaved {len(df):,} games to {out / 'games.parquet'}; AAA sample for checking: {out / 'aaa_check.csv'}")


if __name__ == "__main__":
    main()