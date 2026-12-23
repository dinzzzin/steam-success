"""Download the trained models and data the demo needs, so app.py runs without retraining.

    uv run python scripts/download_models.py
    uv run python app.py

Fetches demo-artifacts.zip from the GitHub release and unpacks it into the repo:
    data/games.parquet
    outputs/models/text_distilbert.pt
    outputs/models/image_clip_mlp.pt
    outputs/embeddings/text_distilbert.npy
    outputs/embeddings/text_distilbert_index.parquet

To rebuild everything from scratch instead, follow the run order in README.md.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

URL = "https://github.com/dinzzzin/steam-success/releases/download/v1.0/demo-artifacts.zip"
NEEDED = [
    "data/games.parquet",
    "outputs/models/text_distilbert.pt",
    "outputs/models/image_clip_mlp.pt",
    "outputs/embeddings/text_distilbert.npy",
    "outputs/embeddings/text_distilbert_index.parquet",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--force", action="store_true", help="download even if the files already exist")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    if not args.force and all((root / p).exists() for p in NEEDED):
        print("All demo files are already here. Run: uv run python app.py")
        return

    print(f"Downloading {args.url}")
    r = requests.get(args.url, stream=True, timeout=60)
    r.raise_for_status()
    buf = io.BytesIO()
    total = int(r.headers.get("content-length", 0))
    with tqdm(total=total, unit="B", unit_scale=True) as bar:
        for chunk in r.iter_content(1 << 20):
            buf.write(chunk)
            bar.update(len(chunk))

    with zipfile.ZipFile(buf) as zf:
        for name in zf.namelist():
            dest = (root / name).resolve()
            if root not in dest.parents:  # never write outside the repo
                raise SystemExit(f"Refusing unsafe path in archive: {name}")
        zf.extractall(root)

    missing = [p for p in NEEDED if not (root / p).exists()]
    if missing:
        raise SystemExit(f"Download finished but these are missing: {missing}")
    print("Done. Run: uv run python app.py")


if __name__ == "__main__":
    main()
