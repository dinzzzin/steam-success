# Steam game success by development scale

Which kinds of games succeed at each development scale (AAA vs. indie)? A multimodal
deep learning project using Steam store descriptions and images.

## Setup

```bash
uv sync
```

## Step 1: data feasibility checks

```bash
uv run python scripts/explore_data.py                 # downloads the dataset from Hugging Face
uv run python scripts/explore_data.py --image-sample 200 --min-reviews 100
```

Results land in `outputs/explore/` (`summary.md`, CSV tables, charts).

## Data

- FronkonGames, *Steam Games Dataset* (CC BY 4.0): https://huggingface.co/datasets/FronkonGames/steam-games-dataset
  Built from the Steam API and SteamSpy.
