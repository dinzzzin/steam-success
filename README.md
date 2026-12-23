# Games success at development scale

Applied Deep Learning project. Using ~27k Steam games, I predict how successful a game is
*relative to games made at the same scale* (AAA, mid-size, indie) from its store page text and
images, then rank which genres and learned "styles" of game do best in each tier.

- **Success** = a game's percentile of review count among games of the same tier and release year
  (0.5 = typical for that tier).
- **Models** (PyTorch): fine-tuned DistilBERT on name + genres + description; a CLIP-feature MLP on
  the header image and first screenshot; late fusion of the two. A ridge regression on genres is the
  non-deep-learning baseline.
- Steam *user tags* are not used as model inputs: players add them, so popular games collect more,
  which would leak the label.

## Quick start: run the demo (about 5 minutes)

```bash
uv sync
uv run python scripts/download_models.py   # trained models + data from the GitHub release (~400 MB)
uv run python app.py                        # open the local URL it prints
```

The first run of the demo also downloads DistilBERT and CLIP from Hugging Face.
Results and charts are already in `outputs/analysis/` and `outputs/results/`.

## Rebuild everything from scratch

```bash
uv sync
```

## Run order

| Step | Command | Time (MacBook Air M-series) |
|---|---|---|
| 1. Data checks | `uv run python scripts/explore_data.py` | ~2 min |
| 2. Clean data, labels, splits, images | `uv run python scripts/prepare_data.py` | 15-30 min first time |
| 3. Genre baseline | `uv run python scripts/baseline_genres.py` | seconds |
| 4. Text model | `uv run python scripts/train_text.py` | ~60 min |
| 5. Image model + fusion | `uv run python scripts/train_image_fusion.py` | ~15 min |
| 6. Genre-by-tier analysis | `uv run python scripts/analyze_genres.py` | ~2 min |
| 7. Demo | `uv run python app.py` | open the printed local URL |

Outputs: `outputs/results/` (metrics and test predictions per model), `outputs/analysis/`
(rankings, charts, `summary.md`), `outputs/models/` (weights for the demo).

## Data

- FronkonGames, *Steam Games Dataset* (CC BY 4.0), built from the Steam API and SteamSpy:
  https://huggingface.co/datasets/FronkonGames/steam-games-dataset
- Images: Steam CDN header images and screenshots referenced by the dataset.
- Pretrained models: `distilbert-base-uncased`, `openai/clip-vit-base-patch32` (Hugging Face).