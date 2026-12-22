"""Gradio demo: predict how a game would do at a given development scale.

    uv run python app.py            # then open the local URL it prints

Tab 1 "Predict": enter a game pitch (name, genres, description), pick a tier, optionally add a
capsule image. Shows the predicted success percentile for that tier and the most similar
existing games in the same tier.
Tab 2 "Genre rankings": the per-tier genre and cluster rankings from scripts/analyze_genres.py.

Needs: data/games.parquet, outputs/models/text_distilbert.pt, outputs/embeddings/text_distilbert.npy.
Image scoring also needs outputs/models/image_clip_mlp.pt and outputs/results/fusion_text_image/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from common import game_text, load_games  # noqa: E402
from train_image_fusion import ImageMLP  # noqa: E402
from train_text import TextRegressor, pick_device  # noqa: E402

TEXT_NAME = "text_distilbert"
TIER_CHOICES = {"Indie": "indie", "Mid-size": "mid", "AAA (big publisher)": "aaa"}
ANALYSIS = Path("outputs/analysis")

device = pick_device()
games = load_games().reset_index(drop=True)
GENRES = sorted({g for gs in games["genres"] for g in gs})

# Text model
ckpt = torch.load(f"outputs/models/{TEXT_NAME}.pt", map_location="cpu", weights_only=False)
cfg = ckpt["config"]
tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
text_model = TextRegressor(cfg["model"])
text_model.load_state_dict(ckpt["state_dict"])
text_model.to(device).eval()

emb = np.load(f"outputs/embeddings/{TEXT_NAME}.npy")
emb_ids = pd.read_parquet(f"outputs/embeddings/{TEXT_NAME}_index.parquet")["appid"].to_numpy()
emb = emb[pd.Series(np.arange(len(emb_ids)), index=emb_ids).loc[games["appid"]].to_numpy()]
emb_norm = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-8)

# Optional image model
image_ready = Path("outputs/models/image_clip_mlp.pt").exists() and \
    Path("outputs/results/fusion_text_image/metrics.json").exists()
if image_ready:
    img_ckpt = torch.load("outputs/models/image_clip_mlp.pt", map_location="cpu", weights_only=False)
    image_mlp = ImageMLP(img_ckpt["dim_in"])
    image_mlp.load_state_dict(img_ckpt["state_dict"])
    image_mlp.eval()
    clip_model = CLIPModel.from_pretrained(img_ckpt["clip"]).to(device).eval()
    clip_proc = CLIPImageProcessor.from_pretrained(img_ckpt["clip"])
    W_TEXT = json.loads(Path("outputs/results/fusion_text_image/metrics.json").read_text())["config"]["w_text"]


@torch.no_grad()
def embed_text(text: str) -> tuple[float, np.ndarray]:
    enc = tokenizer([text], truncation=True, max_length=cfg["max_len"], return_tensors="pt").to(device)
    e = text_model.embed(enc["input_ids"], enc["attention_mask"])
    return float(text_model.head(e).squeeze()), e[0].float().cpu().numpy()


@torch.no_grad()
def image_score(img) -> float:
    pix = clip_proc(images=[img.convert("RGB")], return_tensors="pt")["pixel_values"].to(device)
    f = clip_model.get_image_features(pixel_values=pix)
    if not torch.is_tensor(f):
        e = getattr(f, "image_embeds", None)
        f = e if e is not None else f.pooler_output
    f = torch.nn.functional.normalize(f.float(), dim=-1).cpu()
    # The MLP was trained on [header, screenshot]; the one uploaded image fills both slots.
    return float(image_mlp(torch.cat([f, f], dim=-1)).squeeze())


def describe(pct: float) -> str:
    pct = float(np.clip(pct, 0, 1))
    if pct >= 0.75:
        verdict = "likely a hit for this tier (top 25%)"
    elif pct >= 0.5:
        verdict = "above average for this tier"
    elif pct >= 0.25:
        verdict = "below average for this tier"
    else:
        verdict = "likely to struggle for this tier"
    return (f"**Predicted success percentile: {pct:.2f}**: would out-perform about {pct:.0%} of "
            f"comparable games, {verdict}.")


def predict(name, genres, description, tier_label, image):
    if not description or len(description.split()) < 10:
        return "Please write a description of at least 10 words.", None
    tier = TIER_CHOICES[tier_label]
    row = {"tier": tier, "name": name or "Untitled", "genres": genres or [], "about": description}
    txt_pred, vec = embed_text(game_text(row, with_tier=not cfg.get("no_tier", False)))

    lines = [describe(txt_pred), f"- Text model: {np.clip(txt_pred, 0, 1):.2f}"]
    if image is not None and image_ready:
        img_pred = image_score(image)
        fused = W_TEXT * txt_pred + (1 - W_TEXT) * img_pred
        lines = [describe(fused), f"- Text model: {np.clip(txt_pred, 0, 1):.2f}",
                 f"- Image model: {np.clip(img_pred, 0, 1):.2f}",
                 f"- Combined ({W_TEXT:.2f} text weight, chosen on validation data): {np.clip(fused, 0, 1):.2f}"]
    elif image is not None:
        lines.append("- (Image model not trained yet, so the image was ignored.)")

    sims = emb_norm @ (vec / max(np.linalg.norm(vec), 1e-8))
    same = np.where(games["tier"].to_numpy() == tier)[0]
    top = same[np.argsort(-sims[same])[:8]]
    table = games.loc[top, ["name", "release_year", "reviews_total", "success_pct"]].copy()
    table["genres"] = games.loc[top, "genres"].map(", ".join)
    table["similarity"] = sims[top].round(3)
    table["success_pct"] = table["success_pct"].round(2)
    table = table.rename(columns={"reviews_total": "reviews", "success_pct": "actual success"})
    return "\n".join(lines), table


with gr.Blocks(title="Game Success by Scale") as demo:
    gr.Markdown("# What kinds of games succeed at each development scale?\n"
                "Predictions come from a fine-tuned DistilBERT text model (plus a CLIP image model when an "
                "image is given), trained on 27k Steam games. Success is a game's review-count percentile "
                "among games of the same tier and release year.")
    with gr.Tab("Predict"):
        with gr.Row():
            with gr.Column():
                name = gr.Textbox(label="Game name")
                tier = gr.Radio(list(TIER_CHOICES), value="Indie", label="Development scale")
                genres = gr.Dropdown(GENRES, multiselect=True, label="Genres")
                desc = gr.Textbox(label="Store description", lines=8,
                                  placeholder="Describe the game as it would appear on its store page...")
                image = gr.Image(type="pil", label="Capsule image (optional)")
                btn = gr.Button("Predict", variant="primary")
            with gr.Column():
                result = gr.Markdown()
                similar = gr.Dataframe(label="Most similar games in this tier", wrap=True)
        btn.click(predict, [name, genres, desc, tier, image], [result, similar])
        examples = games[games["split"] == "test"].sample(3, random_state=1)
        gr.Examples([[r["name"], r["genres"], r["about"][:1500],
                      {v: k for k, v in TIER_CHOICES.items()}[r["tier"]], None] for _, r in examples.iterrows()],
                    [name, genres, desc, tier, image], label="Examples from the test set")
    with gr.Tab("Genre rankings"):
        for png, caption in [("genre_rank_by_tier.png", "Steam genres"),
                             ("cluster_rank_by_tier.png", "Learned clusters")]:
            if (ANALYSIS / png).exists():
                gr.Image(str(ANALYSIS / png), label=caption, show_label=True)
        if (ANALYSIS / "genre_rank_by_tier.csv").exists():
            gr.Dataframe(pd.read_csv(ANALYSIS / "genre_rank_by_tier.csv").round(3), label="Genre ranking table")
        else:
            gr.Markdown("Run `uv run python scripts/analyze_genres.py` to generate the rankings.")

if __name__ == "__main__":
    demo.launch()
