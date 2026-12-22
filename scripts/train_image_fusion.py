"""Add images: frozen CLIP image features -> small MLP, then late fusion with the text model.

1. Embed each game's header image and first screenshot with a frozen CLIP vision encoder
   (cached to outputs/embeddings/clip_images.npy, so this only runs once).
2. Train an MLP on [header, screenshot] features to predict success_pct (train split),
   early-stopped on validation Spearman.
3. Late fusion: fused = w * text_pred + (1 - w) * image_pred, with w chosen on validation.
   Text predictions for every game come from the saved text embeddings + text head, so the
   text encoder does not need to run again.

    uv run python scripts/train_image_fusion.py
    uv run python scripts/train_image_fusion.py --text-name text_distilbert --clip openai/clip-vit-base-patch32
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from transformers import CLIPImageProcessor, CLIPModel

from common import evaluate, format_metrics, load_games, save_results

EMB = Path("outputs/embeddings")


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def clip_features(paths: list, model, processor, device, batch_size=64) -> np.ndarray:
    """CLIP image embedding per path; a zero vector where the image is missing."""
    dim = model.config.projection_dim
    out = np.zeros((len(paths), dim), dtype=np.float32)
    valid = [i for i, p in enumerate(paths) if isinstance(p, str) and Path(p).exists()]
    for start in range(0, len(valid), batch_size):
        idx = valid[start:start + batch_size]
        imgs = [Image.open(paths[i]).convert("RGB") for i in idx]
        pix = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        feats = model.get_image_features(pixel_values=pix)
        if not torch.is_tensor(feats):  # newer transformers return an output object
            emb = getattr(feats, "image_embeds", None)
            feats = emb if emb is not None else feats.pooler_output
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        out[idx] = feats.cpu().numpy()
        if (start // batch_size) % 20 == 0:
            print(f"  {start + len(idx):,}/{len(valid):,} images", flush=True)
    return out


def load_or_compute_clip(df: pd.DataFrame, clip_name: str, device) -> np.ndarray:
    cache = EMB / "clip_images.npy"
    index = EMB / "clip_images_index.parquet"
    if cache.exists() and index.exists():
        ids = pd.read_parquet(index)["appid"].to_numpy()
        if len(ids) == len(df) and (ids == df["appid"].to_numpy()).all():
            print(f"Using cached CLIP features: {cache}")
            return np.load(cache)
    print(f"Computing CLIP features with {clip_name} (one-time)...")
    model = CLIPModel.from_pretrained(clip_name).to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(clip_name)
    header = clip_features(df["header_path"].tolist(), model, processor, device)
    shot = clip_features(df["shot_path"].tolist(), model, processor, device)
    feats = np.hstack([header, shot])
    EMB.mkdir(parents=True, exist_ok=True)
    np.save(cache, feats)
    df[["appid"]].to_parquet(index, index=False)
    return feats


def text_predictions(df: pd.DataFrame, text_name: str) -> np.ndarray:
    """Re-create the text model's prediction for every game from its saved embeddings + head."""
    emb = np.load(EMB / f"{text_name}.npy")
    ids = pd.read_parquet(EMB / f"{text_name}_index.parquet")["appid"].to_numpy()
    order = pd.Series(np.arange(len(ids)), index=ids).loc[df["appid"]].to_numpy()
    state = torch.load(f"outputs/models/{text_name}.pt", map_location="cpu", weights_only=False)["state_dict"]
    w, b = state["head.1.weight"].numpy(), state["head.1.bias"].numpy()
    return (emb[order] @ w.T + b).ravel()


class ImageMLP(nn.Module):
    def __init__(self, dim_in: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(x_tr, y_tr, x_va, va_df, epochs=60, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = ImageMLP(x_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    xt, yt = torch.tensor(x_tr), torch.tensor(y_tr, dtype=torch.float32)
    xv = torch.tensor(x_va)
    best, best_state, patience = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            j = perm[i:i + 256]
            loss = nn.functional.mse_loss(model(xt[j]), yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            sp = evaluate(va_df, model(xv).numpy())["all"]["spearman"]
        if sp > best:
            best, best_state, patience = sp, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= 8:
                break
        if epoch % 5 == 0:
            print(f"  epoch {epoch} val spearman {sp:.3f} (best {best:.3f})")
    model.load_state_dict(best_state)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-name", default="text_distilbert")
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    args = ap.parse_args()

    df = load_games().reset_index(drop=True)
    feats = load_or_compute_clip(df, args.clip, pick_device())
    masks = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
    parts = {s: df[m] for s, m in masks.items()}

    print("\nTraining image MLP...")
    model = train_mlp(feats[masks["train"]], df.loc[masks["train"], "success_pct"].to_numpy(),
                      feats[masks["val"]], parts["val"])
    with torch.no_grad():
        img_pred = model(torch.tensor(feats)).numpy()

    img_val, img_test = evaluate(parts["val"], img_pred[masks["val"]]), evaluate(parts["test"], img_pred[masks["test"]])
    print(f"\nImage only, test:\n{format_metrics(img_test)}")
    save_results("image_clip_mlp", {"clip": args.clip}, img_val, img_test, parts["test"], img_pred[masks["test"]])
    Path("outputs/models").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dim_in": feats.shape[1], "clip": args.clip},
               "outputs/models/image_clip_mlp.pt")

    txt_pred = text_predictions(df, args.text_name)
    print(f"\nText model re-created from embeddings, test spearman "
          f"{evaluate(parts['test'], txt_pred[masks['test']])['all']['spearman']:.3f} (should match train_text.py)")

    best_w, best_sp = 1.0, -1.0
    for w in np.linspace(0, 1, 21):
        sp = evaluate(parts["val"], w * txt_pred[masks["val"]] + (1 - w) * img_pred[masks["val"]])["all"]["spearman"]
        if sp > best_sp:
            best_w, best_sp = float(w), sp
    fused = best_w * txt_pred + (1 - best_w) * img_pred
    fus_val, fus_test = evaluate(parts["val"], fused[masks["val"]]), evaluate(parts["test"], fused[masks["test"]])
    print(f"\nFusion weight on text (chosen on val): {best_w:.2f}\nText + image, test:\n{format_metrics(fus_test)}")
    out = save_results("fusion_text_image", {"text": args.text_name, "clip": args.clip, "w_text": best_w},
                       fus_val, fus_test, parts["test"], fused[masks["test"]])

    pd.DataFrame({"appid": df["appid"], "text_pred": txt_pred, "image_pred": img_pred, "fused_pred": fused}) \
        .to_parquet(EMB / "all_predictions.parquet", index=False)
    print(f"\nSaved results to {out.parent}/image_clip_mlp and {out}")


if __name__ == "__main__":
    main()
