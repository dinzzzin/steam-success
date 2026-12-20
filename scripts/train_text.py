"""Fine-tune a pretrained text encoder to predict game success from the store page text.

Model: pretrained transformer encoder -> mean pooling -> dropout -> linear head, trained with
MSE on success_pct (the within-tier, within-year review-count percentile). The best epoch is
chosen by validation Spearman correlation.

    uv run python scripts/train_text.py --max-train 2000 --epochs 1      # quick smoke test
    uv run python scripts/train_text.py                                  # full run
    uv run python scripts/train_text.py --no-tier --name text_no_tier    # ablation

Outputs
    outputs/results/<name>/metrics.json, test_predictions.parquet
    outputs/models/<name>.pt                 best weights (for the demo)
    outputs/embeddings/<name>.npy            pooled embedding for every game (for clustering / fusion)
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import evaluate, format_metrics, game_text, load_games, save_results


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TextRegressor(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.1, freeze_encoder: bool = False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def embed(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)

    def forward(self, input_ids, attention_mask):
        return self.head(self.embed(input_ids, attention_mask)).squeeze(-1)


def make_loader(texts, targets, tokenizer, max_len, batch_size, shuffle):
    items = list(zip(texts, targets))

    def collate(batch):
        enc = tokenizer([t for t, _ in batch], truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([y for _, y in batch], dtype=torch.float32)
        return enc

    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device, return_embeddings=False):
    model.eval()
    preds, embs = [], []
    for batch in loader:
        ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
        emb = model.embed(ids, mask)
        preds.append(model.head(emb).squeeze(-1).float().cpu())
        if return_embeddings:
            embs.append(emb.float().cpu())
    preds = torch.cat(preds).numpy()
    return (preds, torch.cat(embs).numpy()) if return_embeddings else preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--name", default="text_distilbert")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-train", type=int, help="subsample the training set (quick runs)")
    ap.add_argument("--no-tier", action="store_true", help="do not prepend the tier token to the text")
    ap.add_argument("--freeze-encoder", action="store_true", help="train only the head (much faster)")
    ap.add_argument("--no-embeddings", action="store_true", help="skip saving embeddings for all games")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = pick_device()
    print(f"Device: {device}")

    df = load_games()
    df["text"] = [game_text(r, with_tier=not args.no_tier) for _, r in df.iterrows()]
    train = df[df["split"] == "train"]
    if args.max_train and len(train) > args.max_train:
        train = train.sample(args.max_train, random_state=args.seed)
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = TextRegressor(args.model, freeze_encoder=args.freeze_encoder).to(device)

    def loader(part, shuffle=False):
        return make_loader(part["text"].tolist(), part["success_pct"].tolist(), tokenizer,
                           args.max_len, args.batch_size, shuffle)

    train_dl, val_dl = loader(train, shuffle=True), loader(val)
    params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr if not args.freeze_encoder else max(args.lr, 1e-3)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    loss_fn = nn.MSELoss()

    best_state, best_val, best_spearman = None, None, -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, batch in enumerate(train_dl, 1):
            pred = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss = loss_fn(pred, batch["labels"].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            if step % 100 == 0 or step == len(train_dl):
                rate = step / (time.time() - t0)
                eta = (len(train_dl) - step) / rate / 60
                print(f"epoch {epoch} step {step}/{len(train_dl)} loss {running / step:.4f} "
                      f"({rate:.1f} it/s, ~{eta:.0f} min left)", flush=True)

        val_res = evaluate(val, predict(model, val_dl, device))
        print(f"\nEpoch {epoch} validation:\n{format_metrics(val_res)}\n")
        if val_res["all"]["spearman"] > best_spearman:
            best_spearman, best_val = val_res["all"]["spearman"], val_res
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state)
    test_pred = predict(model, loader(test), device)
    test_res = evaluate(test, test_pred)
    print(f"Test (best epoch by val spearman):\n{format_metrics(test_res)}")

    config = {k: v for k, v in vars(args).items()}
    out = save_results(args.name, config, best_val, test_res, test, test_pred)
    Path("outputs/models").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "config": config}, f"outputs/models/{args.name}.pt")

    if not args.no_embeddings:
        print("Embedding all games...")
        _, emb = predict(model, loader(df), device, return_embeddings=True)
        Path("outputs/embeddings").mkdir(parents=True, exist_ok=True)
        np.save(f"outputs/embeddings/{args.name}.npy", emb)
        df[["appid"]].to_parquet(f"outputs/embeddings/{args.name}_index.parquet", index=False)
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
