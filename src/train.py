"""
src/train.py

Training script with a simple PyTorch loop, now enhanced to record training history
and automatically save training curves (train loss and validation F1) and history JSON.

Usage:
    python src/train.py --exp_name exp_xlmr --model_name xlm-roberta-base --epochs 3

Key args:
    --model_name: xlm-roberta-base or bert-base-multilingual-cased (toggle)
    --mode: text | combined_text | loc_prefixed
    --fusion: if True, use FusionModel (bert + loc embedding)

This file is an updated version that saves:
- models/<exp_name>/best_model.pt
- results/train_history.json
- figures/train_loss.png
- figures/val_f1.png

"""

import os
import argparse
import random
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import TweetDataset, collate_fn
from model import FusionModel, TextOnlyModel
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, classification_report
import matplotlib
# Use a non-interactive backend to ensure plotting works in headless environments
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import logging
logging.basicConfig(level=logging.INFO)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro")
    }


def train_epoch(model, loader, optimizer, device):
    model.train()
    losses = []
    for batch in tqdm(loader, desc="train"):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        loc_cat = batch["loc_cat"].to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, loc_cat=loc_cat, labels=labels) if hasattr(model, "loc_emb") else model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = out["loss"]
        # guard if loss is None for some reason
        if loss is None:
            continue
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    return float(np.mean(losses)) if len(losses) > 0 else 0.0


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in tqdm(loader, desc="eval"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        loc_cat = batch["loc_cat"].to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, loc_cat=loc_cat) if hasattr(model, "loc_emb") else model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out["logits"]
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
    metrics = compute_metrics(all_labels, all_preds)
    return metrics, all_labels, all_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="xlm-roberta-base")
    parser.add_argument("--mode", default="loc_prefixed", choices=["text", "combined_text", "loc_prefixed"])
    parser.add_argument("--fusion", action="store_true", help="Use fusion model with loc embedding")
    parser.add_argument("--train_path", default="data/processed/train.parquet")
    parser.add_argument("--val_path", default="data/processed/test.parquet")
    parser.add_argument("--exp_name", default="exp")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    train_ds = TweetDataset(args.train_path, model_name=args.model_name, max_len=args.max_len, mode=args.mode)
    val_ds = TweetDataset(args.val_path, model_name=args.model_name, max_len=args.max_len, mode=args.mode)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn)

    # instantiate model
    if args.fusion:
        # infer loc_vocab_size from training data
        loc_vocab_size = int(train_ds.df["loc_cat"].max()) + 2
        model = FusionModel(model_name=args.model_name, loc_vocab_size=max(loc_vocab_size, 10))
    else:
        model = TextOnlyModel(model_name=args.model_name)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # experiment outputs
    out_dir = os.path.join("models", args.exp_name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # prepare history recording
    history = {"train_loss": [], "val_f1": [], "val_precision": [], "val_recall": [], "val_acc": []}

    best_f1 = -1.0
    for epoch in range(args.epochs):
        logging.info(f"Epoch {epoch+1}/{args.epochs}")
        train_loss = train_epoch(model, train_loader, optimizer, device)
        logging.info(f"Train loss: {train_loss:.4f}")
        metrics, _, _ = evaluate(model, val_loader, device)
        logging.info(f"Validation metrics: {metrics}")

        # record history
        history["train_loss"].append(train_loss)
        history["val_f1"].append(metrics.get("f1_macro", 0.0))
        history["val_precision"].append(metrics.get("precision", 0.0))
        history["val_recall"].append(metrics.get("recall", 0.0))
        history["val_acc"].append(metrics.get("accuracy", 0.0))

        # save model if improved
        if metrics.get("f1_macro", 0.0) > best_f1:
            best_f1 = metrics["f1_macro"]
            save_path = os.path.join(out_dir, "best_model.pt")
            torch.save(model.state_dict(), save_path)
            logging.info(f"Saved best model to {save_path} with f1_macro={best_f1:.4f}")

    # final evaluation and classification report
    metrics, y_true, y_pred = evaluate(model, val_loader, device)
    logging.info("Final validation metrics: " + str(metrics))
    logging.info("Classification report:\n" + classification_report(y_true, y_pred, digits=4))

    # save history to JSON
    history_path = os.path.join("results", f"{args.exp_name}_train_history.json")
    with open(history_path, "w") as fh:
        json.dump(history, fh, indent=2)
    logging.info(f"Saved training history to {history_path}")

    # save plots (train loss and val f1)
    try:
        plt.figure()
        plt.plot(history["train_loss"], marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("Train Loss")
        plt.title("Training Loss")
        plt.grid(True)
        loss_fig = os.path.join("figures", f"{args.exp_name}_train_loss.png")
        plt.savefig(loss_fig)
        plt.close()

        plt.figure()
        plt.plot(history["val_f1"], marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("Validation F1 (macro)")
        plt.title("Validation F1 (macro)")
        plt.grid(True)
        f1_fig = os.path.join("figures", f"{args.exp_name}_val_f1.png")
        plt.savefig(f1_fig)
        plt.close()

        logging.info(f"Saved training figures to {loss_fig} and {f1_fig}")
    except Exception as e:
        logging.warning(f"Failed to save plots: {e}")


if __name__ == "__main__":
    main()
