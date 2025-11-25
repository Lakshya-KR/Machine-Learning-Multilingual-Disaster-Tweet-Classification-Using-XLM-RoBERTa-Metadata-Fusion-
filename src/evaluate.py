"""
src/evaluate.py

Load a trained model checkpoint and produce:
- classification report
- confusion matrix plot saved to figures/
- saves predictions CSV to results/

Usage:
    python src/evaluate.py --model_path models/exp_xlmr/best_model.pt --model_name xlm-roberta-base
"""

import os
import argparse
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from dataset import TweetDataset, collate_fn
from model import FusionModel, TextOnlyModel
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import logging
logging.basicConfig(level=logging.INFO)

def load_model_for_eval(model_path, model_name="xlm-roberta-base", fusion=False, device=None, train_path=None):
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    # init model type matching training choices
    if fusion:
        # try to infer loc vocab size from processed data if provided
        loc_vocab_size = 50
        if train_path and os.path.exists(train_path):
            df = pd.read_parquet(train_path)
            loc_vocab_size = int(df["loc_cat"].max()) + 2
        model = FusionModel(model_name=model_name, loc_vocab_size=max(loc_vocab_size, 10))
    else:
        model = TextOnlyModel(model_name=model_name)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

def evaluate_and_save(model, device, val_path="data/processed/test.parquet", mode="loc_prefixed", out_prefix="results/eval"):
    ds = TweetDataset(val_path, model_name="xlm-roberta-base", mode=mode)
    loader = DataLoader(ds, batch_size=64, collate_fn=collate_fn)
    all_preds, all_labels = [], []
    texts = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            loc_cat = batch["loc_cat"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, loc_cat=loc_cat) if hasattr(model, "loc_emb") else model(input_ids=input_ids, attention_mask=attention_mask)
            logits = out["logits"]
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    # reports
    report = classification_report(all_labels, all_preds, output_dict=True)
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(f"{out_prefix}_classification_report.csv")
    # confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    fig_path = f"{out_prefix}_confusion_matrix.png"
    plt.savefig(fig_path)
    logging.info(f"Saved confusion matrix to {fig_path}")
    return report_df, cm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--model_name", default="xlm-roberta-base")
    parser.add_argument("--fusion", action="store_true")
    parser.add_argument("--val_path", default="data/processed/test.parquet")
    parser.add_argument("--mode", default="loc_prefixed")
    args = parser.parse_args()

    model, device = load_model_for_eval(args.model_path, model_name=args.model_name, fusion=args.fusion, train_path="data/processed/train.parquet")
    report_df, cm = evaluate_and_save(model, device, val_path=args.val_path, mode=args.mode, out_prefix="results/eval")
    print(report_df)
    print("Confusion matrix:\n", cm)

if __name__ == "__main__":
    main()
