"""
src/dataset.py

Implements a PyTorch Dataset wrapper for processed parquet files.

Usage:
    from dataset import TweetDataset
    ds = TweetDataset("data/processed/train.parquet", model_name="xlm-roberta-base", mode="loc_prefixed")
Modes:
    - text: uses the original `text` column
    - combined_text: uses `combined_text` (keyword + text)
    - loc_prefixed: prepends `loc_prefix` to `combined_text` (if available)
"""

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import pandas as pd
import logging
logging.basicConfig(level=logging.INFO)

class TweetDataset(Dataset):
    def __init__(self, path, model_name="xlm-roberta-base", max_len=128, mode="loc_prefixed"):
        """
        Args:
            path: path to processed parquet file
            model_name: HF model (tokenizer) name
            max_len: max token length
            mode: 'text' | 'combined_text' | 'loc_prefixed'
        """
        self.df = pd.read_parquet(path)
        self.max_len = max_len
        self.mode = mode
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        logging.info(f"Loaded tokenizer for {model_name}")
        # make sure labels exist
        if "target" not in self.df.columns:
            self.df["target"] = 0

    def __len__(self):
        return len(self.df)

    def _get_text(self, row):
        if self.mode == "text":
            return str(row["text"])
        elif self.mode == "combined_text":
            return str(row["combined_text"])
        elif self.mode == "loc_prefixed":
            prefix = str(row.get("loc_prefix", "")).strip()
            combined = str(row.get("combined_text", ""))
            if prefix:
                return f"{prefix} {combined}"
            return combined
        else:
            return str(row["combined_text"])

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = self._get_text(row)
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        loc_cat = int(row.get("loc_cat", 0)) if "loc_cat" in row else 0
        label = int(row.get("target", 0))
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "loc_cat": torch.tensor(loc_cat, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long)
        }

# small collate helper for DataLoader
def collate_fn(batch):
    import torch
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    loc_cat = torch.stack([b["loc_cat"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loc_cat": loc_cat,
        "labels": labels
    }
