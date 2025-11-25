"""
src/model.py

Defines two model classes:

- TextOnlyModel: standard HF AutoModel + classification head (for text-only / combined_text).
- FusionModel: HF AutoModel (XLM-R or mBERT) + loc embedding fused with pooled text embedding.

Both models expose a forward(...) returning a dict with 'loss' (optional) and 'logits'.

Usage:
    model = TextOnlyModel('xlm-roberta-base', num_labels=2)
    model = FusionModel('xlm-roberta-base', loc_vocab_size=300, loc_emb_dim=32)
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

class TextOnlyModel(nn.Module):
    def __init__(self, model_name="xlm-roberta-base", num_labels=2, dropout=0.2):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
        self.bert = AutoModel.from_pretrained(model_name, config=self.config)
        hidden_size = self.bert.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels)
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        # use pooled output; if missing, use mean pooling
        pooled = outputs.pooler_output if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None else outputs.last_hidden_state.mean(dim=1)
        logits = self.classifier(pooled)
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)
        return {"loss": loss, "logits": logits, "pooled": pooled}

class FusionModel(nn.Module):
    def __init__(self, model_name="xlm-roberta-base", loc_vocab_size=300, loc_emb_dim=32, hidden_dim=256, num_labels=2, dropout=0.2):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
        self.bert = AutoModel.from_pretrained(model_name, config=self.config)
        bert_dim = self.bert.config.hidden_size
        self.loc_emb = nn.Embedding(loc_vocab_size, loc_emb_dim, padding_idx=0)
        self.fc = nn.Sequential(
            nn.Linear(bert_dim + loc_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels)
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask, loc_cat=None, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = outputs.pooler_output if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None else outputs.last_hidden_state.mean(dim=1)
        if loc_cat is None:
            loc_feat = torch.zeros(pooled.size(0), self.loc_emb.embedding_dim, device=pooled.device)
        else:
            loc_feat = self.loc_emb(loc_cat)
        fusion = torch.cat([pooled, loc_feat], dim=1)
        logits = self.fc(fusion)
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)
        return {"loss": loss, "logits": logits, "pooled": pooled, "loc_feat": loc_feat}
