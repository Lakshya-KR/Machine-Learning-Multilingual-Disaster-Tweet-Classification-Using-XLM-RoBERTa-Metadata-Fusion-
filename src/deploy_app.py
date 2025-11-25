"""
src/deploy_app.py

A simple Streamlit demo for the trained model.

Run:
    streamlit run src/deploy_app.py

Notes:
- Edit MODEL_PATH to point to your best model artifact saved by training.
- This demo expects the same preprocessing conventions created by preprocess.py
  (i.e., loc_prefix and loc_cat mapping). For simplicity, we perform a lightweight
  normalization of user-provided location using pycountry/heuristics.
"""

import streamlit as st
import torch
from transformers import AutoTokenizer
import pandas as pd
import argparse
import os
from model import FusionModel, TextOnlyModel
from preprocess import normalize_country  # reuse normalization helper
import logging
logging.basicConfig(level=logging.INFO)

# Config: adjust these paths after training
MODEL_PATH = st.secrets.get("MODEL_PATH", "models/exp_xlmr/best_model.pt") if "secrets" in dir(st) else "models/exp_xlmr/best_model.pt"
MODEL_NAME = "xlm-roberta-base"
USE_FUSION = True  # set to True if model expects loc_cat embedding

@st.cache_resource
def load_artifacts(model_path=MODEL_PATH, model_name=MODEL_NAME, fusion=USE_FUSION):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if fusion:
        # set a reasonable loc vocab size (must match training)
        model = FusionModel(model_name=model_name, loc_vocab_size=300)
    else:
        model = TextOnlyModel(model_name=model_name)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return tokenizer, model, device

tokenizer, model, device = load_artifacts()

st.title("Disaster Tweet Classifier — Demo")
st.markdown("Enter a tweet (and optional keyword/location). Model: **XLM-RoBERTa fusion**")

with st.form("classify_form"):
    text = st.text_area("Tweet text", value="")
    keyword = st.text_input("Keyword (optional)", value="")
    location = st.text_input("Location (optional)", value="")
    submitted = st.form_submit_button("Classify")

if submitted:
    # build combined text and location prefix
    combined_text = (keyword.strip() + " " + text.strip()).strip()
    loc_norm = normalize_country(location.strip()) if location.strip() else None
    if loc_norm:
        full_text = f"[LOC] {loc_norm} {combined_text}"
        # Attempt to create a loc_cat simple mapping (local heuristic)
        # This mapping must match the training mapping to be accurate.
        # Here we use a simple hash-based fallback for demo.
        loc_cat = abs(hash(loc_norm)) % 299 + 1
    else:
        full_text = combined_text
        loc_cat = 0

    # tokenize
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    loc_cat_tensor = torch.tensor([loc_cat], dtype=torch.long).to(device)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, loc_cat=loc_cat_tensor) if USE_FUSION else model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out["logits"]
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    st.write("Prediction probabilities:")
    st.write(pd.DataFrame({"label": ["not_disaster", "disaster"], "prob": probs}))
    st.write("Predicted label:", "disaster" if probs[1] > probs[0] else "not_disaster")
    st.markdown("---")
    st.write("**Notes:** This demo uses simple runtime normalization for location; for production you should use the exact `loc_cat` mapping created during preprocessing/training.")
