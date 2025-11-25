"""
src/preprocess.py

Purpose:
- Load raw CSVs from data/raw/
- Create columns: `combined_text`, `loc_extracted`, `loc_prefix`, `loc_cat`
- Use fast heuristics + GeoText + batched spaCy NER (nlp.pipe) for location extraction
- Save processed parquet files into data/processed/

Usage:
    python src/preprocess.py
"""

import os
import re
import argparse
from collections import Counter
import pandas as pd
import pycountry
from geotext import GeoText
import spacy
import logging
import warnings

logging.basicConfig(level=logging.INFO)
warnings.filterwarnings("ignore", message=r"\[W108\]")  # optional: hide spaCy lemmatizer warning

# Load spaCy NER (English). Keep only NER to reduce overhead.
try:
    # disable heavy components; keep tokenizer and ner
    nlp = spacy.load("en_core_web_sm", disable=["parser", "tagger", "attribute_ruler", "lemmatizer"])
except Exception as e:
    raise RuntimeError("spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm") from e


def safe_str(x):
    if pd.isna(x):
        return ""
    return str(x)


def normalize_country(name):
    """Try to map a free-text name to a standardized country name using pycountry and heuristics."""
    if not name or str(name).strip() == "":
        return None
    s = str(name).strip()
    # quick clean
    s = re.sub(r"[^A-Za-z0-9 ,._-]", " ", s).strip()
    # try pycountry lookup
    try:
        c = pycountry.countries.lookup(s)
        return c.name
    except Exception:
        pass
    # lowercase heuristics for common abbreviations
    m = {
        "us": "United States",
        "usa": "United States",
        "u.s.": "United States",
        "uk": "United Kingdom",
        "uae": "United Arab Emirates",
        "india": "India",
        "delhi": "India",
        "ca": "Canada",
        "can": "Canada",
        "aus": "Australia",
        "australia": "Australia",
    }
    key = s.lower()
    if key in m:
        return m[key]
    # try GeoText to extract country
    try:
        gt = GeoText(s)
        if gt.countries:
            return gt.countries[0]
    except Exception:
        pass
    # try NER to extract GPE/LOC and map to country
    try:
        doc = nlp(s)
        for ent in doc.ents:
            if ent.label_ in ("GPE", "LOC"):
                ent_text = ent.text.strip()
                try:
                    c = pycountry.countries.lookup(ent_text)
                    return c.name
                except Exception:
                    # try GeoText on entity
                    try:
                        gt2 = GeoText(ent_text)
                        if gt2.countries:
                            return gt2.countries[0]
                    except Exception:
                        pass
    except Exception:
        pass
    return None


def build_processed_df(df):
    df = df.copy()
    # ensure required columns exist
    for col in ["text", "keyword", "location", "target", "id"]:
        if col not in df.columns:
            df[col] = ""
    df["text"] = df["text"].astype(str)
    df["keyword"] = df["keyword"].fillna("").astype(str)
    # combined text for keyword+text experiments
    df["combined_text"] = (df["keyword"].str.strip() + " " + df["text"].astype(str)).str.strip()

    # ---------- REPLACED: batched, multi-step location extraction ----------
    # Step 1: Fast heuristics on the 'location' column (pycountry heuristics + abbreviations)
    df["loc_extracted"] = df["location"].astype(str).apply(lambda x: normalize_country(x) if str(x).strip() != "" else None)

    # Step 2: For rows where location wasn't found via heuristics, try GeoText on location (cheap)
    mask_missing = df["loc_extracted"].isna()
    if mask_missing.sum() > 0:
        try:
            def try_geotext(s):
                try:
                    gt = GeoText(s or "")
                    if gt.countries:
                        return gt.countries[0]
                except Exception:
                    return None
                return None
            df.loc[mask_missing, "loc_extracted"] = df.loc[mask_missing, "location"].astype(str).apply(lambda x: try_geotext(x))
        except Exception:
            # ignore and move on
            pass

    # Step 3: Still missing? use spaCy NER on the tweet text (in batches). This uses nlp.pipe for speed.
    mask_still_missing = df["loc_extracted"].isna()
    if mask_still_missing.sum() > 0:
        texts_to_check = df.loc[mask_still_missing, "text"].astype(str).tolist()
        if len(texts_to_check) > 0:
            try:
                ents_found = []
                # Use nlp.pipe (batched) - adjust batch_size if needed
                for doc in nlp.pipe(texts_to_check, batch_size=64, disable=[]):
                    found = None
                    for ent in doc.ents:
                        if ent.label_ in ("GPE", "LOC"):
                            normalized = normalize_country(ent.text)
                            if normalized:
                                found = normalized
                                break
                    ents_found.append(found)
                # Map results back into the DataFrame rows where loc_extracted is NaN
                df.loc[mask_still_missing, "loc_extracted"] = ents_found
            except Exception:
                df.loc[mask_still_missing, "loc_extracted"] = None
    # ---------- END batched location extraction ----------

    # prefix token for location
    df["loc_prefix"] = df["loc_extracted"].fillna("").apply(lambda x: f"[LOC] {x}" if x != "" else "")

    # calculate categorical mapping for top countries; others -> 0 (unknown)
    top_countries = list(df["loc_extracted"].value_counts().index[:200])
    cat_map = {c: i + 1 for i, c in enumerate(top_countries)}  # reserve 0 for unknown
    df["loc_cat"] = df["loc_extracted"].map(lambda x: cat_map.get(x, 0))

    # keep columns that we need later
    keep_cols = [
        "id",
        "text",
        "keyword",
        "combined_text",
        "location",
        "loc_extracted",
        "loc_prefix",
        "loc_cat",
        "target",
    ]
    for c in keep_cols:
        if c not in df.columns:
            df[c] = ""
    return df[keep_cols], cat_map


def process_and_save(in_path, out_path):
    logging.info(f"Reading {in_path}")
    df = pd.read_csv(in_path)
    proc_df, cat_map = build_processed_df(df)
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    logging.info(f"Saving processed data to {out_path}")
    proc_df.to_parquet(out_path, index=False)
    # Save category map for reproducibility
    map_path = os.path.join(out_dir, "loc_cat_map.csv")
    # Save cat_map as two-column CSV: country, id
    if cat_map:
        cat_series = pd.Series(cat_map)
        cat_series.to_csv(map_path, header=["loc_cat_id"])
        logging.info(f"Saved loc cat map to {map_path}")
    else:
        # ensure an empty file exists
        pd.Series({}).to_csv(map_path)
        logging.info(f"No loc categories found; saved empty map to {map_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_in", default="data/raw/train.csv")
    parser.add_argument("--test_in", default="data/raw/test.csv")
    parser.add_argument("--train_out", default="data/processed/train.parquet")
    parser.add_argument("--test_out", default="data/processed/test.parquet")
    args = parser.parse_args()

    if not os.path.exists(os.path.dirname(args.train_out)):
        os.makedirs(os.path.dirname(args.train_out), exist_ok=True)

    if os.path.exists(args.train_in):
        process_and_save(args.train_in, args.train_out)
    else:
        logging.warning(f"Train file not found at {args.train_in}. Please place your train CSV there.")
    if os.path.exists(args.test_in):
        process_and_save(args.test_in, args.test_out)
    else:
        logging.warning(f"Test file not found at {args.test_in}. Please place your test CSV there.")


if __name__ == "__main__":
    main()
