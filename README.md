Here’s a clean, professional, GitHub-ready **README.md** for your project ✅
You can copy–paste directly into your repo root.

---

# 🚨 Multilingual Disaster Tweet Classification Using XLM-RoBERTa & Metadata Fusion

A machine learning system that automatically detects whether a tweet describes a real disaster — using multilingual transformers and metadata such as **keyword** and **location**.

This project improves over text-only baselines by introducing a **fusion architecture** combining tweet text + keyword + normalized geolocation.

✅ End-to-End Pipeline
✅ Multilingual Support (100+ languages)
✅ Location-Aware Transformer Model
✅ Real-Time Web Demo (Streamlit)
✅ Reproducible, Modular, Research-Grade Codebase

---

## 📌 Motivation

During natural disasters, Twitter becomes a real-time information source — but only a small percentage of tweets are actually relevant. Manual monitoring is slow and error-prone.

This model helps:

* Crisis response organizations
* Emergency dashboards
* Government agencies
* Disaster forecasting & monitoring tools

---

## 📂 Repository Structure

```
disaster-tweet-classification/
├── data/
│   ├── raw/                # Original Kaggle CSVs
│   └── processed/          # Parquet + location encodings
├── src/
│   ├── preprocess.py       # Cleans text + extracts location
│   ├── dataset.py          # PyTorch dataset + tokenizer
│   ├── model.py            # Text-only + Fusion architectures
│   ├── train.py            # Training loop + history tracking
│   ├── evaluate.py         # Evaluation + confusion matrix
│   └── deploy_app.py       # Streamlit demo app
├── models/                 # Saved checkpoints
├── results/                # Metrics, classification reports
├── figures/                # Loss/F1 plots, confusion matrices
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

**Source:** Kaggle — *Natural Language Processing with Disaster Tweets*
[https://www.kaggle.com/competitions/nlp-getting-started](https://www.kaggle.com/competitions/nlp-getting-started)

* 7,613 labeled tweets
* Binary target:

  * `1` — Disaster
  * `0` — Not disaster
* Columns used:

  * `text`
  * `keyword`
  * `location`
  * `target`

---

## 🧠 Model Overview

Three experiment variants:

| Model                       | Description                          |
| --------------------------- | ------------------------------------ |
| DistilBERT Baseline         | Fast text-only classifier            |
| XLM-RoBERTa                 | Strong multilingual transformer      |
| **Fusion Model (proposed)** | Text + keyword + location embeddings |

Key innovations ✅

✅ Location extraction using heuristics, GeoText & spaCy
✅ Learnable location embeddings
✅ `[LOC] country text` prefixing improves context
✅ Class-weighted loss improves disaster recall
✅ Warmup LR scheduler for stable training

---

## 🚀 Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/<your-username>/disaster-tweet-classification.git
cd disaster-tweet-classification
```

### 2️⃣ Create Virtual Environment (optional but recommended)

```bash
python -m venv .venv
source .venv/bin/activate  # Mac/Linux
.venv\Scripts\activate     # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## 📥 Add Dataset

Place Kaggle files here:

```
data/raw/train.csv
data/raw/test.csv
```

---

## 🛠️ Preprocess Data

```bash
python src/preprocess.py
```

This generates:

```
data/processed/train.parquet
data/processed/test.parquet
data/processed/loc_cat_map.csv
```

---

## 🎯 Training

Default XLM-RoBERTa fusion model:

```bash
python src/train.py --exp_name exp_xlmr --fusion
```

Recommended performance-boosted training:

```bash
python src/train.py \
  --exp_name exp_fusion \
  --fusion \
  --batch_size 8 \
  --epochs 6 \
  --max_len 256
```

Outputs:

```
models/exp_fusion/best_model.pt
results/exp_fusion_train_history.json
figures/exp_fusion_train_loss.png
figures/exp_fusion_val_f1.png
```

---

## ✅ Evaluation

```bash
python src/evaluate.py \
  --model_path models/exp_fusion/best_model.pt \
  --fusion
```

Produces:

* Macro-F1, precision, recall, accuracy
* Confusion matrix heatmap
* Classification report CSV

---

## 🌍 Run Streamlit Web App

```bash
streamlit run src/deploy_app.py
```

Enter:

* Tweet text
* Optional keyword
* Optional location

Get real-time disaster classification ✅

---

## 📈 Example Results (Replace with Yours)

| Model          | Accuracy      | Precision | Recall   | F1-Macro |
| -------------- | ------------- | --------- | -------- | -------- |
| Text-Only      | 0.85          | 0.84      | 0.82     | 0.83     |
| XLM-R          | 0.87          | 0.88      | 0.86     | 0.87     |
| ✅ Fusion Model | **0.89–0.91** | **0.92**  | **0.89** | **0.90** |

---

## 🧩 Why Is This Model Better?

✅ Understands 100+ languages
✅ Leverages metadata ignored in prior research
✅ Uses learned geographical priors
✅ Reduces false negatives (missed disasters)
✅ Works on real Twitter data — not just English news text

---

## 📌 Future Improvements

* Multi-label disaster categorization
* Visual + text multimodal classification
* Live Twitter API ingestion
* Geo-spatial visualization dashboards
* Model explainability (SHAP/attention maps)

---

## 🤝 Contributing

Pull requests welcome!
For major changes, open an issue first to discuss improvements.

---

## 📜 License

MIT License — free for academic & commercial use.

---

## 🙌 Acknowledgements

* Kaggle NLP Disaster Tweets dataset
* Hugging Face Transformers
* PyTorch
* spaCy NLP tools
* GeoText & pycountry libraries

---

## ⭐ Support

If you find this useful:

✅ Star the repository ⭐
✅ Share with researchers in crisis management
✅ Fork & extend the project

---

If you want, I can also generate:

✅ Badges (Python version, Stars, License, etc.)
✅ GitHub description + repo tags
✅ A clean preview screenshot for top of README
✅ Short version for LinkedIn project post

Just tell me ✅
