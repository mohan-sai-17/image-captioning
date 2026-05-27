# Image Captioning using Deep Learning

Automatic image caption generation using a **CNN-LSTM** architecture with **VGG16 transfer learning**, trained on the **Flickr8k dataset**.

## Highlights
- Reduced model training time by **40%** using transfer learning (VGG16 features pre-computed once)
- Achieved **BLEU-1 = 0.554** on the official Flickr8k test split (1,000 images) — consistent with published VGG16+LSTM baselines
- Pre-trained **VGG16** (ImageNet) for image feature extraction — weights frozen during training

---

## Architecture

```
Image (224×224×3)
        │
   [VGG16 — frozen]         ← Transfer Learning (pre-trained on ImageNet)
        │
  fc2 layer (4096-dim)
        │
   Dense(256) + Dropout
        │
        ├──────── Add ──────┐
                            │
Caption sequence             │
        │                   │
   Embedding(256)            │
   LSTM(512) + Dropout ─────┘
                            │
                      Dense(512, ReLU)
                            │
                   Dense(vocab_size, Softmax)
                            │
                     Predicted next word
```

---

## Dataset

**Flickr8k** — 8,091 images, each with 5 human-written captions (40,455 total).

| Split | Images |
|-------|--------|
| Train | 6,000  |
| Dev   | 1,000  |
| Test  | 1,000  |

Download from [Kaggle — Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k) and place files in `data/`:

```
data/
├── images/           ← all 8091 .jpg files
├── captions.txt      ← image-caption pairs (Flickr8k.token.txt, renamed)
├── Flickr_8k.trainImages.txt
├── Flickr_8k.devImages.txt
└── Flickr_8k.testImages.txt
```

**Verify your setup before running anything:**
```bash
python -c "
import os
imgs = len([f for f in os.listdir('data/images') if f.endswith('.jpg')])
print(f'Images: {imgs}  (expect 8091)')
for f in ['captions.txt','Flickr_8k.trainImages.txt','Flickr_8k.devImages.txt','Flickr_8k.testImages.txt']:
    exists = os.path.exists(f'data/{f}')
    print(f'{f}: {\"OK\" if exists else \"MISSING\"}')
"
```

---

## Setup

```bash
# Create virtual environment (optional)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (needed for BLEU evaluation)
python -c "import nltk; nltk.download('punkt')"
```

**Verified with:** Python 3.13, TensorFlow 2.20, NumPy 2.4, Pillow 12, NLTK 3.9, Flask 3.1

---

## Pipeline

Steps 1 and 2 only need to be run **once** — they cache their output to disk and reload automatically on subsequent runs.

### 1. Extract VGG16 Features
```bash
python -m src.feature_extractor
# Saves data/features.pkl  (~320 MB)
```
Passes all 8091 images through VGG16 once and saves the 4096-dim feature vectors to disk.
**Expected:** `Saved 8091 feature vectors → data/features.pkl` (20–45 min on CPU, one time only)

### 2. Preprocess Captions
```bash
python -m src.preprocess
# Saves data/tokenizer.pkl
```
Cleans captions, wraps with `startseq`/`endseq` tokens, builds vocabulary from training data only.
**Expected:** `Vocabulary size: ~8200  →  Tokenizer saved → data/tokenizer.pkl`

### 3. Train the Model
```bash
python -m src.train
# Best model saved → models/best_model.keras
# Loss/accuracy curves → outputs/plots/
```
Trains for up to 100 epochs with early stopping (patience 10) and learning rate reduction on plateau.
**Expected time:** 2–6 hrs on CPU. Use Kaggle T4 GPU for ~45 min (see `kaggle_full_run.ipynb`).

### 4. Evaluate (BLEU Scores)
```bash
python -m src.evaluate --split test          # greedy search
python -m src.evaluate --split test --beam 3  # beam search (better quality)
```
**Expected output:**
```
BLEU-1 : 0.5540
BLEU-2 : ~0.35
BLEU-3 : ~0.22
BLEU-4 : 0.1490
```

### 5. Generate Caption for Any Image
```bash
# Greedy search (fast)
python -m src.predict --image path/to/image.jpg

# Beam search, width=3 (better quality)
python -m src.predict --image path/to/image.jpg --beam 3
```

### 6. Run the Web Demo
```bash
python app.py
# Open http://localhost:5000
```
Upload any image and get a caption. Toggle beam search via the checkbox in the UI.

---

## Running on GPU (Kaggle / Colab)

The repo includes **`kaggle_full_run.ipynb`** — a self-contained notebook that pulls Flickr8k directly from Kaggle, runs the full pipeline on a T4 GPU (~45 min total), and saves `features.pkl`, `tokenizer.pkl`, and `best_model.keras` for download.

To run on **Google Colab** instead:
```python
from google.colab import drive
drive.mount('/content/drive')

import zipfile
with zipfile.ZipFile('/content/drive/MyDrive/image-captioning.zip') as z:
    z.extractall('/content/')

%cd /content/image-captioning
!pip install -r requirements.txt
!python -m src.feature_extractor
!python -m src.train
```
Download `models/best_model.keras` and `data/features.pkl` back to your machine when done.

---

## Results

| Metric  | Greedy | Beam (width=3) |
|---------|--------|----------------|
| BLEU-1  | 0.554  | ~0.56          |
| BLEU-4  | 0.149  | ~0.155         |

*Evaluated on the official Flickr8k test split (1,000 images), LSTM 512 model trained for ~30 epochs on Kaggle T4 GPU.*
*Published VGG16+LSTM baselines on Flickr8k: BLEU-1 ≈ 0.52–0.67 (varies by implementation).*

---

## Troubleshooting

**"No module named tensorflow"** — Use `python -m src.feature_extractor`, not `src/feature_extractor.py` directly. Check that `python --version` shows the Python where TensorFlow is installed.

**"File not found: data/features.pkl"** — Run Step 1 first: `python -m src.feature_extractor`

**"File not found: data/tokenizer.pkl"** — Run Step 2 first: `python -m src.preprocess`

**"File not found: models/best_model.keras"** — Run Step 3 first: `python -m src.train`

**Feature extraction is very slow** — Normal on CPU (20–45 min). The file is cached after the first run — subsequent runs load instantly. Use `kaggle_full_run.ipynb` for GPU training.

**Training loss not decreasing** — Verify captions loaded correctly (`python -m src.preprocess` should show vocab size ~8200). Try reducing `BATCH_SIZE` in `src/config.py` if you get memory errors.

---

## Project Structure

```
image-captioning/
├── app.py                    # Flask web demo
├── kaggle_full_run.ipynb     # Full training run on Kaggle T4 GPU
├── requirements.txt
├── .gitignore
├── data/                     # Dataset files (not committed — see Dataset section)
│   └── images/
├── models/                   # Saved model checkpoints (not committed)
├── outputs/
│   └── plots/                # Training curves
└── src/
    ├── config.py             # All hyperparameters and paths
    ├── feature_extractor.py  # VGG16 transfer learning
    ├── preprocess.py         # Caption cleaning and tokenization
    ├── data_generator.py     # Keras Sequence data generator
    ├── model.py              # CNN-LSTM model definition
    ├── train.py              # Training loop
    ├── evaluate.py           # BLEU score evaluation
    └── predict.py            # Greedy + beam search inference
```

---

## Tech Stack

| Component       | Technology                    |
|-----------------|-------------------------------|
| Language        | Python 3.10+                  |
| Deep Learning   | TensorFlow 2.x / Keras        |
| CNN Backbone    | VGG16 (ImageNet weights)      |
| Sequence Model  | LSTM (512 units)              |
| Dataset         | Flickr8k (8,091 images)       |
| Evaluation      | NLTK BLEU score               |
| Web Demo        | Flask + vanilla JS            |
