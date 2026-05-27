"""
Text preprocessing for Flickr8k captions.

Pipeline:
  1. Load raw captions.txt  → dict { image_filename: [caption, …] }
  2. Clean each caption     (lowercase, strip punctuation, collapse spaces)
  3. Wrap with startseq / endseq tokens
  4. Fit a Keras Tokenizer on the training captions
  5. Persist the tokenizer to disk
"""

import os
import re
import pickle
import string
from collections import defaultdict

from tensorflow.keras.preprocessing.text import Tokenizer

from src.config import (
    CAPTIONS_FILE, TOKENIZER_PATH,
    TRAIN_FILE, MAX_CAPTION_LEN
)


# ---------------------------------------------------------------------------
# 1. Load raw captions
# ---------------------------------------------------------------------------

def load_captions(captions_file: str = CAPTIONS_FILE) -> dict:
    """
    Parse Flickr8k captions.txt into a mapping::

        { "1000268201_693b08cb0e.jpg": ["a child …", "the girl …", …], … }

    The file has one tab-separated (image#index, caption) pair per line.
    """
    captions = defaultdict(list)
    with open(captions_file, "r", encoding="utf-8") as f:
        next(f)  # skip header line if present ("image,caption")
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split(",", 1)
            if len(parts) < 2:
                continue
            image_id, caption = parts[0], parts[1]
            # image_id may look like "1000268201_693b08cb0e.jpg#0"
            image_filename = image_id.split("#")[0]
            captions[image_filename].append(caption)
    return dict(captions)


# ---------------------------------------------------------------------------
# 2. Clean captions
# ---------------------------------------------------------------------------

def clean_caption(caption: str) -> str:
    """
    Lowercase, remove punctuation, collapse digits, strip short tokens.
    """
    caption = caption.lower()
    caption = caption.translate(str.maketrans("", "", string.punctuation))
    caption = re.sub(r"\s+", " ", caption).strip()
    tokens = [tok for tok in caption.split() if len(tok) > 1 and tok.isalpha()]
    return " ".join(tokens)


def clean_all_captions(captions: dict) -> dict:
    cleaned = {}
    for img, caps in captions.items():
        cleaned[img] = [
            f"startseq {clean_caption(c)} endseq"
            for c in caps
        ]
    return cleaned


# ---------------------------------------------------------------------------
# 3. Split helpers (Flickr8k standard split files)
# ---------------------------------------------------------------------------

def load_image_ids(split_file: str) -> set:
    """Return the set of image filenames listed in a Flickr8k split file."""
    with open(split_file, "r") as f:
        return {line.strip() for line in f if line.strip()}


def filter_captions(captions: dict, image_ids: set) -> dict:
    return {img: caps for img, caps in captions.items() if img in image_ids}


# ---------------------------------------------------------------------------
# 4. Build vocabulary / tokenizer
# ---------------------------------------------------------------------------

def build_tokenizer(train_captions: dict,
                    tokenizer_path: str = TOKENIZER_PATH) -> Tokenizer:
    """
    Fit a Keras Tokenizer on training captions and save it.
    Returns the fitted tokenizer.
    """
    if os.path.exists(tokenizer_path):
        print(f"[preprocess] Loading cached tokenizer from {tokenizer_path}")
        with open(tokenizer_path, "rb") as f:
            return pickle.load(f)

    all_captions = [
        cap
        for caps in train_captions.values()
        for cap in caps
    ]

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(all_captions)

    os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)
    with open(tokenizer_path, "wb") as f:
        pickle.dump(tokenizer, f)

    vocab_size = len(tokenizer.word_index) + 1
    print(f"[preprocess] Vocabulary size: {vocab_size}")
    print(f"[preprocess] Tokenizer saved → {tokenizer_path}")
    return tokenizer


# ---------------------------------------------------------------------------
# 5. Utility: compute max caption length
# ---------------------------------------------------------------------------

def compute_max_length(captions: dict) -> int:
    lengths = [
        len(cap.split())
        for caps in captions.values()
        for cap in caps
    ]
    return max(lengths)


# ---------------------------------------------------------------------------
# Entry point (run standalone to pre-process data)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("[preprocess] Loading captions …")
    raw = load_captions()
    print(f"  Total images: {len(raw)}")

    cleaned = clean_all_captions(raw)

    train_ids = load_image_ids(TRAIN_FILE)
    train_caps = filter_captions(cleaned, train_ids)
    print(f"  Training images: {len(train_caps)}")

    max_len = compute_max_length(train_caps)
    print(f"  Max caption length (train): {max_len}")

    tokenizer = build_tokenizer(train_caps)
    print("[preprocess] Done.")
