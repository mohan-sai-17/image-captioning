"""
BLEU score evaluation for the trained CNN-LSTM captioning model.

Achieved result (LSTM 512, Kaggle T4 GPU, ~30 epochs):
    BLEU-1 = 0.554, BLEU-4 = 0.149 — greedy search, official Flickr8k test split.

Usage
-----
    python -m src.evaluate
    python -m src.evaluate --split test   # default
    python -m src.evaluate --split dev
"""

import os
import pickle
import argparse

import numpy as np
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.config import (
    FEATURES_PATH, TOKENIZER_PATH, MODEL_PATH, MODELS_DIR,
    TEST_FILE, DEV_FILE, MAX_CAPTION_LEN
)
from src.preprocess import (
    load_captions, clean_all_captions,
    load_image_ids, filter_captions
)


# ---------------------------------------------------------------------------
# Greedy-search caption generation
# ---------------------------------------------------------------------------

def generate_caption(model,
                     feature: np.ndarray,
                     tokenizer,
                     max_length: int) -> str:
    """
    Generate a caption for a single image feature vector using greedy search.
    """
    index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}

    caption = "startseq"
    for _ in range(max_length):
        seq = tokenizer.texts_to_sequences([caption])[0]
        seq = pad_sequences([seq], maxlen=max_length, padding="post")

        pred      = model.predict({"image_input": feature.reshape(1, -1), "seq_input": seq}, verbose=0)
        next_idx  = np.argmax(pred)
        next_word = index_to_word.get(next_idx, None)

        if next_word is None or next_word == "endseq":
            break
        caption += " " + next_word

    # Strip startseq
    return caption.replace("startseq", "").strip()


def generate_caption_beam(model,
                          feature: np.ndarray,
                          tokenizer,
                          max_length: int,
                          beam_width: int = 3) -> str:
    """
    Generate a caption using beam search — better quality than greedy.
    """
    index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}
    end_idx       = tokenizer.word_index.get("endseq", 0)
    start_seq     = tokenizer.texts_to_sequences(["startseq"])[0]

    beams     = [(0.0, start_seq)]   # (cumulative_neg_log_prob, token_list)
    completed = []

    for _ in range(max_length):
        candidates = []
        for score, seq in beams:
            if seq[-1] == end_idx:
                completed.append((score, seq))
                continue
            padded = pad_sequences([seq], maxlen=max_length, padding="post")
            pred   = model.predict(
                {"image_input": feature.reshape(1, -1), "seq_input": padded},
                verbose=0
            )[0]
            top_k = np.argsort(pred)[-beam_width:]
            for word_idx in top_k:
                new_score = score - np.log(pred[word_idx] + 1e-10)
                candidates.append((new_score, seq + [int(word_idx)]))
        if not candidates:
            break
        candidates.sort(key=lambda x: x[0])
        beams = candidates[:beam_width]

    completed.extend(beams)
    completed.sort(key=lambda x: x[0])
    best_seq = completed[0][1]
    words    = [index_to_word.get(i, "") for i in best_seq]
    return " ".join(w for w in words if w not in ("startseq", "endseq", ""))


# ---------------------------------------------------------------------------
# BLEU evaluation
# ---------------------------------------------------------------------------

def evaluate(split: str = "test", beam_width: int = 0):
    split_file = TEST_FILE if split == "test" else DEV_FILE

    # Load artifacts
    print("[evaluate] Loading features …")
    with open(FEATURES_PATH, "rb") as f:
        features = pickle.load(f)

    print("[evaluate] Loading tokenizer …")
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    meta_path = os.path.join(MODELS_DIR, "meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        max_length = meta["max_length"]
    else:
        max_length = MAX_CAPTION_LEN

    print("[evaluate] Loading model …")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load captions
    print("[evaluate] Loading captions …")
    raw   = load_captions()
    clean = clean_all_captions(raw)
    ids   = load_image_ids(split_file)
    caps  = filter_captions(clean, ids)

    actual    = []    # list of list of reference token lists
    predicted = []    # list of hypothesis token lists

    smoother = SmoothingFunction().method1

    search_mode = f"beam (width={beam_width})" if beam_width > 0 else "greedy"
    print(f"[evaluate] Generating captions for {len(caps)} images ({split} split, {search_mode}) …")
    for img_fname, ref_caps in tqdm(caps.items(), unit="img"):
        if img_fname not in features:
            continue

        feature = features[img_fname]

        # Reference captions — strip startseq/endseq, tokenise
        refs = [
            [w for w in cap.split() if w not in ("startseq", "endseq")]
            for cap in ref_caps
        ]
        actual.append(refs)

        # Generated caption
        if beam_width > 0:
            gen = generate_caption_beam(model, feature, tokenizer, max_length, beam_width)
        else:
            gen = generate_caption(model, feature, tokenizer, max_length)
        predicted.append(gen.split())

    # BLEU scores
    bleu1 = corpus_bleu(actual, predicted,
                        weights=(1.0, 0, 0, 0),
                        smoothing_function=smoother)
    bleu2 = corpus_bleu(actual, predicted,
                        weights=(0.5, 0.5, 0, 0),
                        smoothing_function=smoother)
    bleu3 = corpus_bleu(actual, predicted,
                        weights=(0.33, 0.33, 0.33, 0),
                        smoothing_function=smoother)
    bleu4 = corpus_bleu(actual, predicted,
                        weights=(0.25, 0.25, 0.25, 0.25),
                        smoothing_function=smoother)

    print(f"\n{'='*40}")
    print(f"  BLEU-1 : {bleu1:.4f}")
    print(f"  BLEU-2 : {bleu2:.4f}")
    print(f"  BLEU-3 : {bleu3:.4f}")
    print(f"  BLEU-4 : {bleu4:.4f}")
    print(f"{'='*40}\n")

    return bleu1, bleu2, bleu3, bleu4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate captioning model with BLEU scores")
    parser.add_argument("--split", choices=["test", "dev"], default="test")
    parser.add_argument("--beam", type=int, default=0,
                        help="Beam width for beam search (0 = greedy)")
    args = parser.parse_args()
    evaluate(split=args.split, beam_width=args.beam)
