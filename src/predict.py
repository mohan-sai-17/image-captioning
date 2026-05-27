"""
Inference module — generate captions for arbitrary images.

Supports two decoding strategies:
  • Greedy search  (fast, deterministic)
  • Beam search    (better quality, configurable beam width)

Usage
-----
    python -m src.predict --image path/to/image.jpg
    python -m src.predict --image path/to/image.jpg --beam 3
"""

import os
import sys
import pickle
import argparse
import heapq

import numpy as np
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.config import (
    IMAGE_SIZE, FEATURE_DIM,
    TOKENIZER_PATH, MODEL_PATH, MODELS_DIR, MAX_CAPTION_LEN
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_artifacts():
    """Load tokenizer, model, and meta once; cache on module level."""
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    model = tf.keras.models.load_model(MODEL_PATH)

    meta_path = os.path.join(MODELS_DIR, "meta.pkl")
    max_length = MAX_CAPTION_LEN
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        max_length = meta.get("max_length", MAX_CAPTION_LEN)

    index_to_word = {idx: w for w, idx in tokenizer.word_index.items()}
    return tokenizer, model, max_length, index_to_word


def _extract_feature_from_path(image_path: str) -> np.ndarray:
    """Run VGG16 on a single image file and return 4096-dim feature."""
    base = VGG16(weights="imagenet", include_top=True, input_shape=(*IMAGE_SIZE, 3))
    extractor = Model(inputs=base.inputs, outputs=base.layers[-2].output)

    img = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return extractor.predict(arr, verbose=0)[0]   # (4096,)


# ---------------------------------------------------------------------------
# Greedy search
# ---------------------------------------------------------------------------

def greedy_caption(image_path: str) -> str:
    tokenizer, model, max_length, index_to_word = _load_artifacts()
    feature = _extract_feature_from_path(image_path)

    caption = "startseq"
    for _ in range(max_length):
        seq  = tokenizer.texts_to_sequences([caption])[0]
        seq  = pad_sequences([seq], maxlen=max_length, padding="post")
        pred = model.predict([feature.reshape(1, -1), seq], verbose=0)
        idx  = int(np.argmax(pred))
        word = index_to_word.get(idx)
        if word is None or word == "endseq":
            break
        caption += " " + word

    return caption.replace("startseq", "").strip()


# ---------------------------------------------------------------------------
# Beam search
# ---------------------------------------------------------------------------

def beam_caption(image_path: str, beam_width: int = 3) -> str:
    tokenizer, model, max_length, index_to_word = _load_artifacts()
    feature = _extract_feature_from_path(image_path)
    feat    = feature.reshape(1, -1)

    # Each beam state: (negative_log_prob, token_list)
    beams = [(0.0, ["startseq"])]
    completed = []

    for _ in range(max_length):
        candidates = []
        for score, tokens in beams:
            text = " ".join(tokens)
            seq  = tokenizer.texts_to_sequences([text])[0]
            seq  = pad_sequences([seq], maxlen=max_length, padding="post")
            pred = model.predict([feat, seq], verbose=0)[0]

            # Top beam_width next words
            top_indices = np.argsort(pred)[-beam_width:]
            for idx in top_indices:
                word = index_to_word.get(idx)
                if word is None:
                    continue
                new_score  = score - np.log(pred[idx] + 1e-10)
                new_tokens = tokens + [word]
                if word == "endseq":
                    completed.append((new_score, new_tokens))
                else:
                    candidates.append((new_score, new_tokens))

        if not candidates:
            break
        # Keep best beam_width beams
        beams = heapq.nsmallest(beam_width, candidates, key=lambda x: x[0])

    # Pick best completed or best open beam
    all_results = completed if completed else beams
    best_score, best_tokens = min(all_results, key=lambda x: x[0])

    caption = " ".join(t for t in best_tokens if t not in ("startseq", "endseq"))
    return caption.strip()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a caption for an image")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--beam", type=int, default=0,
                        help="Beam width (0 = greedy, >0 = beam search)")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: file not found — {args.image}")
        sys.exit(1)

    if args.beam > 0:
        caption = beam_caption(args.image, beam_width=args.beam)
        print(f"[Beam-{args.beam}] {caption}")
    else:
        caption = greedy_caption(args.image)
        print(f"[Greedy] {caption}")
