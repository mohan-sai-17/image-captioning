"""
Training script for the CNN-LSTM image captioning model.

Usage
-----
    python -m src.train

Steps
-----
1. Extract / load VGG16 features
2. Load and clean captions
3. Build tokenizer from training split
4. Instantiate the CNN-LSTM model
5. Train for EPOCHS with ModelCheckpoint + EarlyStopping
6. Save training curves to outputs/plots/
"""

import os
import pickle
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for servers
import matplotlib.pyplot as plt

from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)

from src.config import (
    EPOCHS, BATCH_SIZE, MODELS_DIR, PLOTS_DIR,
    MODEL_PATH, CHECKPOINT_PATH,
    FEATURES_PATH, TOKENIZER_PATH,
    TRAIN_FILE, DEV_FILE, MAX_CAPTION_LEN
)
from src.feature_extractor import extract_features
from src.preprocess import (
    load_captions, clean_all_captions,
    load_image_ids, filter_captions,
    build_tokenizer, compute_max_length
)
from src.data_generator import CaptionDataGenerator
from src.model import build_model


def plot_history(history, save_dir: str = PLOTS_DIR):
    os.makedirs(save_dir, exist_ok=True)

    # Loss
    plt.figure(figsize=(10, 4))
    plt.plot(history.history["loss"],     label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"))
    plt.close()

    # Accuracy
    plt.figure(figsize=(10, 4))
    plt.plot(history.history["accuracy"],     label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "accuracy_curve.png"))
    plt.close()

    print(f"[train] Plots saved → {save_dir}")


def train():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Features
    # ------------------------------------------------------------------
    print("[train] Step 1: Extract / load VGG16 features")
    features = extract_features()

    # ------------------------------------------------------------------
    # 2. Captions
    # ------------------------------------------------------------------
    print("[train] Step 2: Load and clean captions")
    raw_captions     = load_captions()
    clean_captions   = clean_all_captions(raw_captions)

    train_ids        = load_image_ids(TRAIN_FILE)
    dev_ids          = load_image_ids(DEV_FILE)

    train_caps       = filter_captions(clean_captions, train_ids)
    dev_caps         = filter_captions(clean_captions, dev_ids)

    print(f"  Train images : {len(train_caps)}")
    print(f"  Dev   images : {len(dev_caps)}")

    # ------------------------------------------------------------------
    # 3. Tokenizer
    # ------------------------------------------------------------------
    print("[train] Step 3: Build / load tokenizer")
    tokenizer  = build_tokenizer(train_caps)
    vocab_size = len(tokenizer.word_index) + 1
    max_length = compute_max_length(train_caps)
    max_length = min(max_length, MAX_CAPTION_LEN)
    print(f"  Vocab size   : {vocab_size}")
    print(f"  Max length   : {max_length}")

    # ------------------------------------------------------------------
    # 4. Data generators
    # ------------------------------------------------------------------
    print("[train] Step 4: Building data generators")
    train_gen = CaptionDataGenerator(
        train_caps, features, tokenizer, vocab_size,
        max_length=max_length, batch_size=BATCH_SIZE, shuffle=True
    )
    dev_gen   = CaptionDataGenerator(
        dev_caps, features, tokenizer, vocab_size,
        max_length=max_length, batch_size=BATCH_SIZE, shuffle=False
    )

    # ------------------------------------------------------------------
    # 5. Model
    # ------------------------------------------------------------------
    print("[train] Step 5: Building CNN-LSTM model")
    model = build_model(vocab_size=vocab_size, max_length=max_length)
    model.summary()

    # ------------------------------------------------------------------
    # 6. Callbacks
    # ------------------------------------------------------------------
    callbacks = [
        ModelCheckpoint(
            filepath=CHECKPOINT_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
    ]

    # ------------------------------------------------------------------
    # 7. Train
    # ------------------------------------------------------------------
    print(f"[train] Step 6: Training for up to {EPOCHS} epochs …")
    history = model.fit(
        train_gen,
        validation_data=dev_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # ------------------------------------------------------------------
    # 8. Save final model
    # ------------------------------------------------------------------
    model.save(MODEL_PATH)
    print(f"[train] Best model saved → {MODEL_PATH}")

    plot_history(history)

    # Save vocab_size and max_length alongside model for inference
    meta = {"vocab_size": vocab_size, "max_length": max_length}
    with open(os.path.join(MODELS_DIR, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)
    print("[train] Training complete.")


if __name__ == "__main__":
    train()
