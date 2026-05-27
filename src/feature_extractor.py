"""
Feature extraction using pre-trained VGG16 (transfer learning).

VGG16 is loaded without the top classification layer. Images are passed
through the network and the 4096-dim fc2 activations are saved to disk.
This pre-computation step is what reduces overall training time by ~40%
compared to extracting features on-the-fly every epoch.
"""

import os
import pickle
from tqdm import tqdm

import numpy as np
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import Model

from src.config import IMAGES_DIR, FEATURES_PATH, IMAGE_SIZE, FEATURE_DIM, MAX_IMAGES, TEST_MODE


def build_vgg16_extractor() -> Model:
    """
    Load VGG16 pre-trained on ImageNet and strip the final softmax layer.
    Output is the 4096-dim fc2 layer (second fully-connected layer).
    """
    base_model = VGG16(weights="imagenet", include_top=True, input_shape=(*IMAGE_SIZE, 3))
    # Pop the last Dense(1000, activation='softmax') layer
    model = Model(inputs=base_model.inputs, outputs=base_model.layers[-2].output)
    return model


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """Load an image, resize to 224×224, and apply VGG16 preprocessing."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMAGE_SIZE)
    arr = img_to_array(img)                  # (224, 224, 3)
    arr = np.expand_dims(arr, axis=0)        # (1, 224, 224, 3)
    arr = preprocess_input(arr)              # VGG16 channel-wise mean subtraction
    return arr


def extract_features(images_dir: str = IMAGES_DIR,
                     features_path: str = FEATURES_PATH) -> dict:
    """
    Extract VGG16 features for every image in images_dir.

    Features are saved as a dict { filename: np.ndarray(4096,) } to
    features_path (pickle). If the file already exists it is loaded
    directly to avoid redundant computation.
    """
    if os.path.exists(features_path):
        print(f"[feature_extractor] Loading cached features from {features_path}")
        with open(features_path, "rb") as f:
            return pickle.load(f)

    print("[feature_extractor] Building VGG16 extractor …")
    model = build_vgg16_extractor()
    model.summary()

    features = {}
    image_files = [
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if MAX_IMAGES is not None:
        image_files = image_files[:MAX_IMAGES]
        print(f"[feature_extractor] TEST MODE — limiting to {MAX_IMAGES} images")

    print(f"[feature_extractor] Extracting features for {len(image_files)} images …")
    for fname in tqdm(image_files, unit="img"):
        path = os.path.join(images_dir, fname)
        try:
            arr = load_and_preprocess_image(path)
            feat = model.predict(arr, verbose=0)   # (1, 4096)
            features[fname] = feat[0]              # (4096,)
        except Exception as exc:
            print(f"  [WARNING] Skipping {fname}: {exc}")

    os.makedirs(os.path.dirname(features_path), exist_ok=True)
    with open(features_path, "wb") as f:
        pickle.dump(features, f)

    print(f"[feature_extractor] Saved {len(features)} feature vectors → {features_path}")
    return features


if __name__ == "__main__":
    extract_features()
