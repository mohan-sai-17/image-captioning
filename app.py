"""
Flask web demo for the Image Captioning system.

Endpoints
---------
GET  /              → simple HTML upload form
POST /caption       → upload an image, returns JSON caption
POST /caption/beam  → same but uses beam search (query param: beam=3)

Run
---
    python app.py
    # Open http://localhost:5000 in a browser
"""

import os
import io
import pickle
import base64

import numpy as np
from PIL import Image

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.config import IMAGE_SIZE, TOKENIZER_PATH, MODEL_PATH, MODELS_DIR, MAX_CAPTION_LEN

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Load model artifacts once at startup
# ---------------------------------------------------------------------------

print("[app] Loading model artifacts …")
with open(TOKENIZER_PATH, "rb") as f:
    TOKENIZER = pickle.load(f)

CAPTION_MODEL = tf.keras.models.load_model(MODEL_PATH)

meta_path = os.path.join(MODELS_DIR, "meta.pkl")
MAX_LEN   = MAX_CAPTION_LEN
if os.path.exists(meta_path):
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    MAX_LEN = meta.get("max_length", MAX_CAPTION_LEN)

INDEX_TO_WORD = {idx: w for w, idx in TOKENIZER.word_index.items()}

# VGG16 feature extractor
_base = VGG16(weights="imagenet", include_top=True, input_shape=(*IMAGE_SIZE, 3))
VGG16_MODEL = Model(inputs=_base.inputs, outputs=_base.layers[-2].output)
print("[app] Ready.")

# ---------------------------------------------------------------------------
# Feature extraction helper
# ---------------------------------------------------------------------------

def extract_feature(pil_image: Image.Image) -> np.ndarray:
    img = pil_image.convert("RGB").resize(IMAGE_SIZE)
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return VGG16_MODEL.predict(arr, verbose=0)[0]   # (4096,)


# ---------------------------------------------------------------------------
# Caption generation
# ---------------------------------------------------------------------------

def _greedy(feature: np.ndarray) -> str:
    caption = "startseq"
    for _ in range(MAX_LEN):
        seq  = TOKENIZER.texts_to_sequences([caption])[0]
        seq  = pad_sequences([seq], maxlen=MAX_LEN, padding="post")
        pred = CAPTION_MODEL.predict([feature.reshape(1, -1), seq], verbose=0)
        idx  = int(np.argmax(pred))
        word = INDEX_TO_WORD.get(idx)
        if word is None or word == "endseq":
            break
        caption += " " + word
    return caption.replace("startseq", "").strip()


# ---------------------------------------------------------------------------
# HTML UI (single-file template for simplicity)
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>Image Captioning — CNN-LSTM + VGG16</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 700px; margin: 60px auto; padding: 0 20px; background: #f5f5f5; }
    h1   { color: #333; }
    form { background: #fff; padding: 24px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,.1); }
    input[type=file] { display: block; margin: 12px 0; }
    button { background: #4a90d9; color: #fff; border: none; padding: 10px 24px; border-radius: 4px; cursor: pointer; font-size: 15px; }
    button:hover { background: #357abd; }
    #preview { max-width: 100%; margin-top: 16px; border-radius: 6px; display: none; }
    #result  { margin-top: 20px; padding: 16px; background: #e8f4fd; border-radius: 6px; display: none; }
    #caption { font-size: 18px; font-weight: bold; color: #2c3e50; }
    .meta    { font-size: 12px; color: #888; margin-top: 6px; }
  </style>
</head>
<body>
  <h1>🖼 Image Captioning</h1>
  <p>CNN-LSTM architecture · VGG16 transfer learning · Flickr8k · BLEU-1 = 0.554</p>
  <form id="uploadForm">
    <label><strong>Upload an image:</strong></label>
    <input type="file" id="imageInput" accept="image/*" required/>
    <img id="preview" alt="preview"/>
    <br/>
    <label>
      <input type="checkbox" id="useBeam"/> Use Beam Search
      &nbsp;Beam width: <input type="number" id="beamWidth" value="3" min="1" max="10" style="width:50px"/>
    </label>
    <br/><br/>
    <button type="submit">Generate Caption</button>
  </form>
  <div id="result">
    <div id="caption"></div>
    <div class="meta" id="timeTaken"></div>
  </div>

  <script>
    const input   = document.getElementById("imageInput");
    const preview = document.getElementById("preview");

    input.addEventListener("change", () => {
      const file = input.files[0];
      if (file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
      }
    });

    document.getElementById("uploadForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const file     = input.files[0];
      if (!file) return;

      const useBeam  = document.getElementById("useBeam").checked;
      const beamW    = document.getElementById("beamWidth").value;
      const endpoint = useBeam ? `/caption/beam?beam=${beamW}` : "/caption";

      const formData = new FormData();
      formData.append("image", file);

      const t0  = performance.now();
      const res = await fetch(endpoint, { method: "POST", body: formData });
      const data = await res.json();
      const ms  = (performance.now() - t0).toFixed(0);

      document.getElementById("caption").textContent   = data.caption || data.error;
      document.getElementById("timeTaken").textContent = `Generated in ${ms} ms · model: CNN-LSTM + VGG16`;
      document.getElementById("result").style.display  = "block";
    });
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/caption", methods=["POST"])
def caption():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    try:
        img     = Image.open(request.files["image"].stream)
        feature = extract_feature(img)
        text    = _greedy(feature)
        return jsonify({"caption": text, "method": "greedy"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/caption/beam", methods=["POST"])
def caption_beam():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    beam_width = int(request.args.get("beam", 3))
    try:
        import heapq
        img     = Image.open(request.files["image"].stream)
        feature = extract_feature(img)
        feat    = feature.reshape(1, -1)

        beams     = [(0.0, ["startseq"])]
        completed = []

        for _ in range(MAX_LEN):
            candidates = []
            for score, tokens in beams:
                seq  = TOKENIZER.texts_to_sequences([" ".join(tokens)])[0]
                seq  = pad_sequences([seq], maxlen=MAX_LEN, padding="post")
                pred = CAPTION_MODEL.predict([feat, seq], verbose=0)[0]
                for idx in np.argsort(pred)[-beam_width:]:
                    word = INDEX_TO_WORD.get(int(idx))
                    if word is None:
                        continue
                    ns = score - np.log(pred[idx] + 1e-10)
                    nt = tokens + [word]
                    (completed if word == "endseq" else candidates).append((ns, nt))
            if not candidates:
                break
            beams = heapq.nsmallest(beam_width, candidates, key=lambda x: x[0])

        all_res = completed if completed else beams
        _, best = min(all_res, key=lambda x: x[0])
        text = " ".join(t for t in best if t not in ("startseq", "endseq")).strip()
        return jsonify({"caption": text, "method": f"beam-{beam_width}"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
