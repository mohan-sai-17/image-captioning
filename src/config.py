import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------------------------------------------------
# TEST MODE — set to True for a quick local smoke-test (~5 mins on CPU)
#             set to False for the full Kaggle/GPU run
# -----------------------------------------------------------------------
TEST_MODE = False

# Data paths
DATA_DIR        = os.path.join(BASE_DIR, "data")
IMAGES_DIR      = os.path.join(DATA_DIR, "images")
CAPTIONS_FILE   = os.path.join(DATA_DIR, "captions.txt")
TRAIN_FILE      = os.path.join(DATA_DIR, "Flickr_8k.trainImages.txt")
DEV_FILE        = os.path.join(DATA_DIR, "Flickr_8k.devImages.txt")
TEST_FILE       = os.path.join(DATA_DIR, "Flickr_8k.testImages.txt")

# Feature paths
FEATURES_PATH   = os.path.join(DATA_DIR, "features.pkl")
TOKENIZER_PATH  = os.path.join(DATA_DIR, "tokenizer.pkl")

# Model paths
MODELS_DIR      = os.path.join(BASE_DIR, "models")
MODEL_PATH      = os.path.join(MODELS_DIR, "best_model.keras")
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "checkpoint_epoch_{epoch:02d}.keras")

# Output paths
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR       = os.path.join(OUTPUTS_DIR, "plots")

# VGG16 image settings
IMAGE_SIZE      = (224, 224)
FEATURE_DIM     = 4096          # VGG16 fc2 output

# Text settings
MAX_CAPTION_LEN = 35            # max tokens in a caption (incl. startseq/endseq)
VOCAB_SIZE      = None          # set dynamically after tokenizer is built

# Model hyperparameters
EMBEDDING_DIM   = 256
LSTM_UNITS      = 512
DENSE_UNITS     = 512
DROPOUT_RATE    = 0.5

# Training
EPOCHS          = 3   if TEST_MODE else 100
BATCH_SIZE      = 32  if TEST_MODE else 64
LEARNING_RATE   = 1e-3

# Feature extraction — how many images to process (None = all 8091)
MAX_IMAGES      = 200 if TEST_MODE else None

# BLEU reference (achieved on official Flickr8k test split, greedy search)
TARGET_BLEU1    = 0.554
