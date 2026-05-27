"""
Keras data generator for CNN-LSTM image captioning.

Each training sample is a triple:
    (image_feature, partial_caption_sequence) → next_word (one-hot)

For a caption "startseq a dog runs endseq" the generator yields:

    feature, [startseq]           → a
    feature, [startseq, a]        → dog
    feature, [startseq, a, dog]   → runs
    …

Using a generator avoids loading all sequences into RAM at once.
"""

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical, Sequence

from src.config import MAX_CAPTION_LEN, BATCH_SIZE


class CaptionDataGenerator(Sequence):
    """
    Keras Sequence generator — thread-safe and automatically shuffled
    between epochs when shuffle=True.
    """

    def __init__(self,
                 captions: dict,
                 features: dict,
                 tokenizer,
                 vocab_size: int,
                 max_length: int = MAX_CAPTION_LEN,
                 batch_size: int = BATCH_SIZE,
                 shuffle: bool = True):
        super().__init__()          # required by Keras 3.x PyDataset
        self.tokenizer  = tokenizer
        self.features   = features
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.batch_size = batch_size
        self.shuffle    = shuffle

        # Flatten all (image_filename, caption) pairs
        self.pairs = [
            (img, cap)
            for img, caps in captions.items()
            for cap in caps
            if img in features          # skip images without extracted features
        ]

        self.on_epoch_end()

    def __len__(self):
        return max(1, len(self.pairs) // self.batch_size)

    def on_epoch_end(self):
        self.indices = np.arange(len(self.pairs))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_pairs   = [self.pairs[i] for i in batch_indices]
        return self._build_batch(batch_pairs)

    def _build_batch(self, pairs):
        X_img  = []   # image feature vectors
        X_seq  = []   # partial caption sequences (padded)
        y      = []   # next-word one-hot labels

        for img_fname, caption in pairs:
            seq = self.tokenizer.texts_to_sequences([caption])[0]
            for i in range(1, len(seq)):
                in_seq  = seq[:i]
                out_word = seq[i]

                in_seq_padded = pad_sequences(
                    [in_seq], maxlen=self.max_length, padding="post"
                )[0]
                out_one_hot = to_categorical(
                    [out_word], num_classes=self.vocab_size
                )[0]

                X_img.append(self.features[img_fname])
                X_seq.append(in_seq_padded)
                y.append(out_one_hot)

        # Keras 3.x requires a dict (not a list) for multi-input models
        # so it can infer the tf.TypeSpec for each input by name
        return (
            {"image_input": np.array(X_img), "seq_input": np.array(X_seq)},
            np.array(y)
        )
