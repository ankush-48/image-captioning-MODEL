"""Train an attention LSTM decoder on Flickr8k's official train/dev split.

python -m training.train --images data/Flicker8k_Dataset --text data/Flickr8k_text
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from captioner.decode import pad
from training.data import build_vocabulary, encode, read_captions, read_split
from training.features import extract


def build_decoder(vocab_size, max_length, units=256):
    image = layers.Input((49, 1920))
    words = layers.Input((max_length,), dtype="int32")
    regions = layers.Dense(units, activation="relu")(layers.Dropout(0.3)(image))
    embedded = layers.Embedding(vocab_size, units, mask_zero=True)(words)
    state = layers.LSTM(units)(embedded)
    query = layers.Reshape((1, units))(state)
    context = layers.Flatten()(layers.AdditiveAttention()([query, regions]))
    hidden = layers.Dense(units * 2, activation="relu")(layers.Concatenate()([state, context]))
    output = layers.Dense(vocab_size, activation="softmax")(layers.Dropout(0.5)(hidden))
    return tf.keras.Model([image, words], output)


class Pairs(tf.keras.utils.Sequence):
    """Every (image, caption prefix) -> next word example."""

    def __init__(self, names, captions, features, word_index, max_length, batch_size, shuffle):
        self.features, self.max_length = features, max_length
        self.batch_size, self.shuffle = batch_size, shuffle
        self.samples = []
        for name in names:
            for caption in captions[name]:
                ids = encode(caption, word_index)[:max_length + 1]
                self.samples += [(name, ids[:i], ids[i]) for i in range(1, len(ids))]
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.samples) / self.batch_size))

    def __getitem__(self, index):
        chunk = self.samples[index * self.batch_size:(index + 1) * self.batch_size]
        images = np.stack([self.features[n] for n, _, _ in chunk]).astype("float32")
        words = np.array([pad(prefix, self.max_length, "post") for _, prefix, _ in chunk])
        return (images, words), np.array([target for _, _, target in chunk])

    def on_epoch_end(self):
        if self.shuffle:
            random.shuffle(self.samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=34)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    text, out = Path(args.text), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    captions = read_captions(text / "Flickr8k.token.txt")
    train_names = read_split(text / "Flickr_8k.trainImages.txt")
    dev_names = read_split(text / "Flickr_8k.devImages.txt")
    word_index = build_vocabulary(captions, train_names)
    features = extract(args.images, train_names + dev_names)

    common = (captions, features, word_index, args.max_length, args.batch_size)
    model = build_decoder(len(word_index) + 1, args.max_length)
    model.compile(tf.keras.optimizers.Adam(4e-4), "sparse_categorical_crossentropy")
    model.fit(
        Pairs(train_names, *common, shuffle=True),
        validation_data=Pairs(dev_names, *common, shuffle=False),
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.5),
            tf.keras.callbacks.CSVLogger(str(out / "history.csv")),
        ],
    )
    model.save(out / "model.h5", include_optimizer=False)
    (out / "tokenizer.json").write_text(json.dumps(word_index), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({
        "model": "model.h5", "tokenizer": "tokenizer.json", "max_length": args.max_length,
        "padding": "post", "preprocessing": "densenet", "features": "spatial",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
