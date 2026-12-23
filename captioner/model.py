"""TensorFlow inference. Imported lazily so the web layer can be tested without it."""
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from .decode import beam_search
from .tokens import load_word_index

# Settings of the committed model. training/train.py writes its own config.json.
LEGACY_CONFIG = {
    "model": "cnn_lstm_final.h5",
    "tokenizer": "cnn_tokenizer.pkl",
    "max_length": 34,
    "padding": "pre",
    "preprocessing": "scale",   # pixels / 255
    "features": "pooled",       # one 1920-value vector per image
}


def load_config(model_dir):
    path = Path(model_dir) / "config.json"
    if not path.exists():
        return dict(LEGACY_CONFIG)
    return {**LEGACY_CONFIG, **json.loads(path.read_text(encoding="utf-8"))}


def build_encoder(features):
    from tensorflow.keras.applications import DenseNet201
    from tensorflow.keras.layers import Reshape
    from tensorflow.keras.models import Model

    if features == "pooled":
        base = DenseNet201()
        return Model(base.input, base.layers[-2].output)
    base = DenseNet201(include_top=False, input_shape=(224, 224, 3))
    return Model(base.input, Reshape((49, 1920))(base.output))


def to_input(image, preprocessing):
    """Resize and scale an RGB image the same way training did."""
    pixels = np.asarray(image.resize((224, 224), Image.NEAREST), dtype="float32")
    if preprocessing == "densenet":
        from tensorflow.keras.applications.densenet import preprocess_input
        return preprocess_input(pixels)
    return pixels / 255.0


class Captioner:
    def __init__(self, model_dir=".", beam_width=3):
        from tensorflow.keras.models import load_model

        self.config = load_config(model_dir)
        root = Path(model_dir)
        self.word_index = load_word_index(root / self.config["tokenizer"])
        self.decoder = load_model(root / self.config["model"], compile=False)
        self.encoder = build_encoder(self.config["features"])
        self.beam_width = beam_width
        self._lock = threading.Lock()

    def caption(self, image):
        batch = to_input(image, self.config["preprocessing"])[None]
        with self._lock:
            features = np.asarray(self.encoder(batch, training=False))

            def predict(sequences):
                repeated = np.repeat(features, len(sequences), axis=0)
                return self.decoder([repeated, sequences], training=False).numpy()

            return beam_search(predict, self.word_index, self.config["max_length"],
                               self.beam_width, padding=self.config["padding"])
