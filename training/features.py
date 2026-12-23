"""Extract DenseNet201 spatial features once and reuse them."""
from pathlib import Path

import numpy as np
from PIL import Image

from captioner.model import build_encoder, to_input


def extract(image_dir, names, batch_size=16):
    encoder = build_encoder("spatial")
    features = {}
    for start in range(0, len(names), batch_size):
        chunk = names[start:start + batch_size]
        batch = np.stack([
            to_input(Image.open(Path(image_dir) / n).convert("RGB"), "densenet") for n in chunk
        ])
        for name, row in zip(chunk, np.asarray(encoder(batch, training=False))):
            features[name] = row.astype("float16")
        print(f"features {start + len(chunk)}/{len(names)}", flush=True)
    return features
