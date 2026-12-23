"""Flickr8k text handling. Pure Python so it can be tested without TensorFlow."""
import re
from collections import Counter

from captioner.decode import END, START


def clean(text):
    words = re.sub(r"[^a-z ]", " ", text.lower()).split()
    return " ".join(w for w in words if len(w) > 1 or w == "a")


def read_captions(path):
    """Parse Flickr8k.token.txt lines: <image>.jpg#<n><TAB><caption>."""
    captions = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if "\t" not in line:
                continue
            key, text = line.rstrip("\n").split("\t", 1)
            captions.setdefault(key.split("#")[0], []).append(clean(text))
    return captions


def read_split(path):
    with open(path, encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def build_vocabulary(captions, images, min_count=2):
    """Build word ids from the given (training) images only, to avoid leakage.

    Id 0 is padding and id 1 is the unknown word.
    """
    counts = Counter(w for name in images for c in captions[name] for w in c.split())
    words = sorted((w for w, n in counts.items() if n >= min_count),
                   key=lambda w: (-counts[w], w))
    return {w: i for i, w in enumerate(["<unk>", START, END] + words, start=1)}


def encode(caption, word_index):
    unknown = word_index["<unk>"]
    return [word_index.get(w, unknown) for w in [START, *caption.split(), END]]
