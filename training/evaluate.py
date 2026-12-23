"""Score a model on Flickr8k's official test split (BLEU-1..4 and METEOR).

python -m training.evaluate --images data/Flicker8k_Dataset --text data/Flickr8k_text --model-dir artifacts
"""
import argparse
import json
from pathlib import Path

import nltk
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from PIL import Image

from captioner.model import Captioner
from training.data import read_captions, read_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--model-dir", default=".")
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    nltk.download("wordnet", quiet=True)
    text = Path(args.text)
    captions = read_captions(text / "Flickr8k.token.txt")
    names = read_split(text / "Flickr_8k.testImages.txt")
    model = Captioner(args.model_dir, args.beam_width)

    references, hypotheses, examples = [], [], {}
    for name in names:
        caption = model.caption(Image.open(Path(args.images) / name).convert("RGB"))
        references.append([c.split() for c in captions[name]])
        hypotheses.append(caption.split())
        examples[name] = caption

    weights = [(1, 0, 0, 0), (.5, .5, 0, 0), (1 / 3, 1 / 3, 1 / 3, 0), (.25, .25, .25, .25)]
    scores = {f"BLEU-{n}": corpus_bleu(references, hypotheses, weights=w)
              for n, w in enumerate(weights, start=1)}
    scores["METEOR"] = sum(map(meteor_score, references, hypotheses)) / len(names)
    Path(args.out).write_text(json.dumps(
        {"images": len(names), "scores": scores, "captions": examples}, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
