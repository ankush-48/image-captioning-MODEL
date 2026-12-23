"""Beam-search decoding, independent of TensorFlow so it can be unit tested."""
import numpy as np

START, END = "startseq", "endseq"


def pad(ids, length, side="pre"):
    """Pad or truncate (keeping the newest tokens) to a fixed length."""
    ids = list(ids)[-length:]
    zeros = [0] * (length - len(ids))
    return zeros + ids if side == "pre" else ids + zeros


def beam_search(predict, word_index, max_length, beam_width=3, alpha=0.7,
                padding="pre"):
    """Return the best caption, or "" if the model produces no words.

    predict: maps an int array (batch, max_length) to probabilities (batch, vocab).
    alpha: length normalisation; 0 favours short captions, 1 averages per word.
    """
    index_word = {i: w for w, i in word_index.items()}
    start, end = word_index[START], word_index[END]
    beams = [([start], 0.0)]
    finished = []

    def score(beam):
        ids, logp = beam
        return logp / max(len(ids) - 1, 1) ** alpha

    for _ in range(max_length):
        batch = np.array([pad(ids, max_length, padding) for ids, _ in beams])
        probs = np.asarray(predict(batch))
        candidates = []
        for (ids, logp), row in zip(beams, probs):
            top = np.argsort(row)[::-1][:beam_width + 2]
            for token in map(int, top):
                # Skip padding, unknown words, a repeated start token and immediate repeats.
                if index_word.get(token) in (None, "<unk>", START) or token == ids[-1]:
                    continue
                candidates.append((ids + [token], logp + float(np.log(row[token] + 1e-12))))
        candidates.sort(key=lambda c: c[1], reverse=True)
        beams = []
        for ids, logp in candidates[:beam_width]:
            (finished if ids[-1] == end else beams).append((ids, logp))
        if not beams or len(finished) >= beam_width:
            break

    pool = finished or beams
    if not pool:
        return ""
    best = max(pool, key=score)[0]
    return " ".join(index_word[i] for i in best if i not in (start, end))
