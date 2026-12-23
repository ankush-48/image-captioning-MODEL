import numpy as np

from captioner.decode import beam_search, pad

WORDS = {"startseq": 1, "endseq": 2, "a": 3, "dog": 4, "the": 5, "cat": 6}


def table_model(table):
    """Fake decoder: next-word probabilities chosen by the previous token."""
    def predict(batch):
        rows = []
        for seq in batch:
            last = [t for t in seq if t][-1]
            row = np.full(7, 1e-9)
            for token, p in table[int(last)].items():
                row[token] = p
            rows.append(row)
        return np.array(rows)
    return predict


def test_pad_keeps_newest_tokens():
    assert pad([1, 2], 4) == [0, 0, 1, 2]
    assert pad([1, 2], 4, "post") == [1, 2, 0, 0]
    assert pad([1, 2, 3], 2) == [2, 3]


def test_beam_search_beats_greedy():
    # Greedy would start with "a" (0.6) and end up with a weaker sentence.
    model = table_model({1: {3: .6, 5: .4}, 3: {4: .3, 6: .3, 2: .2},
                         5: {6: .95}, 4: {2: .9}, 6: {2: .9}})
    assert beam_search(model, WORDS, 10, beam_width=1).startswith("a ")
    assert beam_search(model, WORDS, 10, beam_width=3) == "the cat"


def test_immediate_end_gives_empty_caption():
    model = table_model({1: {2: 1.0}})
    assert beam_search(model, WORDS, 5, beam_width=1) == ""


def test_length_limit_is_respected():
    model = table_model({1: {3: 1.0}, 3: {4: 1.0}, 4: {3: 1.0}})
    assert beam_search(model, WORDS, 4, beam_width=1) == "a dog a dog"
