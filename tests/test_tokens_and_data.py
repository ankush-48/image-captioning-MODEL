import pickle
from pathlib import Path

import pytest

from captioner.tokens import load_word_index
from training.data import build_vocabulary, clean, encode, read_captions

ROOT = Path(__file__).resolve().parents[1]


def test_committed_tokenizer_matches_model_vocabulary():
    words = load_word_index(ROOT / "cnn_tokenizer.pkl")
    assert len(words) + 1 == 8485
    assert {"startseq", "endseq"} <= words.keys()


class Evil:
    def __reduce__(self):
        return (print, ("code ran",))


def test_malicious_pickle_is_blocked(tmp_path, capsys):
    path = tmp_path / "bad.pkl"
    path.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        load_word_index(path)
    assert "code ran" not in capsys.readouterr().out


def test_clean():
    assert clean("A dog's 2 toys, running!") == "a dog toys running"


def test_vocabulary_ignores_held_out_captions(tmp_path):
    file = tmp_path / "tokens.txt"
    file.write_text("a.jpg#0\tDog runs\na.jpg#1\tDog sits\nb.jpg#0\tZebra zebra\n", encoding="utf-8")
    captions = read_captions(file)
    words = build_vocabulary(captions, ["a.jpg"])
    assert "dog" in words and "zebra" not in words
    assert encode("dog zebra", words) == [words["startseq"], words["dog"], words["<unk>"], words["endseq"]]
