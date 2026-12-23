"""Load the vocabulary without letting a pickle file run arbitrary code."""
import collections
import json
import pickle
from pathlib import Path


class _LegacyTokenizer:
    """Stand-in for the Keras Tokenizer; only its attributes are needed."""


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Tokenizer" and module.startswith("keras"):
            return _LegacyTokenizer
        if module == "collections" and name in ("OrderedDict", "defaultdict"):
            return getattr(collections, name)
        if module == "builtins" and name == "int":
            return int
        raise pickle.UnpicklingError(f"Blocked global in tokenizer file: {module}.{name}")


def load_word_index(path):
    """Read a word -> id mapping from a .json file or a legacy .pkl tokenizer."""
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open("rb") as handle:
        return dict(_RestrictedUnpickler(handle).load().word_index)
