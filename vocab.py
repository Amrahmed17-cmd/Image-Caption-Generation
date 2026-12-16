import re
import random
from collections import Counter

PAD = "<pad>"
START = "<start>"
END = "<end>"
UNK = "<unk>"

PAD_IDX = 0
START_IDX = 1
END_IDX = 2
UNK_IDX = 3

SPECIAL_TOKENS = [PAD, START, END, UNK]


def clean_caption(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    return re.findall(r"[a-z0-9']+", clean_caption(text))


def split_images(names, seed=42, ratios=(0.8, 0.1, 0.1)):
    if len(ratios) != 3:
        raise ValueError("ratios must contain train, validation, and test values")
    if any(ratio < 0 for ratio in ratios):
        raise ValueError("ratios must be non-negative")
    if abs(sum(ratios) - 1.0) > 1e-8:
        raise ValueError("ratios must sum to 1")

    names = sorted(set(names))
    random.Random(seed).shuffle(names)

    train_end = int(len(names) * ratios[0])
    val_end = train_end + int(len(names) * ratios[1])

    return {
        "train": names[:train_end],
        "val": names[train_end:val_end],
        "test": names[val_end:],
    }


class Vocabulary:
    def __init__(self, itos=None):
        self.itos = list(itos) if itos is not None else SPECIAL_TOKENS.copy()
        if self.itos[:4] != SPECIAL_TOKENS:
            raise ValueError("Special tokens must be the first four vocabulary entries")
        if len(self.itos) != len(set(self.itos)):
            raise ValueError("Vocabulary tokens must be unique")
        self.stoi = {word: index for index, word in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, captions, min_freq=5):
        if min_freq < 1:
            raise ValueError("min_freq must be at least 1")

        counter = Counter()
        for caption in captions:
            counter.update(tokenize(caption))

        vocab = cls()
        for word, frequency in counter.most_common():
            if frequency >= min_freq and word not in vocab.stoi:
                vocab.stoi[word] = len(vocab.itos)
                vocab.itos.append(word)

        return vocab

    def encode(self, text):
        token_ids = [self.stoi.get(token, UNK_IDX) for token in tokenize(text)]
        return [START_IDX] + token_ids + [END_IDX]

    def decode(self, ids, skip_special=True):
        words = []
        special_ids = {PAD_IDX, START_IDX, END_IDX, UNK_IDX}

        for token_id in ids:
            token_id = int(token_id)
            if token_id == END_IDX:
                break
            if token_id < 0 or token_id >= len(self.itos):
                continue
            if skip_special and token_id in special_ids:
                continue
            words.append(self.itos[token_id])

        return " ".join(words)

    def to_dict(self):
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data):
        return cls(data["itos"])
