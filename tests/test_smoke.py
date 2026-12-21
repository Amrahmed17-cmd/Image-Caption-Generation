import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config
from models.model import CaptionModel
from preprocessing.vocab import PAD_IDX, Vocabulary


def check(attention):
    cfg = Config(pretrained=False, encoder_name="resnet18", attention=attention, max_caption_len=12)
    vocab = Vocabulary.build(["a dog runs on the grass", "a man rides a horse"], min_freq=1)
    model = CaptionModel(cfg, len(vocab))

    images = torch.randn(2, 3, 224, 224)
    captions = torch.tensor([vocab.encode("a dog runs") + [PAD_IDX] * 2, vocab.encode("a man rides a horse")])
    captions = captions[:, : max(len(vocab.encode("a man rides a horse")), 1)]

    model.train()
    logits, alphas = model(images, captions)
    B, T = captions.shape
    assert logits.shape == (B, T - 1, len(vocab)), logits.shape
    assert alphas.shape == (B, T - 1, 49), alphas.shape

    loss = nn.CrossEntropyLoss(ignore_index=PAD_IDX)(logits.reshape(-1, len(vocab)), captions[:, 1:].reshape(-1))
    loss.backward()

    model.eval()
    tokens, a = model.generate(images)
    assert tokens.shape == (B, cfg.max_caption_len) and a.shape == (B, cfg.max_caption_len, 49)
    print(f"[ok] attention={attention}  loss={loss.item():.3f}  sample='{vocab.decode(tokens[0].tolist())[:40]}'")


if __name__ == "__main__":
    check("none")
    check("bahdanau")
    print("all good")
