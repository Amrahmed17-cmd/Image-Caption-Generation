"""Small helpers shared by train.py / inference.py / the demo app."""
import os
import random
from dataclasses import asdict

import numpy as np
import torch

from config import Config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_checkpoint(path, model, optimizer, epoch, best_val, cfg, vocab):
    """Checkpoints are self-contained: weights + config + vocab (so inference needs only this file)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "epoch": epoch,
        "best_val": best_val,
        "cfg": asdict(cfg),
        "vocab": vocab.to_dict(),
    }, path)


def load_for_inference(path, device):
    """Returns (model in eval mode, vocab, cfg) from a checkpoint file."""
    from model import CaptionModel
    from preprocessing.vocab import Vocabulary

    ckpt = torch.load(path, map_location=device)
    cfg = Config(**ckpt["cfg"])
    cfg.pretrained = False                           # weights come from the checkpoint, no download needed
    vocab = Vocabulary.from_dict(ckpt["vocab"])
    model = CaptionModel(cfg, len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, vocab, cfg
