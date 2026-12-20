"""Training script for the Bahdanau attention model.

    python training/train_attention.py --data_dir data
    python training/train_attention.py --data_dir data --epochs 20 --batch_size 64
    python training/train_attention.py --data_dir data --resume checkpoints/attention/last.pt

Same flags as train.py (built from config.py), except --attention which is always "bahdanau".

Outputs (in checkpoints/attention/ by default):
    best.pt / last.pt   self-contained checkpoints (weights + cfg + vocab)
    history.json        [{"epoch", "train_loss", "val_loss", "lr"}, ...]
"""
import argparse
import json
import os
import sys
from dataclasses import fields

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ("", "models", "preprocessing", "datasets", "training"):
    sys.path.insert(0, os.path.join(ROOT, folder))   # the project uses flat imports (from model import ...)

import torch
import torch.nn as nn

from models.attention_decoder import AttentionCaptionModel
from config import Config
from datasets.dataset import get_loaders
from train import run_epoch, show_sample
from utils import get_device, save_checkpoint, set_seed
from preprocessing.vocab import PAD_IDX

DEFAULTS = {"checkpoint_dir": os.path.join("checkpoints", "attention")}


def parse_args():
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        if f.name == "attention":
            continue
        default = DEFAULTS.get(f.name, f.default)
        if isinstance(f.default, bool):
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=default)
        else:
            parser.add_argument(f"--{f.name}", type=type(f.default), default=default)
    parser.add_argument("--resume", default=None, help="path to a checkpoint to continue from")
    args = parser.parse_args()
    values = {f.name: getattr(args, f.name) for f in fields(Config) if f.name != "attention"}
    cfg = Config(**values, attention="bahdanau")   # saved in the checkpoint, so load_for_inference rebuilds it
    return cfg, args.resume


def main():
    cfg, resume = parse_args()
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"device={device}  attention={cfg.attention}  encoder={cfg.encoder_name}")

    loaders, vocab = get_loaders(cfg)
    print(f"vocab size={len(vocab)}  train batches={len(loaders['train'])}")

    model = AttentionCaptionModel(cfg, len(vocab)).to(device)
    groups = [{"params": model.decoder.parameters(), "lr": cfg.lr}]
    if cfg.fine_tune_encoder:
        groups.append({"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": cfg.encoder_lr})
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    start_epoch, best_val, history = 0, float("inf"), []
    history_path = os.path.join(cfg.checkpoint_dir, "history.json")
    if resume:
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if ckpt["optimizer"]:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, best_val = ckpt["epoch"] + 1, ckpt["best_val"]
        if os.path.exists(history_path):
            history = json.load(open(history_path))
        print(f"resumed from {resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, cfg.epochs):
        # run_epoch adds the alpha_c regularization because cfg.attention != "none"
        train_loss = run_epoch(model, loaders["train"], criterion, device, cfg, optimizer)
        val_loss = run_epoch(model, loaders["val"], criterion, device, cfg)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch + 1}/{cfg.epochs}  train={train_loss:.4f}  val={val_loss:.4f}  lr={lr:.2e}")
        show_sample(model, loaders["val"], vocab, device)

        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        json.dump(history, open(history_path, "w"), indent=2)

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(os.path.join(cfg.checkpoint_dir, "best.pt"), model, None, epoch, best_val, cfg, vocab)
        save_checkpoint(os.path.join(cfg.checkpoint_dir, "last.pt"), model, optimizer, epoch, best_val, cfg, vocab)

    print(f"done. best val loss = {best_val:.4f}")


if __name__ == "__main__":
    main()
