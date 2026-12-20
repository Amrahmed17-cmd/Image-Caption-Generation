"""Training script.

    python train.py                                  # defaults from config.py
    python train.py --epochs 20 --attention bahdanau
    python train.py --resume checkpoints/last.pt

Outputs (in cfg.checkpoint_dir):
    best.pt / last.pt   self-contained checkpoints (weights + cfg + vocab)
    history.json        [{"epoch", "train_loss", "val_loss", "lr"}, ...]  -> used by the visualization teammate
"""
import argparse
import json
import os
from dataclasses import fields

import torch
import torch.nn as nn
from tqdm import tqdm

from config import Config
from dataset import get_loaders
from model import CaptionModel
from utils import get_device, save_checkpoint, set_seed
from vocab import PAD_IDX


def parse_args():
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        if isinstance(f.default, bool):
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    parser.add_argument("--resume", default=None, help="path to a checkpoint to continue from")
    args = parser.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    return cfg, args.resume


def run_epoch(model, loader, criterion, device, cfg, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for images, captions, _ in tqdm(loader, desc="train" if training else "val", leave=False):
            images, captions = images.to(device), captions.to(device)
            logits, alphas = model(images, captions)
            targets = captions[:, 1:]
            ce = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss = ce
            if cfg.attention != "none" and cfg.alpha_c > 0:        # encourage looking at every region
                loss = loss + cfg.alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
            n = (targets != PAD_IDX).sum().item()
            total_loss += ce.item() * n
            total_tokens += n
    return total_loss / max(total_tokens, 1)


def show_sample(model, loader, vocab, device):
    """Print one generated caption next to its reference (quick sanity check each epoch)."""
    model.eval()
    images, captions, _ = next(iter(loader))
    tokens, _ = model.generate(images[:1].to(device))
    print("  ref :", vocab.decode(captions[0].tolist()))
    print("  pred:", vocab.decode(tokens[0].tolist()))


def main():
    cfg, resume = parse_args()
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"device={device}  attention={cfg.attention}  encoder={cfg.encoder_name}")

    loaders, vocab = get_loaders(cfg)
    print(f"vocab size={len(vocab)}  train batches={len(loaders['train'])}")

    model = CaptionModel(cfg, len(vocab)).to(device)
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
