import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import IMG_DIR, PROCESSED, ROOT, save
from datasets.dataset import get_transforms
from utils import get_device, load_for_inference


def attention_figure(model, vocab, cfg, device, name, index):
    transform = get_transforms(cfg.image_size)["eval"]
    img = Image.open(IMG_DIR / name).convert("RGB").resize((224, 224))

    with torch.no_grad():
        tokens, alphas = model.generate(transform(img).unsqueeze(0).to(device))
    caption = vocab.decode(tokens[0].tolist())
    alphas = alphas[0].cpu()
    words = caption.split()[:11]

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax in axes.flat:
        ax.axis("off")
    axes.flat[0].imshow(img)
    axes.flat[0].set_title("image")
    for ax, word, alpha in zip(axes.flat[1:], words, alphas):
        heat = Image.fromarray(alpha.reshape(7, 7).numpy()).resize((224, 224), Image.BICUBIC)
        heat = np.clip(np.asarray(heat), 0, None)
        ax.imshow(img)
        ax.imshow(heat / heat.max(), alpha=0.6, cmap="jet")
        ax.set_title(word)
    fig.suptitle(caption)
    save(f"attention_{index}")
    print(f"{name}: {caption}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "attention" / "best.pt"))
    parser.add_argument("--num-images", type=int, default=3)
    args = parser.parse_args()

    device = get_device()
    model, vocab, cfg = load_for_inference(args.checkpoint, device)
    test = pd.read_csv(PROCESSED / "splits" / "test.csv")

    for i, name in enumerate(test.image.drop_duplicates().iloc[:args.num_images], start=1):
        attention_figure(model, vocab, cfg, device, name, i)


if __name__ == "__main__":
    main()
