import argparse
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataset import get_transforms
from utils import get_device, load_for_inference


def caption_image(model, vocab, image, transform, device, max_len=None):
    if isinstance(image, str):
        image = Image.open(image)
    x = transform(image.convert("RGB")).unsqueeze(0).to(device)
    tokens, alphas = model.generate(x, max_len)
    return vocab.decode(tokens[0].tolist()), alphas[0].cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    model, vocab, cfg = load_for_inference(args.checkpoint, device)
    caption, _ = caption_image(model, vocab, args.image, get_transforms(cfg.image_size)["eval"], device)
    print(caption)
