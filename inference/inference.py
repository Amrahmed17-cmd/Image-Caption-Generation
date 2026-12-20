"""Generate a caption for one image (greedy search).

    python inference.py --checkpoint checkpoints/best.pt --image my_photo.jpg

Importable from the demo app / evaluation scripts:
    model, vocab, cfg = load_for_inference(path, device)
    caption, alphas = caption_image(model, vocab, "img.jpg", get_transforms(cfg.image_size)["eval"], device)
"""
import argparse

from PIL import Image

from dataset import get_transforms
from utils import get_device, load_for_inference


def caption_image(model, vocab, image, transform, device, max_len=None):
    """image: file path or PIL.Image. Returns (caption string, attention weights [L,N])."""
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
