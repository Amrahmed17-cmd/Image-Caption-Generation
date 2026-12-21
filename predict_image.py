"""
Predict a caption for one image using the trained Bahdanau Attention checkpoint.

Run from the project root:
    python predict_image.py

Optional:
    python predict_image.py "C:\\path\\to\\image.jpg"
"""

import sys
from pathlib import Path

import torch
from PIL import Image
import matplotlib.pyplot as plt


# Make project-root imports work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"

# Some project files use flat imports such as:
#     from attention import BahdanauAttention      (models/)
#     from vocab import END_IDX                    (preprocessing/, used by inference/beam_search.py)
# Add those folders so the imports resolve without editing old files.
for folder in (PROJECT_ROOT, MODELS_DIR, PROJECT_ROOT / "preprocessing", PROJECT_ROOT / "inference"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from config import Config
from datasets.dataset import get_transforms
from beam_search import beam_search          # inference/beam_search.py (flat import, like the rest of the project)
from models.attention_decoder import AttentionCaptionModel
from preprocessing.vocab import Vocabulary


CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "attention" / "best.pt"

BEAM_SIZE = 3          # 1 = greedy
NO_REPEAT_NGRAM = 3    # no 3-word phrase may appear twice ("a cat ... with a cat")


def choose_image():
    """Open a file picker if the image path was not supplied in the command."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        image_path = filedialog.askopenfilename(
            title="Choose an image for caption generation",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return Path(image_path) if image_path else None
    except Exception as error:
        print(f"Could not open the image picker: {error}")
        print('Run again with an image path: python predict_image.py "C:\\path\\image.jpg"')
        return None


def load_attention_model(checkpoint_path, device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}\n"
            "Make sure checkpoints/attention/best.pt exists."
        )

    # The checkpoint contains the model weights, training config, and vocabulary.
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not all(key in checkpoint for key in ("model", "cfg", "vocab")):
        raise ValueError("Checkpoint must contain 'model', 'cfg', and 'vocab'.")

    cfg = Config(**checkpoint["cfg"])
    cfg.pretrained = False  # Load the trained encoder weights from the checkpoint.
    vocab = Vocabulary.from_dict(checkpoint["vocab"])

    if cfg.attention != "bahdanau":
        raise ValueError(
            f"This script expects a Bahdanau checkpoint, but cfg.attention={cfg.attention!r}."
        )

    model = AttentionCaptionModel(cfg, len(vocab)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, vocab, cfg


def predict(image_path):
    image_path = Path(image_path).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    model, vocab, cfg = load_attention_model(CHECKPOINT_PATH, device)

    # Use the exact evaluation preprocessing from datasets/dataset.py:
    # Resize -> ToTensor -> ImageNet Normalize.
    transform = get_transforms(cfg.image_size)["eval"]

    with Image.open(image_path) as source:
        display_image = source.convert("RGB")

    image_tensor = transform(display_image).unsqueeze(0).to(device)

    with torch.inference_mode():
        token_ids, _alphas = model.generate(image_tensor, max_len=cfg.max_caption_len)
        beams = beam_search(model, image_tensor, beam_size=BEAM_SIZE, max_len=cfg.max_caption_len,
                            no_repeat_ngram=NO_REPEAT_NGRAM)

    greedy_caption = vocab.decode(token_ids[0].detach().cpu().tolist(), skip_special=True)
    caption = vocab.decode(beams[0]["tokens"], skip_special=True)
    if not caption.strip():
        caption = "(No caption was generated.)"

    print(f"\nGenerated Caption (beam search, k={BEAM_SIZE}):")
    print(caption)
    print(f"Greedy caption (for comparison): {greedy_caption}")

    plt.figure(figsize=(10, 7))
    plt.imshow(display_image)
    plt.axis("off")
    plt.title(caption, fontsize=13, wrap=True)
    plt.tight_layout()
    plt.show()


def main():
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        image_path = choose_image()

    if image_path is None:
        print("No image selected. Exiting.")
        return

    predict(image_path)


if __name__ == "__main__":
    main()