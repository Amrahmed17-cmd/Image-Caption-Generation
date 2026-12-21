import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config
from datasets.dataset import get_loaders


def main():
    cfg = Config(batch_size=4, num_workers=0)
    loaders, vocab = get_loaders(cfg)

    print(f"Vocabulary size: {len(vocab)}")

    for split_name, loader in loaders.items():
        images, captions, lengths = next(iter(loader))
        print(f"{split_name}: samples={len(loader.dataset)}, batches={len(loader)}")
        print(f"  images={tuple(images.shape)} dtype={images.dtype}")
        print(f"  captions={tuple(captions.shape)} dtype={captions.dtype}")
        print(f"  lengths={lengths.tolist()}")

        assert images.ndim == 4
        assert images.shape[1:] == (3, cfg.image_size, cfg.image_size)
        assert captions.ndim == 2
        assert lengths.ndim == 1
        assert captions.dtype == torch.long
        assert lengths.dtype == torch.long

    print("Real image pipeline check passed.")


if __name__ == "__main__":
    main()
