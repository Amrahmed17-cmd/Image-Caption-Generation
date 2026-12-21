import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config
from datasets.dataset import CaptionDataset, get_loaders, get_transforms, make_collate_fn
from preprocessing.vocab import Vocabulary


class TestImagePipeline(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.image_dir = self.root / "img"
        self.processed_dir = self.root / "processed_text"
        self.image_dir.mkdir()
        (self.processed_dir / "encoded").mkdir(parents=True)

        self.vocab = Vocabulary.build(
            ["a dog runs", "a small cat sleeps", "a person walks"],
            min_freq=1,
        )
        (self.processed_dir / "vocab.json").write_text(
            json.dumps(self.vocab.to_dict()),
            encoding="utf-8",
        )

        self.records = {
            "train": [
                {"image": "one.jpg", "caption": "a dog runs", "token_ids": self.vocab.encode("a dog runs")},
                {"image": "two.jpg", "caption": "a small cat sleeps", "token_ids": self.vocab.encode("a small cat sleeps")},
            ],
            "val": [
                {"image": "three.jpg", "caption": "a person walks", "token_ids": self.vocab.encode("a person walks")},
            ],
            "test": [
                {"image": "four.jpg", "caption": "a dog runs", "token_ids": self.vocab.encode("a dog runs")},
            ],
        }

        for image_name in ("one.jpg", "two.jpg", "three.jpg", "four.jpg"):
            Image.new("RGB", (80, 60), (120, 140, 160)).save(self.image_dir / image_name)

        for split_name, records in self.records.items():
            path = self.processed_dir / "encoded" / f"{split_name}.jsonl"
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_transforms_return_normalized_image_tensor(self):
        transforms = get_transforms(224)
        image = Image.new("RGB", (80, 60), (120, 140, 160))
        result = transforms["eval"](image)

        self.assertEqual(tuple(result.shape), (3, 224, 224))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())

    def test_dataset_returns_image_and_token_ids(self):
        records = [("one.jpg", self.vocab.encode("a dog runs"))]
        dataset = CaptionDataset(
            self.image_dir,
            records,
            get_transforms(224)["eval"],
            max_len=40,
        )
        image, caption = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 224, 224))
        self.assertEqual(caption.dtype, torch.long)
        self.assertEqual(caption.tolist(), self.vocab.encode("a dog runs"))

    def test_caption_truncation_keeps_end_token(self):
        long_ids = self.vocab.encode("a small cat sleeps")
        dataset = CaptionDataset(
            self.image_dir,
            [("two.jpg", long_ids)],
            get_transforms(224)["eval"],
            max_len=4,
        )
        _, caption = dataset[0]

        self.assertEqual(len(caption), 4)
        self.assertEqual(caption[0].item(), 1)
        self.assertEqual(caption[-1].item(), 2)

    def test_collate_pads_captions_and_keeps_lengths(self):
        transform = get_transforms(224)["eval"]
        dataset = CaptionDataset(
            self.image_dir,
            [
                ("one.jpg", self.vocab.encode("a dog runs")),
                ("three.jpg", self.vocab.encode("a dog")),
            ],
            transform,
        )
        batch = make_collate_fn()([dataset[0], dataset[1]])
        images, captions, lengths = batch

        self.assertEqual(tuple(images.shape), (2, 3, 224, 224))
        self.assertEqual(captions.shape[0], 2)
        self.assertEqual(lengths.tolist(), [5, 4])
        self.assertEqual(captions[1, -1].item(), 0)
        self.assertEqual(captions.dtype, torch.long)

    def test_get_loaders_uses_prepared_files_and_saved_vocab(self):
        cfg = Config(
            data_dir=str(self.root),
            images_subdir="img",
            processed_dir="processed_text",
            image_size=224,
            batch_size=2,
            num_workers=0,
            max_caption_len=40,
        )
        loaders, vocab = get_loaders(cfg)

        self.assertEqual(len(vocab), len(self.vocab))
        self.assertEqual(len(loaders["train"].dataset), 2)
        self.assertEqual(len(loaders["val"].dataset), 1)
        self.assertEqual(len(loaders["test"].dataset), 1)

        images, captions, lengths = next(iter(loaders["train"]))
        self.assertEqual(tuple(images.shape), (2, 3, 224, 224))
        self.assertEqual(captions.shape[0], 2)
        self.assertEqual(lengths.shape[0], 2)

    def test_missing_image_raises_clear_error(self):
        dataset = CaptionDataset(
            self.image_dir,
            [("missing.jpg", self.vocab.encode("a dog runs"))],
            get_transforms(224)["eval"],
        )
        with self.assertRaisesRegex(FileNotFoundError, "missing.jpg"):
            dataset[0]

    def test_corrupt_image_raises_clear_error(self):
        corrupt_path = self.image_dir / "corrupt.jpg"
        corrupt_path.write_text("not an image", encoding="utf-8")
        dataset = CaptionDataset(
            self.image_dir,
            [("corrupt.jpg", self.vocab.encode("a dog runs"))],
            get_transforms(224)["eval"],
        )
        with self.assertRaisesRegex(RuntimeError, "corrupt.jpg"):
            dataset[0]


if __name__ == "__main__":
    unittest.main()
