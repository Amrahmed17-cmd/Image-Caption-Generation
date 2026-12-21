import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.prepare_text_data import prepare
from preprocessing.vocab import END_IDX, PAD_IDX, START_IDX, UNK_IDX, Vocabulary, clean_caption, split_images, tokenize


class TestTextPreprocessing(unittest.TestCase):
    def test_clean_caption(self):
        self.assertEqual(clean_caption(" A DOG, Running!!! "), "a dog running")

    def test_tokenize(self):
        self.assertEqual(tokenize("A little girl's toy."), ["a", "little", "girl's", "toy"])

    def test_special_token_ids(self):
        self.assertEqual((PAD_IDX, START_IDX, END_IDX, UNK_IDX), (0, 1, 2, 3))

    def test_vocabulary_build(self):
        vocab = Vocabulary.build(["a dog runs", "a dog jumps"], min_freq=2)
        self.assertIn("a", vocab.stoi)
        self.assertIn("dog", vocab.stoi)
        self.assertNotIn("runs", vocab.stoi)

    def test_encode_decode(self):
        vocab = Vocabulary.build(["a dog runs"], min_freq=1)
        ids = vocab.encode("a dog runs")
        self.assertEqual(ids[0], START_IDX)
        self.assertEqual(ids[-1], END_IDX)
        self.assertEqual(vocab.decode(ids), "a dog runs")

    def test_unknown_word(self):
        vocab = Vocabulary.build(["a dog"], min_freq=1)
        self.assertEqual(vocab.encode("a bird")[2], UNK_IDX)

    def test_save_load(self):
        vocab = Vocabulary.build(["a dog"], min_freq=1)
        restored = Vocabulary.from_dict(vocab.to_dict())
        self.assertEqual(vocab.itos, restored.itos)

    def test_split_is_repeatable_and_disjoint(self):
        names = [f"image_{index}" for index in range(100)]
        first = split_images(names, seed=42)
        second = split_images(names, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(len(set(first["train"]) & set(first["val"])), 0)
        self.assertEqual(len(set(first["train"]) & set(first["test"])), 0)
        self.assertEqual(len(set(first["val"]) & set(first["test"])), 0)

    def test_full_pipeline_on_small_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            captions_path = root / "captions.txt"
            rows = ["image,caption"]
            for index in range(20):
                for caption_index in range(5):
                    rows.append(f"image_{index}.jpg,A dog number {index} running outside {caption_index}")
            captions_path.write_text("\n".join(rows), encoding="utf-8")
            output = root / "processed_text"
            summary = prepare(captions_path, output, min_freq=1, seed=42)
            self.assertEqual(summary["source_caption_rows"], 100)
            self.assertEqual(summary["unique_images"], 20)
            self.assertEqual(summary["image_overlap_count"], 0)
            self.assertTrue((output / "splits" / "train.csv").exists())
            self.assertTrue((output / "encoded" / "test.jsonl").exists())
            saved_vocab = json.loads((output / "vocab.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_vocab["itos"][:4], ["<pad>", "<start>", "<end>", "<unk>"])


if __name__ == "__main__":
    unittest.main()
