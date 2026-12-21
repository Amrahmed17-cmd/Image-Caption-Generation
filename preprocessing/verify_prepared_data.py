import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.vocab import Vocabulary, START_IDX, END_IDX, PAD_IDX, UNK_IDX


def main():
    root = ROOT / "data" / "processed_text"
    with (root / "summary.json").open(encoding="utf-8") as file:
        summary = json.load(file)
    with (root / "vocab.json").open(encoding="utf-8") as file:
        vocab = Vocabulary.from_dict(json.load(file))
    counts = summary["split_counts"].values()
    assert sum(c["images"] for c in counts) == summary["unique_images"]
    assert sum(c["captions"] for c in counts) == summary["source_caption_rows"]
    assert summary["image_overlap_count"] == 0
    assert summary["all_images_accounted_for"] is True
    assert (PAD_IDX, START_IDX, END_IDX, UNK_IDX) == (0, 1, 2, 3)
    assert len(vocab) == summary["vocabulary_size_including_special_tokens"]
    for split in ("train", "val", "test"):
        with (root / "splits" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == summary["split_counts"][split]["captions"]
        with (root / "encoded" / f"{split}.jsonl").open(encoding="utf-8") as file:
            encoded = [json.loads(line) for line in file]
        assert len(encoded) == len(rows)
        assert all(item["token_ids"][0] == START_IDX and item["token_ids"][-1] == END_IDX for item in encoded)
    print(f"Prepared text data verified successfully ({summary['unique_images']} images, "
          f"{summary['source_caption_rows']} captions).")
    print(f"Vocabulary size: {len(vocab)}")
    print(summary["split_counts"])


if __name__ == "__main__":
    main()
