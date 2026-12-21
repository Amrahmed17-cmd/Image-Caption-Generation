import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.vocab import Vocabulary, clean_caption, split_images, tokenize


def read_captions(captions_path):
    captions = defaultdict(list)

    with open(captions_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["image", "caption"]:
            raise ValueError("The captions file must contain image,caption columns")

        for row_number, row in enumerate(reader, start=2):
            image_name = (row.get("image") or "").strip()
            caption = (row.get("caption") or "").strip()
            if not image_name or not caption:
                raise ValueError(f"Empty image name or caption at CSV row {row_number}")
            captions[image_name].append(caption)

    if not captions:
        raise ValueError("No captions were found in the input file")

    return dict(captions)


def write_split(output_dir, split_name, image_names, captions, vocab):
    split_dir = output_dir / "splits"
    encoded_dir = output_dir / "encoded"
    split_dir.mkdir(parents=True, exist_ok=True)
    encoded_dir.mkdir(parents=True, exist_ok=True)

    csv_path = split_dir / f"{split_name}.csv"
    jsonl_path = encoded_dir / f"{split_name}.jsonl"

    with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file, jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image", "caption"])

        for image_name in image_names:
            for original_caption in captions[image_name]:
                cleaned_caption = clean_caption(original_caption)
                tokens = tokenize(cleaned_caption)
                token_ids = vocab.encode(cleaned_caption)
                writer.writerow([image_name, cleaned_caption])
                record = {
                    "image": image_name,
                    "caption": cleaned_caption,
                    "tokens": tokens,
                    "token_ids": token_ids,
                }
                jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare(captions_path, output_dir, min_freq=5, seed=42):
    captions = read_captions(captions_path)
    splits = split_images(captions.keys(), seed=seed)

    train_captions = [caption for image in splits["train"] for caption in captions[image]]
    vocab = Vocabulary.build(train_captions, min_freq=min_freq)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_counts = {}
    for split_name, image_names in splits.items():
        write_split(output_dir, split_name, image_names, captions, vocab)
        split_counts[split_name] = {
            "images": len(image_names),
            "captions": sum(len(captions[image]) for image in image_names),
        }

    with (output_dir / "vocab.json").open("w", encoding="utf-8") as file:
        json.dump(vocab.to_dict(), file, ensure_ascii=False, indent=2)

    with (output_dir / "split_manifest.json").open("w", encoding="utf-8") as file:
        json.dump(splits, file, ensure_ascii=False, indent=2)

    caption_lengths = [len(tokenize(caption)) for values in captions.values() for caption in values]
    train_token_count = sum(len(tokenize(caption)) for caption in train_captions)
    summary = {
        "source_file": Path(captions_path).name,
        "source_caption_rows": sum(len(values) for values in captions.values()),
        "unique_images": len(captions),
        "captions_per_image_distribution": dict(Counter(len(values) for values in captions.values())),
        "split_seed": seed,
        "split_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        "split_counts": split_counts,
        "vocabulary_min_frequency": min_freq,
        "vocabulary_size_including_special_tokens": len(vocab),
        "training_token_count": train_token_count,
        "caption_token_length": {
            "minimum": min(caption_lengths),
            "maximum": max(caption_lengths),
            "average": round(sum(caption_lengths) / len(caption_lengths), 2),
        },
        "special_tokens": {"<pad>": 0, "<start>": 1, "<end>": 2, "<unk>": 3},
    }

    split_sets = [set(splits[name]) for name in ("train", "val", "test")]
    overlap_count = sum(len(split_sets[i] & split_sets[j]) for i in range(3) for j in range(i + 1, 3))
    summary["image_overlap_count"] = overlap_count
    summary["all_images_accounted_for"] = len(set.union(*split_sets)) == len(captions)

    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captions", required=True)
    parser.add_argument("--output", default="processed_text")
    parser.add_argument("--min-freq", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = prepare(args.captions, args.output, args.min_freq, args.seed)
    print(f"Images: {summary['unique_images']}")
    print(f"Captions: {summary['source_caption_rows']}")
    print(f"Vocabulary size: {summary['vocabulary_size_including_special_tokens']}")
    for split_name, counts in summary["split_counts"].items():
        print(f"{split_name}: {counts['images']} images, {counts['captions']} captions")
    print(f"Image overlap: {summary['image_overlap_count']}")


if __name__ == "__main__":
    main()
