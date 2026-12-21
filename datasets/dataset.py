import json
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from preprocessing.vocab import END_IDX, PAD_IDX, START_IDX, Vocabulary

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_data_paths(cfg):
    data_dir = Path(cfg.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir).resolve()

    image_dir = data_dir / cfg.images_subdir
    processed_dir = Path(getattr(cfg, "processed_dir", "processed_text")).expanduser()
    if not processed_dir.is_absolute():
        processed_dir = data_dir / processed_dir

    return image_dir, processed_dir


def get_transforms(image_size=224):
    if image_size < 1:
        raise ValueError("image_size must be a positive integer")

    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train_transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomApply([
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05)
        ], p=0.3),
        T.ToTensor(),
        normalize,
    ])
    eval_transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        normalize,
    ])

    return {"train": train_transform, "eval": eval_transform}


def read_encoded_captions(path, vocab_size):
    records = []
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Processed caption file was not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path.name}, line {line_number}") from error

            image_name = record.get("image")
            token_ids = record.get("token_ids")

            if not isinstance(image_name, str) or not image_name:
                raise ValueError(f"Missing image filename in {path.name}, line {line_number}")
            if not isinstance(token_ids, list) or len(token_ids) < 2:
                raise ValueError(f"Invalid token_ids in {path.name}, line {line_number}")

            try:
                token_ids = [int(token_id) for token_id in token_ids]
            except (TypeError, ValueError) as error:
                raise ValueError(f"Non-integer token ID in {path.name}, line {line_number}") from error

            if token_ids[0] != START_IDX or token_ids[-1] != END_IDX:
                raise ValueError(f"Caption must start with START and end with END in {path.name}, line {line_number}")

            if min(token_ids) < 0 or max(token_ids) >= vocab_size:
                raise ValueError(f"Token ID outside vocabulary range in {path.name}, line {line_number}")

            records.append((image_name, token_ids))

    if not records:
        raise ValueError(f"No caption records found in {path}")

    return records


class CaptionDataset(Dataset):
    def __init__(self, image_dir, records, transform, max_len=40):
        if max_len < 2:
            raise ValueError("max_len must be at least 2 to keep START and END tokens")

        self.image_dir = Path(image_dir)
        self.records = records
        self.transform = transform
        self.max_len = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        image_name, token_ids = self.records[idx]
        image_path = self.image_dir / image_name

        if not image_path.is_file():
            raise FileNotFoundError(f"Image file was not found: {image_path}")

        try:
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            raise RuntimeError(f"Could not open image: {image_path}") from error

        if self.transform is not None:
            image = self.transform(image)

        token_ids = token_ids.copy()
        if len(token_ids) > self.max_len:
            token_ids = token_ids[: self.max_len - 1] + [END_IDX]

        caption = torch.tensor(token_ids, dtype=torch.long)
        return image, caption


class CollateFn:
    def __init__(self, pad_idx=PAD_IDX):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        if not batch:
            raise ValueError("Cannot create a batch from an empty list")

        images, captions = zip(*batch)
        lengths = torch.tensor([caption.numel() for caption in captions], dtype=torch.long)
        max_length = int(lengths.max().item())
        padded_captions = torch.full(
            (len(captions), max_length),
            self.pad_idx,
            dtype=torch.long,
        )

        for index, caption in enumerate(captions):
            padded_captions[index, :caption.numel()] = caption

        return torch.stack(images), padded_captions, lengths


def make_collate_fn(pad_idx=PAD_IDX):
    return CollateFn(pad_idx)


def check_image_files(image_dir, records):
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image folder was not found: {image_dir}. "
            "Check Config.data_dir and Config.images_subdir."
        )

    required_names = {image_name for image_name, _ in records}
    missing_names = sorted(name for name in required_names if not (image_dir / name).is_file())

    if missing_names:
        preview = ", ".join(missing_names[:5])
        raise FileNotFoundError(
            f"{len(missing_names)} image files referenced by the captions are missing from "
            f"{image_dir}. Examples: {preview}"
        )


def get_loaders(cfg):
    image_dir, processed_dir = resolve_data_paths(cfg)
    vocab_path = processed_dir / "vocab.json"

    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary file was not found: {vocab_path}")

    with vocab_path.open("r", encoding="utf-8") as file:
        vocab = Vocabulary.from_dict(json.load(file))

    transforms = get_transforms(cfg.image_size)
    loaders = {}

    for split_name in ("train", "val", "test"):
        caption_path = processed_dir / "encoded" / f"{split_name}.jsonl"
        records = read_encoded_captions(caption_path, len(vocab))
        check_image_files(image_dir, records)

        dataset = CaptionDataset(
            image_dir=image_dir,
            records=records,
            transform=transforms["train" if split_name == "train" else "eval"],
            max_len=cfg.max_caption_len,
        )

        loaders[split_name] = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=(split_name == "train"),
            num_workers=cfg.num_workers,
            collate_fn=make_collate_fn(),
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )

    return loaders, vocab
