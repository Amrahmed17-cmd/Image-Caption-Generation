import argparse
import csv
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CAPTION_FILES = ("annotations/captions_train2017.json", "annotations/captions_val2017.json")
CAPTIONS_PER_IMAGE = 5


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def download(url, path, retries=3, progress=False):
    if path.is_file():
        return
    tmp = path.with_name(path.name + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
                total = int(response.headers.get("Content-Length", 0))
                with tqdm(total=total, unit="B", unit_scale=True, desc=path.name, disable=not progress) as bar:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                        bar.update(len(chunk))
            tmp.replace(path)
            return
        except OSError:
            if attempt == retries - 1:
                raise


def load_coco_captions(zip_path):
    urls, captions = {}, defaultdict(list)
    with zipfile.ZipFile(zip_path) as archive:
        for member in CAPTION_FILES:
            data = json.loads(archive.read(member))
            id_to_name = {}
            for image in data["images"]:
                urls[image["file_name"]] = image["coco_url"]
                id_to_name[image["id"]] = image["file_name"]
            for ann in sorted(data["annotations"], key=lambda a: a["id"]):
                captions[id_to_name[ann["image_id"]]].append(" ".join(ann["caption"].split()))
    return urls, captions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_images", type=int, default=20000)
    parser.add_argument("--image_dir", default="data/images")
    parser.add_argument("--cache_dir", default="data/coco_annotations")
    parser.add_argument("--captions_out", default="data/captions.txt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    image_dir, cache_dir, captions_out = resolve(args.image_dir), resolve(args.cache_dir), resolve(args.captions_out)
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    zip_path = cache_dir / "annotations_trainval2017.zip"
    download(ANNOTATIONS_URL, zip_path, progress=True)
    urls, captions = load_coco_captions(zip_path)

    pool = sorted(name for name in urls if len(captions[name]) >= CAPTIONS_PER_IMAGE)
    chosen = sorted(random.Random(args.seed).sample(pool, args.num_images))
    print(f"COCO 2017 train+val: {len(pool)} images -> sampled {len(chosen)} (seed {args.seed})")

    todo = [name for name in chosen if not (image_dir / name).is_file()]
    failed = []
    with ThreadPoolExecutor(args.workers) as executor:
        futures = {executor.submit(download, urls[name], image_dir / name): name for name in todo}
        for future in tqdm(as_completed(futures), total=len(futures), desc="images", mininterval=10):
            if future.exception() is not None:
                failed.append(futures[future])
    if failed:
        raise SystemExit(f"{len(failed)} images failed to download (e.g. {failed[:3]}). Re-run to retry them.")

    captions_out.parent.mkdir(parents=True, exist_ok=True)
    with open(captions_out, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "caption"])
        for name in chosen:
            for caption in captions[name][:CAPTIONS_PER_IMAGE]:
                writer.writerow([name, caption])
    print(f"Wrote {len(chosen) * CAPTIONS_PER_IMAGE} captions for {len(chosen)} images to {captions_out}")


if __name__ == "__main__":
    main()
