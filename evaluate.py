import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.dataset import get_transforms
from evaluation.error_analysis import analyze_predictions, save_error_analysis
from evaluation.metrics import compute_metrics
from utils import get_device, load_for_inference


def load_split_data(split_csv, image_dir):
    image_dir = Path(image_dir)
    references = {}
    image_paths = {}

    with open(split_csv, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            image_id = Path(row["image"]).stem
            references.setdefault(image_id, []).append(row["caption"])
            image_paths[image_id] = image_dir / row["image"]

    return references, image_paths


def load_model_for_evaluation(checkpoint_path, device_name):
    device = get_device(device_name)
    model, vocab, cfg = load_for_inference(str(checkpoint_path), device)
    model.eval()

    return model, vocab, cfg, device


def generate_predictions(
    model, vocab, cfg, image_paths, device, batch_size=None
):
    transform = get_transforms(cfg.image_size)["eval"]
    batch_size = batch_size or cfg.batch_size

    image_ids = sorted(image_paths)
    predictions = {}
    model.eval()

    with torch.no_grad():
        for start in range(0, len(image_ids), batch_size):
            batch_ids = image_ids[start:start + batch_size]
            images = []

            for image_id in batch_ids:
                with Image.open(image_paths[image_id]) as file:
                    images.append(transform(file.convert("RGB")))

            images = torch.stack(images).to(device)
            token_ids, _ = model.generate(
                images, max_len=cfg.max_caption_len
            )

            for i, image_id in enumerate(batch_ids):
                ids = token_ids[i].detach().cpu().tolist()
                predictions[image_id] = vocab.decode(ids)

    return predictions


def save_predictions(references, predictions, output_path):
    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "prediction", "references"])

        for image_id in sorted(references):
            writer.writerow([
                image_id,
                predictions[image_id],
                json.dumps(references[image_id], ensure_ascii=False),
            ])


def save_json(data, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def evaluate_one_model(
    model_name,
    checkpoint_path,
    references,
    image_paths,
    output_dir,
    device_name,
    batch_size=None,
):
    print(f"\nEvaluating {model_name}...")

    model, vocab, cfg, device = load_model_for_evaluation(
        checkpoint_path, device_name
    )

    predictions = generate_predictions(
        model, vocab, cfg, image_paths, device, batch_size
    )

    metrics = compute_metrics(references, predictions)
    errors = analyze_predictions(references, predictions)

    model_output = Path(output_dir) / model_name
    model_output.mkdir(parents=True, exist_ok=True)

    save_json({
        "model": model_name,
        "checkpoint": "/".join(Path(checkpoint_path).parts[-3:]),
        "number_of_images": len(references),
        "corpus": metrics["corpus"],
        "per_image": metrics["per_image"],
    }, model_output / "metrics.json")

    save_predictions(
        references, predictions, model_output / "predictions.csv"
    )
    save_error_analysis(
        errors, model_output / "error_analysis.csv"
    )

    print(f"\n{model_name} results:")
    for name, score in metrics["corpus"].items():
        print(f"{name}: {score:.4f}")

    del model

    return metrics["corpus"]


def compare_models(baseline_scores, attention_scores):
    comparison = {}
    for metric in baseline_scores:
        baseline = baseline_scores[metric]
        attention = attention_scores[metric]
        comparison[metric] = {
            "baseline": baseline,
            "attention": attention,
            "difference": round(attention - baseline, 6),
        }

    return comparison


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split-csv",
        default=str(PROJECT_ROOT / "data" / "processed_text" / "splits" / "test.csv"),
    )
    parser.add_argument(
        "--images", default=str(PROJECT_ROOT / "data" / "images")
    )
    parser.add_argument(
        "--baseline-checkpoint",
        default=str(PROJECT_ROOT / "checkpoints" / "baseline" / "best.pt"),
    )
    parser.add_argument(
        "--attention-checkpoint",
        default=str(PROJECT_ROOT / "checkpoints" / "attention" / "best.pt"),
    )
    parser.add_argument("--output", default=str(PROJECT_ROOT / "evaluation" / "results"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=None)

    args = parser.parse_args()

    references, image_paths = load_split_data(args.split_csv, args.images)
    print(f"Number of evaluation images: {len(references)}")

    baseline_scores = evaluate_one_model(
        model_name="baseline",
        checkpoint_path=args.baseline_checkpoint,
        references=references,
        image_paths=image_paths,
        output_dir=args.output,
        device_name=args.device,
        batch_size=args.batch_size,
    )

    attention_scores = evaluate_one_model(
        model_name="attention",
        checkpoint_path=args.attention_checkpoint,
        references=references,
        image_paths=image_paths,
        output_dir=args.output,
        device_name=args.device,
        batch_size=args.batch_size,
    )

    comparison = compare_models(baseline_scores, attention_scores)
    save_json({
        "number_of_images": len(references),
        "baseline": baseline_scores,
        "attention": attention_scores,
        "comparison": comparison,
        "difference_definition": "Attention minus Baseline",
    }, Path(args.output) / "comparison.json")

    print("\n========== MODEL COMPARISON ==========")
    for metric, values in comparison.items():
        print(
            f"{metric}: Baseline={values['baseline']:.4f}, "
            f"Attention={values['attention']:.4f}, "
            f"Difference={values['difference']:+.4f}"
        )


if __name__ == "__main__":
    main()
