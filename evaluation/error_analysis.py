import csv
import json
import re
from collections import Counter


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def calculate_similarity(prediction, references):
    pred_words = Counter(tokenize(prediction))
    best_score = 0.0

    for reference in references:
        ref_words = Counter(tokenize(reference))
        common = sum((pred_words & ref_words).values())

        total_pred = sum(pred_words.values())
        total_ref = sum(ref_words.values())

        if total_pred == 0 or total_ref == 0:
            continue

        precision = common / total_pred
        recall = common / total_ref

        if precision + recall == 0:
            score = 0.0
        else:
            score = 2 * precision * recall / (precision + recall)

        best_score = max(best_score, score)

    return best_score


def analyze_predictions(references, predictions):
    results = []

    for image_id in sorted(references):
        prediction = predictions[image_id]
        reference_list = references[image_id]

        words = tokenize(prediction)
        errors = []

        if not words:
            errors.append("Empty Caption")
        elif len(words) <= 2:
            errors.append("Very Short Caption")

        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                errors.append("Repeated Words")
                break

        bigrams = [
            tuple(words[i:i + 2])
            for i in range(len(words) - 1)
        ]
        if len(bigrams) != len(set(bigrams)):
            errors.append("Repeated Phrases")

        similarity = calculate_similarity(prediction, reference_list)
        if similarity < 0.15:
            errors.append("Low Reference Similarity")

        results.append({
            "image_id": image_id,
            "prediction": prediction,
            "references": reference_list,
            "similarity": round(similarity, 4),
            "errors": errors,
            "needs_review": bool(errors),
            "manual_error_type": "",
            "notes": "",
        })

    return results


def save_error_analysis(results, output_path):
    columns = [
        "image_id",
        "prediction",
        "references",
        "similarity",
        "errors",
        "needs_review",
        "manual_error_type",
        "notes",
    ]

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for item in results:
            row = item.copy()
            row["references"] = json.dumps(
                row["references"], ensure_ascii=False
            )
            row["errors"] = json.dumps(
                row["errors"], ensure_ascii=False
            )
            writer.writerow(row)
