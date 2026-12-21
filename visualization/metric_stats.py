import json

import pandas as pd

from common import ROOT, save_stats

RESULTS = ROOT / "evaluation" / "results"


def main():
    rows = {}
    for path in sorted(RESULTS.glob("*/metrics.json")):
        data = json.load(open(path, encoding="utf-8"))
        per_image = pd.DataFrame(data["per_image"]).T.astype(float)
        for metric in per_image.columns:
            stats = per_image[metric].describe()
            stats["corpus_score"] = data["corpus"][metric]
            rows[f"{path.parent.name}/{metric}"] = stats
    save_stats(pd.DataFrame(rows).T, "metric_stats", label="model/metric")


if __name__ == "__main__":
    main()
