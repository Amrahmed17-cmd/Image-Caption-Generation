import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "report_figures"
OUT.mkdir(exist_ok=True)
IMG_DIR = ROOT / "data" / "images"
CAPTIONS = ROOT / "data" / "captions.txt"
PROCESSED = ROOT / "data" / "processed_text"


def save_stats(stats, name, label="name"):
    stats = stats.round(4)
    stats["count"] = stats["count"].astype(int)
    stats.index.name = label
    stats.to_csv(OUT / f"{name}.csv")
    print(f"\n{name}:")
    print(stats.to_string())
    print(f"saved {OUT / (name + '.csv')}")


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=150)
    plt.close()
    print(f"saved {OUT / (name + '.png')}")
