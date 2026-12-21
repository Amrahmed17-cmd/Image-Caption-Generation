import json
import re
import textwrap
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from common import CAPTIONS, IMG_DIR, OUT, PROCESSED, save, save_stats

STOP = set("a an the in on of is are and with to at his her its their".split())


def split_summary():
    summary = json.load(open(PROCESSED / "summary.json", encoding="utf-8"))
    rows = [{"split": name, **counts} for name, counts in summary["split_counts"].items()]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "split_sizes.csv", index=False)
    print("\nTrain/val/test split:")
    print(table.to_string(index=False))
    print("vocabulary size:", summary["vocabulary_size_including_special_tokens"])


def caption_lengths(df):
    df["length"] = df.caption.str.lower().str.findall(r"[a-z0-9']+").str.len()
    print("captions:", len(df), "| images:", df.image.nunique())
    save_stats(df[["length"]].describe().T, "caption_length_stats", label="feature")
    print("captions longer than 40 words:", int((df.length > 40).sum()))
    df.length.hist(bins=range(0, 41))
    plt.title("Caption length")
    plt.xlabel("words")
    plt.ylabel("captions")
    save("caption_length")


def top_words(df):
    words = Counter(
        w
        for t in df.caption.str.lower()
        for w in re.findall(r"[a-z']+", t)
        if w not in STOP
    )
    top = pd.Series(dict(words.most_common(20)))
    print("\nTop 20 words:", ", ".join(f"{w} ({n})" for w, n in top.items()))
    top[::-1].plot.barh(figsize=(7, 6))
    plt.title("Top 20 words")
    save("top_words")


def sample_images(df):
    names = df.image.drop_duplicates().sample(4, random_state=42)
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, n in zip(axes, names):
        ax.imshow(Image.open(IMG_DIR / n).convert("RGB"))
        ax.axis("off")
        ax.set_title(textwrap.fill(df[df.image == n].caption.iloc[0], 35), fontsize=9)
    save("samples")


def main():
    df = pd.read_csv(CAPTIONS)
    split_summary()
    caption_lengths(df)
    top_words(df)
    sample_images(df)


if __name__ == "__main__":
    main()
