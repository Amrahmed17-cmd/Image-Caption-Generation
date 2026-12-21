import json

import matplotlib.pyplot as plt
import pandas as pd

from common import OUT, ROOT, save, save_stats


def load_runs():
    runs = {}
    for path in sorted(ROOT.glob("checkpoints*/**/history.json")):
        runs[path.parent.name] = pd.DataFrame(json.load(open(path)))
    print({name: len(history) for name, history in runs.items()})
    return runs


def plot_losses(runs):
    for name, h in runs.items():
        best = h.loc[h.val_loss.idxmin()]
        plt.figure(figsize=(7, 4))
        plt.plot(h.epoch, h.train_loss, marker="o", label="train")
        plt.plot(h.epoch, h.val_loss, marker="o", label="val")
        plt.axvline(best.epoch, color="gray", linestyle="--", label=f"best epoch {int(best.epoch)}")
        plt.title(f"Loss - {name}")
        plt.xlabel("epoch")
        plt.ylabel("cross entropy")
        plt.legend()
        save(f"loss_{name}")


def experiment_table(runs):
    table = pd.DataFrame([
        {
            "experiment": name,
            "epochs": len(h),
            "best_epoch": int(h.loc[h.val_loss.idxmin(), "epoch"]),
            "best_val_loss": h.val_loss.min(),
            "final_train_loss": h.train_loss.iloc[-1],
        }
        for name, h in runs.items()
    ])
    table.to_csv(OUT / "experiments.csv", index=False)
    print("\n" + table.to_string(index=False))


def loss_stats(runs):
    rows = {}
    for name, h in runs.items():
        for column in ("train_loss", "val_loss"):
            rows[f"{name}/{column}"] = h[column].describe()
    save_stats(pd.DataFrame(rows).T, "loss_stats", label="model/loss")


def plot_comparison(runs):
    plt.figure(figsize=(8, 5))
    for name, h in runs.items():
        plt.plot(h.epoch, h.val_loss, marker="o", label=name)
    plt.title("Validation loss comparison")
    plt.xlabel("epoch")
    plt.ylabel("val loss")
    plt.legend()
    save("comparison")


def main():
    runs = load_runs()
    plot_losses(runs)
    experiment_table(runs)
    loss_stats(runs)
    plot_comparison(runs)


if __name__ == "__main__":
    main()
