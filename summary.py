import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="3x3")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    look, loc, apart = (json.load(open(os.path.join(args.out, f"{name}_{args.grid}.json"))) for name in ("lookup", "locate", "apart"))
    names = list(loc["splits"])
    rows = (("their 1D CNN", "#8a8a8a", [100 * loc["splits"][n]["theirs"]["rmse"] for n in names]),
            ("the ten nearest captures", "#2a9d8f", [100 * look["splits"][n]["whole histogram"]["location"]["rmse"] for n in names]),
            ("a surface for every scan", "#1f3b73", [100 * loc["splits"][n]["location"]["rmse"] for n in names]))
    o = apart["objects"]
    fig, ax = plt.subplots(figsize=(10, 4.6), constrained_layout=True)
    at = np.arange(len(names))
    for k, (label, color, values) in enumerate(rows):
        ax.bar(at + 0.27 * (k - 1), values, 0.25, color=color, label=label)
        for x, v in zip(at + 0.27 * (k - 1), values):
            ax.text(x, v + 0.1, f"{v:.2f}", ha="center", fontsize=7)
        print(label + ": " + ", ".join(f"{v:.2f}" for v in values))
    ax.axhline(apart["always_the_middle_cm"], color="black", lw=0.8, ls=":", label="knowing nothing")
    ax.axhline(o["matched_to_the_other_repeats"]["all"]["weighted_cm"], color="#c8553d", lw=0.9, ls="--", label="one capture matched to the other repeats of its scan")
    ax.axhspan(o["floor_cm"]["all"][0], o["floor_with_each_scans_strength_cm"]["all"], color="#c8553d", alpha=0.35, lw=0, label="what the noise in one capture allows")
    ax.set_xticks(at)
    ax.set_xticklabels([n.split(",")[0] for n in names])
    ax.set_ylabel("error in locating the object (cm)")
    ax.set_ylim(0, 12.8)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    fig.savefig(os.path.join(args.out, f"summary_{args.grid}.png"), dpi=140)
    print("wrote", os.path.join(args.out, f"summary_{args.grid}.png"))


if __name__ == "__main__":
    main()
