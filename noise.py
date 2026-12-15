import argparse
import json
import os

import numpy as np
from scipy.optimize import nnls

import data as D


def curve(mean, var, bins=24):
    keep = mean > 0
    mean, var = mean[keep], var[keep]
    edges = np.logspace(np.log10(mean.min()), np.log10(mean.max()), bins + 1)
    where = np.clip(np.digitize(mean, edges) - 1, 0, bins - 1)
    count = np.bincount(where, minlength=bins)
    use = count >= 50
    m = np.bincount(where, mean, bins)[use] / count[use]
    v = np.bincount(where, var, bins)[use] / count[use]
    return m, v, count[use]


def fit(m, v):
    floor, slope, square = nnls(np.stack([np.ones_like(m), m, m ** 2], 1) / v[:, None], np.ones_like(m))[0]
    return {"floor": float(floor), "per_count": float(slope), "per_count_squared": float(square)}


def link(r, axis):
    a, b = np.moveaxis(r, axis, -1)[..., 1:], np.moveaxis(r, axis, -1)[..., :-1]
    return float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="denali-data/data")
    ap.add_argument("--positions", default="denali/assets/tag1_positions.json")
    ap.add_argument("--grid", default="3x3")
    ap.add_argument("--out", default="results")
    ap.add_argument("--draw", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"noise_{args.grid}.json")

    if not args.draw:
        d = D.load(args.data, args.positions, args.grid)
        sizes = np.bincount(d["group"])
        k = int(np.bincount(sizes).argmax())
        full = np.flatnonzero(sizes == k)
        print(len(sizes), "scenes,", len(full), "with", k, "repeats")
        stack = d["hist"][np.argsort(d["group"], kind="stable")][np.isin(np.sort(d["group"]), full)]
        stack = stack.reshape(len(full), k, *stack.shape[1:]).astype(np.float64)
        res = {"grid": args.grid, "scenes": int(len(full)), "repeats": k, "by_light": {}}
        light = d["light"][np.unique(d["group"], return_index=True)[1]][full]
        for name, part in (("all", np.ones(len(full), bool)), ("light off", light == 0), ("light on", light == 1)):
            s = stack[part]
            if not len(s):
                continue
            mean, var = s.mean(1), s.var(1, ddof=1)
            m, v, count = curve(mean.ravel(), var.ravel())
            gain = s.sum((2, 3, 4)) / s.sum((2, 3, 4)).mean(1, keepdims=True)
            level = s / gain[:, :, None, None, None]
            m2, v2, _ = curve(level.mean(1).ravel(), level.var(1, ddof=1).ravel())
            r = (s - mean[:, None]) / np.sqrt(np.maximum(mean, 1))[:, None]
            res["by_light"][name] = {
                "scenes": int(len(s)), "mean": m.tolist(), "variance": v.tolist(), "bins_in_each": count.tolist(),
                "fit": fit(m, v), "gain_spread": float(gain.std(ddof=1)),
                "mean_after_gain": m2.tolist(), "variance_after_gain": v2.tolist(), "fit_after_gain": fit(m2, v2),
                "link_next_time_bin": link(r, 4), "link_next_pixel": link(r, 3)}
            f = res["by_light"][name]["fit"]
            print(f"{name}: variance = {f['floor']:.3g} + {f['per_count']:.3g} mean + {f['per_count_squared']:.3g} mean^2, "
                  f"gain spread {res['by_light'][name]['gain_spread']:.4f}", flush=True)
        json.dump(res, open(path, "w"), indent=1)
        print("wrote", path)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.load(open(path))
    fig, ax = plt.subplots(figsize=(5.6, 4.2), constrained_layout=True)
    for name, color in (("light off", "#1f3b73"), ("light on", "#c8553d")):
        if name in res["by_light"]:
            b = res["by_light"][name]
            ax.loglog(b["mean"], b["variance"], "o", color=color, ms=4, label=name)
            ax.loglog(b["mean_after_gain"], b["variance_after_gain"], "-", color=color, lw=1, label=name + ", gain removed")
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.loglog(lim, lim, ":", color="gray", label="variance = mean")
    ax.set_xlabel("mean of a histogram bin over the repeats")
    ax.set_ylabel("variance over the repeats")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(os.path.join(args.out, f"noise_{args.grid}.png"), dpi=140)
    print("wrote", os.path.join(args.out, f"noise_{args.grid}.png"))


if __name__ == "__main__":
    main()
