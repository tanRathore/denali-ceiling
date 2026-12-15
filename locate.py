import argparse
import json
import os

import numpy as np

import data as D
import lookup as L

WIDTHS = (0.8, 1.2, 1.6, 2.0, 2.5, 3.5)
FOLDS = 5
HELD = 300


def smoother(grid, spots, counts, width):
    away = spots[None] - grid[:, None]
    w = counts * np.exp(-(away ** 2).sum(2) / (2 * width ** 2))
    a = np.concatenate([np.ones((*w.shape, 1)), away], 2)
    m = np.einsum("gmi,gm,gmj->gij", a, w, a)
    m[:, [1, 2], [1, 2]] += 1e-3 * w.sum(1, keepdims=True) * width ** 2
    ell = np.einsum("gi,gmi,gm->gm", np.linalg.inv(m)[:, 0], a, w)
    return ell, 1 + (ell ** 2 / counts).sum(1)


def surfaces(u, scan, place, cm, rows, width, grid):
    temps, wide = [], []
    for s in np.unique(scan[rows]):
        mine = rows[scan[rows] == s]
        ids, first, inv, count = np.unique(place[mine], return_index=True, return_inverse=True, return_counts=True)
        mean = np.zeros((len(ids), u.shape[1]))
        np.add.at(mean, inv, u[mine])
        ell, spread = smoother(grid, cm[mine][first], count.astype(float), width)
        temps.append(ell @ (mean / count[:, None]))
        wide.append(spread)
    return np.concatenate(temps), np.concatenate(wide)


def placed(a, temps, wide, grid, chunk=256):
    pos = np.tile(grid, (len(temps) // len(grid), 1))
    norm, out = (temps ** 2).sum(1), []
    for i in range(0, len(a), chunk):
        far = ((a[i:i + chunk] ** 2).sum(1)[:, None] + norm - 2 * a[i:i + chunk] @ temps.T) / wide + a.shape[1] * np.log(wide)
        w = np.exp((far.min(1, keepdims=True) - far) / 2)
        w /= w.sum(1, keepdims=True)
        mean = w @ pos
        out.append(np.column_stack([mean, w @ pos ** 2 - mean ** 2]))
    return np.concatenate(out)


def table(cm, step=1.0, edge=2.0):
    lo, hi = cm.min(0) - edge, cm.max(0) + edge
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + step / 2, step), np.arange(lo[1], hi[1] + step / 2, step))
    return np.column_stack([gx.ravel(), gy.ravel()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="denali-data/data")
    ap.add_argument("--positions", default="denali/assets/tag1_positions.json")
    ap.add_argument("--grid", default="3x3")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    theirs = json.load(open(os.path.join(args.out, "theirs.json")))
    d = D.load(args.data, args.positions, args.grid)
    n, cm, group, place, light = len(d["hist"]), 100 * d["xy"], d["group"], d["place"], d["light"]
    x, scan = d["hist"].reshape(n, -1).astype(np.float64), d["obj"] * 2 + d["size"]
    level = d["hist"][..., :40].mean((1, 2, 3))
    rng = np.random.default_rng(0)
    res, kept = {"grid": args.grid, "widths_cm": WIDTHS, "splits": {}}, {}
    for title, (train, test), files in D.splits(d, theirs):
        if "location" not in files:
            continue
        dark = level > np.mean([level[train][light[train] == l].mean() for l in (0, 1)])
        grid, halves = table(cm[train]), []
        for flag in (True, False):
            rows = np.flatnonzero(dark == flag)
            inside = np.isin(rows, train)
            halves.append((rows, inside, L.measured(x[rows], group[rows], np.flatnonzero(inside))))
        folds = np.array_split(rng.permutation(np.unique(place[train])), FOLDS)
        picks = [[rng.choice(np.flatnonzero(inside & np.isin(place[rows], fold)), HELD, replace=False) for rows, inside, u in halves] for fold in folds]
        left = {}
        for width in WIDTHS:
            miss = 0
            for fold, pick in zip(folds, picks):
                for (rows, inside, u), held in zip(halves, pick):
                    keep = np.flatnonzero(inside & ~np.isin(place[rows], fold))
                    got = placed(u[held], *surfaces(u, scan[rows], place[rows], cm[rows], keep, width, grid), grid)
                    miss += ((got[:, :2] - cm[rows][held]) ** 2).sum()
            left[width] = float(np.sqrt(miss / (4 * FOLDS * HELD)))
        width, answers = min(left, key=left.get), np.zeros((n, 4))
        for rows, inside, u in halves:
            mine = np.flatnonzero(np.isin(rows, test))
            answers[rows[mine]] = placed(u[mine], *surfaces(u, scan[rows], place[rows], cm[rows], np.flatnonzero(inside), width, grid), grid)
        got, stored = answers[test], theirs["files"][files["location"]]
        res["splits"][title] = {"train": len(train), "test": len(test), "light_read_right": float(((~dark).astype(int) == light).mean()),
                                "directions": [int(u.shape[1]) for rows, inside, u in halves], "left_out_cm": left, "width_cm": width,
                                "location": L.errors(got[:, :2] / 100, d["xy"][test]), "expects_rmse": float(np.sqrt(got[:, 2:].mean()) / 100),
                                "by_size": {name: L.errors(got[d["size"][test] == i, :2] / 100, d["xy"][test][d["size"][test] == i])["rmse"] for i, name in enumerate(D.SIZES) if (d["size"][test] == i).any()},
                                "theirs": {"rmse": stored["test_mse"] ** 0.5, "mae": stored["test_mae"]}}
        kept[title] = np.column_stack([test, got])
        row = res["splits"][title]
        print(f"{title}: {100 * row['location']['rmse']:.2f} cm, their 1D CNN {100 * row['theirs']['rmse']:.2f} | width {width} cm, "
              f"{left[width]:.2f} cm on training places left out, expects {100 * row['expects_rmse']:.2f}", flush=True)
    np.savez_compressed(os.path.join("data", f"locate_{args.grid}.npz"), **kept)
    path = os.path.join(args.out, f"locate_{args.grid}.json")
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
