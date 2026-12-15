import argparse
import json
import os

import numpy as np

import data as D

KINDS = ("all", "time only", "pixels only")
STEPS = 9


def views(x):
    x = x.astype(np.float64)
    flat = lambda y, n: y.reshape(*y.shape[:len(y.shape) - n], -1)
    return {"all": flat(x, 3), "time only": x.sum((-3, -2)), "pixels only": flat(x.sum(-1), 2)}


def scans(d, prefix=""):
    hist, place = d[prefix + "hist"], d[prefix + "place"]
    kinds, which = np.unique(np.stack([d[prefix + f] for f in ("obj", "size", "light")], 1), axis=0, return_inverse=True)
    for g, (obj, size, light) in enumerate(kinds):
        rows = np.flatnonzero(which.ravel() == g)
        count = np.bincount(place[rows], minlength=100)
        k = int(count[count > 0].min())
        if (count > 0).sum() < 100 or k < 2:
            continue
        order = rows[np.argsort(place[rows], kind="stable")]
        keep = np.concatenate([order[place[order] == p][:k] for p in range(100)])
        yield hist[keep].reshape(100, k, *hist.shape[1:]), {"obj": int(obj), "size": int(size), "light": int(light)}


def rest(x, kind):
    a = views(x)[kind]
    return (a - a.mean(1, keepdims=True)).reshape(-1, a.shape[2]) * np.sqrt(a.shape[1] / (a.shape[1] - 1))


def frame(mine, others, kind):
    sd = np.sqrt(np.mean([(rest(x, kind) ** 2).mean(0) for x in mine], 0))
    mean = np.mean([views(x)[kind].mean((0, 1)) for x in mine], 0)
    centre = np.concatenate([(views(x)[kind].mean(1) - mean) / sd for x in others])
    size, turn = np.linalg.svd(centre, full_matrices=False)[1:]
    keep = turn[size ** 2 / len(centre) > (1 + np.sqrt(len(sd) / len(centre))) ** 2 / mine[0].shape[1]].T
    y = np.concatenate([rest(x, kind) / sd @ keep for x in mine])
    w, q = np.linalg.eigh(y.T @ y / len(y))
    return mean, sd, keep @ (q / np.sqrt(w)) @ q.T


def cross(d, e):
    k = d.shape[1]
    return ((d.sum(1) * e.sum(1)).sum(-1) - (d * e).sum((1, 2))) / (k * (k - 1))


def among(m, n):
    return ((m.sum(0) * n.sum(0)).sum(-1) - (m * n).sum((0, 2))) / (len(m) * (len(m) - 1))


def ci(x, rng, n=2000):
    m = x[rng.integers(len(x), size=(n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def bound(f, back, prior, sure, spread=0):
    f = back.transpose(0, 2, 1) @ f[..., [[0, 1], [1, 2]]] @ back
    val, vec = np.linalg.eigh(f.mean(0) if f.ndim == 4 else f)
    if f.ndim == 4:
        spread = np.einsum("cik,ncij,cjk->nck", vec, f, vec).std(0, ddof=1) / np.sqrt(len(f))
    val = np.where(val > sure * spread, val, 0)
    return np.linalg.inv((vec * val[:, None]) @ vec.transpose(0, 2, 1) + prior)


def floor(parts, back, prior, sure=0):
    return float(100 * np.sqrt(np.mean([np.trace(bound(p, back, prior, sure), axis1=1, axis2=2) / 2 for p in parts])))


def own(f, back, prior):
    f = back.transpose(0, 2, 1) @ f[..., [[0, 1], [1, 2]]] @ back
    val, vec = np.linalg.eigh(f.mean(0))
    much = np.trace(f, axis1=2, axis2=3).mean(1)
    cell = (vec * np.clip(val, 0, None)[:, None]) @ vec.transpose(0, 2, 1)
    return np.trace(np.linalg.inv(np.clip(much / much.mean(), 0, None)[:, None, None, None] * cell + prior), axis1=2, axis2=3) / 2


def match(u, spot):
    out, k = [], u.shape[1]
    for i in range(k):
        far = ((u[:, i, None] - np.delete(u, i, 1).mean(1)[None]) ** 2).sum(2)
        best = far.argmin(1)
        w = np.exp((far.min(1, keepdims=True) - far) * (k - 1) / (2 * k))
        out.append([(best == np.arange(len(u))).mean(), ((spot[best] - spot) ** 2).mean(), (((w @ spot) / w.sum(1, keepdims=True) - spot) ** 2).mean()])
    return np.mean(out, 0)


def measure(args, path):
    d = D.load(args.data, args.positions, args.grid)
    rng = np.random.default_rng(0)
    spot = np.array([d["xy"][d["place"] == p][0] for p in range(100)])
    row, col = np.argsort(np.argsort(spot[:, 1])) // 10, np.argsort(np.argsort(spot[:, 0])) // 10
    grid = np.full((10, 10), -1)
    grid[row, col] = np.arange(100)
    pairs = [[(grid[:, :-k].ravel(), grid[:, k:].ravel()), (grid[:-k].ravel(), grid[k:].ravel())] for k in range(1, STEPS + 1)]
    here, right, up = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel(), grid[1:, :-1].ravel()
    back = np.linalg.inv(np.stack([spot[right] - spot[here], spot[up] - spot[here]], 2))
    prior = np.diag(1 / spot.var(0))
    lag = np.abs(pairs[0][1][0] - pairs[0][1][1])
    objects, empty = list(scans(d)), list(scans(d, "empty_"))
    lights = sorted({f["light"] for _, f in objects})
    frames = {(l, h, kind): frame([x for x, f in objects if f["light"] == l], [x for x, f in objects if f["light"] == l and f["obj"] % 2 != h], kind)
              for l in lights for h in (0, 1) for kind in KINDS}
    res = {"grid": args.grid, "kinds": KINDS, "cells": ((spot[here] + spot[right] + spot[up]) / 3).tolist(),
           "step_m": [float(np.linalg.norm(spot[b] - spot[a], axis=1).mean()) for a, b in pairs[0]],
           "always_the_middle_cm": float(100 * np.sqrt(spot.var(0).mean())),
           "directions": {D.LIGHTS[l]: {kind: [int(frames[l, h, kind][2].shape[1]) for h in (0, 1)] for kind in KINDS} for l in lights}}

    def seen(x, fact, half, kind):
        mean, sd, turn = frames[fact["light"], half, kind]
        return ((views(x)[kind] - mean) / sd) @ turn

    def table(group):
        out = np.zeros((len(group), 2, STEPS, len(KINDS)))
        for n, (x, fact) in enumerate(group):
            for j, kind in enumerate(KINDS):
                u = seen(x, fact, fact["obj"] % 2 if group is objects else 0, kind)
                for k in range(STEPS):
                    for axis in (0, 1):
                        a, b = pairs[k][axis]
                        out[n, axis, k, j] = cross(u[a] - u[b], u[a] - u[b]).mean()
        return out

    def late(group):
        out = {}
        for x, fact in group:
            u = seen(x, fact, fact["obj"] % 2 if group is objects else 0, "all")
            a, b = pairs[0][1]
            each = cross(u[a] - u[b], u[a] - u[b])
            for step in np.unique(lag):
                out.setdefault(int(step), []).append(float(each[lag == step].mean()))
        return {step: float(np.mean(v)) for step, v in out.items()}

    apart = table(objects)
    light, size, odd = (np.array([f[key] for _, f in objects]) for key in ("light", "size", "obj"))
    odd = odd % 2
    near = apart[:, :, 0, 0].mean(1)
    profile = np.zeros(d["hist"].shape[1:])
    each, mean_x, mean_y, found = ({kind: [] for kind in KINDS} for _ in range(4))
    for x, fact in objects:
        sd = frames[fact["light"], 0, "all"][1]
        v = views(x)["all"] / sd
        for a, b in pairs[0]:
            dd = v[a] - v[b]
            profile += ((dd.sum(1) ** 2 - (dd ** 2).sum(1)) / (dd.shape[1] * (dd.shape[1] - 1))).mean(0).reshape(profile.shape) / (2 * len(objects))
        for kind in KINDS:
            u = seen(x, fact, fact["obj"] % 2, kind)
            dx, dy = u[right] - u[here], u[up] - u[here]
            each[kind].append(np.stack([cross(dx, dx), cross(dx, dy), cross(dy, dy)], 1))
            found[kind].append(match(u, spot))
            mean_x[kind].append(dx.mean(1))
            mean_y[kind].append(dy.mean(1))
    sets = [np.flatnonzero((size == s) & (light == l)) for s in np.unique(size) for l in lights]
    names = [f"{D.SIZES[s]}, {D.LIGHTS[l]}" for s in np.unique(size) for l in lights]
    halves = [np.flatnonzero((size == s) & (light == l) & (odd == h)) for s in np.unique(size) for l in lights for h in (0, 1)]
    out = {"scans": len(objects),
           "apart": {axis: {kind: [ci(apart[:, a, k, j], rng) for k in range(STEPS)] for j, kind in enumerate(KINDS)} for a, axis in enumerate("xy")},
           "one_step_by_light": {D.LIGHTS[l]: ci(near[light == l], rng) for l in lights},
           "one_step_by_size": {D.SIZES[s]: ci(near[size == s], rng) for s in np.unique(size)},
           "one_step_in_y_by_captures_between": late(objects),
           "over_time": profile.sum((0, 1)).tolist(), "over_pixels": profile.sum(2).tolist(), "mean_histogram": d["hist"].mean((0, 1, 2)).tolist(),
           "floor_cm": {}, "floor_clear_of_noise_cm": {}, "floor_shared_between_objects_cm": {}, "floor_by_size_and_light_cm": {},
           "floor_with_each_scans_strength_cm": {}, "floor_each_scan_alone_cm": {}, "matched_to_the_other_repeats": {},
           "shared_between_objects": {}, "cells": {}}
    for kind in KINDS:
        info, hit = np.array(each[kind]), np.array(found[kind])
        mx, my = [np.array([mean_x[kind][i] for i in h]) for h in halves], [np.array([mean_y[kind][i] for i in h]) for h in halves]
        common = lambda picks: [np.stack([among(a[p], a[p]), among(a[p], b[p]), among(b[p], b[p])], 1) for a, b, p in zip(mx, my, picks)]
        every = [np.arange(len(h)) for h in halves]
        for label, sure in (("floor_cm", 0), ("floor_clear_of_noise_cm", 2)):
            best = floor([info[s] for s in sets], back, prior, sure)
            draws = [floor([info[s[rng.integers(len(s), size=len(s))]] for s in sets], back, prior, sure) for _ in range(300)]
            out[label][kind] = [best, float(2 * best - np.percentile(draws, 97.5)), float(2 * best - np.percentile(draws, 2.5))]
        best = floor(common(every), back, prior)
        draws = [floor(common([np.unique(rng.integers(len(h), size=len(h))) for h in halves]), back, prior) for _ in range(300)]
        out["floor_shared_between_objects_cm"][kind] = [best, float(2 * best - np.percentile(draws, 97.5)), float(2 * best - np.percentile(draws, 2.5))]
        both = np.mean(common(every), (0, 1))
        out["shared_between_objects"][kind] = {"x": float(both[0]), "y": float(both[2]), "within_one_scan": {"x": float(info[:, :, 0].mean()), "y": float(info[:, :, 2].mean())}}
        out["floor_by_size_and_light_cm"][kind] = {name: floor([info[s]], back, prior) for name, s in zip(names, sets)}
        out["floor_with_each_scans_strength_cm"][kind] = float(100 * np.sqrt(np.mean([own(info[s], back, prior) for s in sets])))
        out["floor_each_scan_alone_cm"][kind] = floor(list(info), back, prior)
        out["matched_to_the_other_repeats"][kind] = {"right_place": float(hit[:, 0].mean()), "nearest_cm": float(100 * np.sqrt(hit[:, 1].mean())),
                                                     "weighted_cm": float(100 * np.sqrt(hit[:, 2].mean())),
                                                     "weighted_by_size_and_light_cm": {name: float(100 * np.sqrt(hit[s, 2].mean())) for name, s in zip(names, sets)}}
        out["cells"][kind] = np.mean([bound(info[s], back, prior, 0) for s in sets], 0).reshape(-1, 4)[:, [0, 1, 3]].tolist()
    res["objects"] = out
    a, f, s, m = out["apart"], out["floor_cm"], out["floor_shared_between_objects_cm"], out["matched_to_the_other_repeats"]
    print(f"objects, {len(objects)} scans: one step apart in x {a['x']['all'][0][0]:.1f} [{a['x']['all'][0][1]:.1f}, {a['x']['all'][0][2]:.1f}], "
          f"in y {a['y']['all'][0][0]:.1f} [{a['y']['all'][0][1]:.1f}, {a['y']['all'][0][2]:.1f}], "
          f"time only {a['x']['time only'][0][0]:.1f} and {a['y']['time only'][0][0]:.1f}, pixels only {a['x']['pixels only'][0][0]:.1f} and {a['y']['pixels only'][0][0]:.1f}", flush=True)
    print(f"smallest error over the table {f['all'][0]:.2f} cm [{f['all'][1]:.2f}, {f['all'][2]:.2f}], time only {f['time only'][0]:.2f}, pixels only {f['pixels only'][0]:.2f}", flush=True)
    print(f"from what objects share {s['all'][0]:.2f} cm [{s['all'][1]:.2f}, {s['all'][2]:.2f}], time only {s['time only'][0]:.2f}, pixels only {s['pixels only'][0]:.2f}, "
          f"knowing nothing {res['always_the_middle_cm']:.2f}", flush=True)
    print(f"one capture matched to the other repeats of its scan: right place {m['all']['right_place']:.3f}, {m['all']['weighted_cm']:.2f} cm, "
          f"time only {m['time only']['weighted_cm']:.2f}, pixels only {m['pixels only']['weighted_cm']:.2f}", flush=True)
    if empty:
        still = table(empty)
        between = {}
        for l in lights:
            two = [seen(x, f, 0, "all").mean(1) for x, f in empty if f["light"] == l]
            if len(two) == 2:
                between[D.LIGHTS[l]] = {f"{k + 1} steps in {axis}": float(((two[0][a] - two[0][b]) * (two[1][a] - two[1][b])).sum(1).mean())
                                        for k in (0, STEPS - 1) for axis, (a, b) in zip("xy", pairs[k])}
        res["empty"] = {"scans": len(empty), "repeats": int(empty[0][0].shape[1]),
                        "apart": {axis: {kind: [float(still[:, a, k, j].mean()) for k in range(STEPS)] for j, kind in enumerate(KINDS)} for a, axis in enumerate("xy")},
                        "one_step_in_y_by_captures_between": late(empty), "between_the_two_scans": between}
        e = res["empty"]["apart"]
        print(f"empty, {len(empty)} scans: one step apart in x {e['x']['all'][0]:.1f}, in y {e['y']['all'][0]:.1f}, nine steps {e['x']['all'][-1]:.1f} and {e['y']['all'][-1]:.1f}", flush=True)
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path)


def draw(args, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    res = json.load(open(path))
    o = res["objects"]
    far = 100 * np.mean(res["step_m"]) * np.arange(1, STEPS + 1)
    colors = dict(zip(res["kinds"], ("#1f3b73", "#c8553d", "#2a9d8f")))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for kind in res["kinds"]:
        for axis, style in (("x", "o-"), ("y", "s--")):
            v = np.array(o["apart"][axis][kind])
            ax[0].plot(far, v[:, 0], style, ms=3, color=colors[kind], label=f"{kind}, along {axis}")
            ax[0].fill_between(far, v[:, 1], v[:, 2], color=colors[kind], alpha=0.15, lw=0)
    if "empty" in res:
        ax[0].plot(far, res["empty"]["apart"]["x"]["all"], ":", color="gray", label="no object, along x")
        ax[0].plot(far, res["empty"]["apart"]["y"]["all"], "-.", color="gray", label="no object, along y")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("distance between two places (cm)")
    ax[0].set_ylabel("how far apart their captures are (d' squared)")
    ax[0].set_title("how well two places can be told apart", fontsize=10)
    ax[0].legend(fontsize=7, frameon=False)
    ax[1].plot(o["over_time"], color="#1f3b73")
    ax[1].set_xlabel("time bin")
    ax[1].set_ylabel("d' squared from each time bin, one step")
    ax[1].set_title("where in time the position shows", fontsize=10)
    twin = ax[1].twinx()
    twin.semilogy(o["mean_histogram"], color="gray", lw=0.8)
    twin.set_ylabel("mean count (gray)")
    cells = 100 * np.array(res["cells"])
    for kind in ("time only", "all"):
        for (x, y), (xx, xy, yy) in zip(cells, 1e4 * np.array(o["cells"][kind])):
            val, vec = np.linalg.eigh([[xx, xy], [xy, yy]])
            ax[2].add_patch(Ellipse((x, y), 2 * np.sqrt(val[1]), 2 * np.sqrt(val[0]), angle=float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))),
                                    fill=False, color=colors[kind], lw=0.9))
        ax[2].plot([], [], color=colors[kind], label=f"{kind}: {o['floor_cm'][kind][0]:.1f} cm over the table")
    ax[2].set_xlim(cells[:, 0].min() - 6, cells[:, 0].max() + 6)
    ax[2].set_ylim(cells[:, 1].min() - 6, cells[:, 1].max() + 9)
    ax[2].set_aspect("equal")
    ax[2].set_xlabel("x (cm)")
    ax[2].set_ylabel("y (cm)")
    ax[2].set_title("smallest error one capture allows, one standard deviation", fontsize=10)
    ax[2].legend(fontsize=7, frameon=False, loc="upper right")
    fig.savefig(os.path.join(args.out, f"apart_{args.grid}.png"), dpi=140)
    print("wrote", os.path.join(args.out, f"apart_{args.grid}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="denali-data/data")
    ap.add_argument("--positions", default="denali/assets/tag1_positions.json")
    ap.add_argument("--grid", default="3x3")
    ap.add_argument("--out", default="results")
    ap.add_argument("--draw", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"apart_{args.grid}.json")
    if not args.draw:
        measure(args, path)
    draw(args, path)


if __name__ == "__main__":
    main()
