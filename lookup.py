import argparse
import json
import os

import numpy as np

import data as D

PARTS = (("whole histogram", 0, None), ("before the pulse", 0, 40), ("the direct return", 40, 70), ("up to bin 69", 0, 70), ("after the pulse", 70, None))
NEAR = 10


def measured(x, group, train):
    ids, scene, count = np.unique(group[train], return_inverse=True, return_counts=True)
    mean = np.zeros((len(ids), x.shape[1]))
    np.add.at(mean, scene, x[train])
    mean /= count[:, None]
    twice = count[scene] > 1
    rest = (x[train] - mean[scene])[twice] * np.sqrt(count[scene][twice] / (count[scene][twice] - 1))[:, None]
    sd, centre = rest.std(0), mean.mean(0)
    val, vec = np.linalg.eigh(np.cov((mean - centre).T / sd[:, None], bias=True))
    keep = vec[:, val > (1 + np.sqrt(x.shape[1] / len(mean))) ** 2 / count.mean()]
    y = (rest / sd) @ keep
    w, q = np.linalg.eigh(y.T @ y / len(y))
    return ((x - centre) / sd) @ (keep @ (q / np.sqrt(w)) @ q.T)


def nearest(train, test, chunk=1024):
    norm = (train ** 2).sum(1)
    out = np.empty((len(test), NEAR), dtype=np.int64)
    for i in range(0, len(test), chunk):
        far = norm - 2 * test[i:i + chunk] @ train.T
        some = np.argpartition(far, NEAR - 1, axis=1)[:, :NEAR]
        out[i:i + chunk] = np.take_along_axis(some, np.argsort(np.take_along_axis(far, some, 1), 1), 1)
    return out


def errors(pred, true):
    diff = pred - true
    return {"rmse": float(np.sqrt((diff ** 2).mean())), "mae": float(np.abs(diff).mean())}


def vote(labels, true):
    return float((np.array([np.bincount(row).argmax() for row in labels]) == true).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="denali-data/data")
    ap.add_argument("--positions", default="denali/assets/tag1_positions.json")
    ap.add_argument("--grid", default="3x3")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    theirs = json.load(open(os.path.join(args.out, "theirs.json")))
    d = D.load(args.data, args.positions, args.grid)
    n, xy, group = len(d["hist"]), d["xy"], d["group"]
    scan = d["obj"] * 4 + d["size"] * 2 + d["light"]
    res = {"grid": args.grid, "captures": n, "scenes": int(len(np.unique(group))), "nearest": NEAR, "splits": {}}
    for title, (train, test), files in D.splits(d, theirs):
        twin, known = np.isin(group[test], group[train]), np.unique(xy[train], axis=0)
        row = {"train": len(train), "test": len(test), "twin_in_train": float(twin.mean()),
               "always_the_middle": errors(np.broadcast_to(xy[train].mean(0), (len(test), 2)), xy[test]),
               "nearest_known_place": errors(known[((xy[test][:, None] - known[None]) ** 2).sum(2).argmin(1)], xy[test]), "theirs": {}}
        for name, first, last in PARTS:
            u = measured(d["hist"][..., first:last].reshape(n, -1).astype(np.float64), group, train)
            near = train[nearest(u[train], u[test])]
            row[name] = {"directions": u.shape[1], "location": errors(xy[near].mean(1), xy[test]), "location_from_one": errors(xy[near[:, 0]], xy[test]),
                         "object": vote(d["obj"][near], d["obj"][test]), "size": vote(d["size"][near], d["size"][test]),
                         "same_scan": float((scan[near[:, 0]] == scan[test]).mean())}
        said = []
        for task, file in files.items():
            f = theirs["files"][file]
            if task == "location":
                row["theirs"][task] = {"rmse": f["test_mse"] ** 0.5, "mae": f["test_mae"], "train_rmse": f["train_mse"] ** 0.5}
                said.append(f"location {100 * row['whole histogram']['location']['rmse']:.2f} cm, their 1D CNN {100 * row['theirs'][task]['rmse']:.2f}")
            else:
                row["theirs"][task] = {"top1": f["test_metrics"]["top1_acc"], "train_top1": f["train_metrics"]["top1_acc"]}
                said.append(f"{task} {row['whole histogram'][task]:.3f}, theirs {row['theirs'][task]['top1']:.3f}")
        res["splits"][title] = row
        early = row["before the pulse"]
        print(f"{title}: " + ", ".join(said) + f" | before the pulse: location {100 * early['location']['rmse']:.2f} cm, object {early['object']:.3f}", flush=True)
    path = os.path.join(args.out, f"lookup_{args.grid}.json")
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
