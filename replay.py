import argparse
import json
import os
import zipfile

import numpy as np
from scipy.special import erf

import data as D
import theirs as T


class Weights(T.Reader):
    def __init__(self, z, name):
        super().__init__(z.open(name))
        self.z, self.root = z, name[:-len("data.pkl")]

    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return lambda store, start, size, *rest: store[start:start + int(np.prod(size))].reshape(size)
        if module == "torch" and name.endswith("Storage"):
            return {"FloatStorage": np.float32, "LongStorage": np.int64}[name]
        return super().find_class(module, name)

    def persistent_load(self, pid):
        return np.frombuffer(self.z.read(self.root + "data/" + pid[2]), pid[1])


def record(path):
    z = zipfile.ZipFile(path)
    return Weights(z, next(n for n in z.namelist() if n.endswith("data.pkl"))).load()


def gelu(x):
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


def layer(x, s, i):
    w = s[f"conv{i}.weight"]
    k = w.shape[2]
    seen = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (0, 0), (k // 2, k // 2))), k, axis=2)
    x = np.einsum("bctk,ock->bot", seen, w, optimize=True)
    scale = s[f"bn{i}.weight"] / np.sqrt(s[f"bn{i}.running_var"] + 1e-5)
    return gelu(x * scale[:, None] + (s[f"bn{i}.bias"] - s[f"bn{i}.running_mean"] * scale)[:, None])


def answer(x, s, chunk=256):
    first, last = ("mlp.0", "out_linear") if "out_linear.weight" in s else ("head.2", "head.5")
    out = []
    for i in range(0, len(x), chunk):
        h = layer(layer(layer(x[i:i + chunk], s, 1), s, 2), s, 3).mean(2)
        out.append(gelu(h @ s[first + ".weight"].T + s[first + ".bias"]) @ s[last + ".weight"].T + s[last + ".bias"])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="denali-data/data")
    ap.add_argument("--positions", default="denali/assets/tag1_positions.json")
    ap.add_argument("--repo", default="denali")
    ap.add_argument("--grid", default="3x3")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    theirs = json.load(open(os.path.join(args.out, "theirs.json")))
    scaling = json.load(open(os.path.join(args.repo, os.path.dirname(D.OTHER), "preprocessing_manifest.json")))
    d = D.load(args.data, args.positions, args.grid)
    raw = d["hist"].reshape(len(d["hist"]), -1, d["hist"].shape[-1])
    logs = np.log1p(np.clip(raw, 0, None))
    truth = {"location": d["xy"], "object": d["obj"], "size": d["size"]}
    res, kept = {"grid": args.grid, "splits": {}}, {}
    for title, (train, test), files in D.splits(d, theirs):
        row = {}
        for task, file in files.items():
            whole, stored, norm = record(os.path.join(args.repo, file)), theirs["files"][file], scaling.get(os.path.basename(file))
            x = (logs[test] - norm["normalization"]["mean"]) / norm["normalization"]["std"] if norm else raw[test]
            out = answer(x.astype(np.float32), whole["model_state_dict"])
            if task == "location":
                diff = out - truth[task][test]
                row[task] = {"rmse": float(np.sqrt((diff ** 2).mean())), "mae": float(np.abs(diff).mean()),
                             "stored_rmse": stored["test_mse"] ** 0.5, "stored_mae": stored["test_mae"]}
                kept[title] = (test, out)
                print(f"{title}: location {100 * row[task]['rmse']:.3f} cm here, {100 * row[task]['stored_rmse']:.3f} in their file", flush=True)
            else:
                row[task] = {"top1": float((out.argmax(1) == truth[task][test]).mean()), "stored_top1": stored["test_metrics"]["top1_acc"]}
                print(f"{title}: {task} {row[task]['top1']:.4f} here, {row[task]['stored_top1']:.4f} in their file", flush=True)
                if title.startswith("at random"):
                    said = np.asarray(whole["test_metrics"]["predictions"])
                    row[task].update({"their_stored_answers_on_these_captures": float((said == truth[task][test]).mean()),
                                      "their_stored_answers_same_as_here": float((said == out.argmax(1)).mean())})
                    print(f"   their stored answers score {row[task]['their_stored_answers_on_these_captures']:.4f} on these captures "
                          f"and are the same as the answers here for {row[task]['their_stored_answers_same_as_here']:.3f} of them", flush=True)
        res["splits"][title] = row
    test, out = kept["at random, the split for location"]
    wrong = ((out - d["xy"][test]) ** 2).mean(1)
    cm = lambda mask: float(100 * np.sqrt(wrong[mask].mean()))
    res["main_location_model"] = {"by_place": [cm(d["place"][test] == p) for p in range(100)],
                                  "by_size": {name: cm(d["size"][test] == i) for i, name in enumerate(D.SIZES)},
                                  "by_light": {name: cm(d["light"][test] == i) for i, name in enumerate(D.LIGHTS)},
                                  "by_size_and_light": {f"{a}, {b}": cm((d["size"][test] == i) & (d["light"][test] == j))
                                                        for i, a in enumerate(D.SIZES) for j, b in enumerate(D.LIGHTS)},
                                  "by_object": {name: cm(d["obj"][test] == i) for i, name in enumerate(D.OBJECTS)}}
    np.savez_compressed(os.path.join("data", f"replay_{args.grid}.npz"), **{title: np.column_stack([t, o]) for title, (t, o) in kept.items()})
    path = os.path.join(args.out, f"replay_{args.grid}.json")
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
