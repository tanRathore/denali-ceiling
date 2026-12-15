import json
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

OBJECTS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "I", "O", "S", "U", "V",
           "circle", "downarrow", "halfcircle", "hexagon", "minus", "plus", "square", "triangle", "uparrow", "widerectangle")
EMPTY = ("NOOBJECT", "NOOBJECTMOUNT")
SIZES = ("4inch", "8inch")
LIGHTS = ("lightoff", "lighton")
MAIN = "benchmark/main_table/checkpoints/{}_1dcnn.pth"
OTHER = "benchmark/generalization/split_checkpoints/splits_{}_{}.pth"


def places(path):
    raw = json.load(open(path))
    return {int(k.split("_")[0][5:]): v[:2] for k, v in raw.items() if k.startswith("frame")}


def read(root, grid, keep):
    rows, kind = [], None
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir() and p.name.endswith("_NLOSdata")):
        parts = folder.name[:-len("_NLOSdata")].split("_")
        if len(parts) < 4 or parts[0] not in keep or parts[2] != grid or not (folder / "spad_histogram").exists():
            continue
        for f in sorted((folder / "spad_histogram").glob("*.npy")):
            if f.stem.isdigit():
                x = np.load(f)
                kind = x.dtype
                rows.append((parts[0], parts[1], parts[3], int(f.stem), x.astype(np.float32)))
    return rows, kind


def table(rows, names, spots):
    count = np.array([len(r[4]) for r in rows])
    each = lambda v: np.repeat(np.array(v), count, axis=0)
    return {"hist": np.concatenate([r[4] for r in rows]),
            "group": each(np.arange(len(rows))),
            "obj": each([names.index(r[0]) for r in rows]),
            "size": each([SIZES.index(r[1]) if r[1] in SIZES else -1 for r in rows]),
            "light": each([LIGHTS.index(r[2]) for r in rows]),
            "place": each([r[3] for r in rows]),
            "xy": each([spots[r[3]] for r in rows]).astype(np.float64)}


def load(root, where, grid="3x3", cache="data"):
    path = os.path.join(cache, f"captures_{grid}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    spots = places(where)
    print("reading", root, flush=True)
    rows, kind = read(root, grid, OBJECTS)
    if not rows:
        raise SystemExit(f"no {grid} folders in {root}")
    out = table(rows, OBJECTS, spots)
    print(len(out["hist"]), "captures of", len(rows), "scenes, shape", out["hist"].shape[1:], "stored as", kind,
          "counts from", out["hist"].min(), "to", out["hist"].max(), flush=True)
    rows, kind = read(root, grid, EMPTY)
    if rows:
        out.update({"empty_" + k: v for k, v in table(rows, EMPTY, spots).items()})
        print(len(out["empty_hist"]), "captures of", len(rows), "scenes without an object", flush=True)
    os.makedirs(cache, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def paper_split(n, labels=None):
    return train_test_split(np.arange(n), test_size=0.3, shuffle=True, random_state=42, stratify=labels)


def grouped_split(group):
    keys = list(range(int(group.max()) + 1))
    np.random.RandomState(42).shuffle(keys)
    test = np.isin(group, keys[:int(len(keys) * 0.3)])
    return np.flatnonzero(~test), np.flatnonzero(test)


def splits(d, theirs):
    n = len(d["hist"])
    name, size, every = np.array(OBJECTS)[d["obj"]], np.array(SIZES)[d["size"]], np.arange(n)
    held, shape, small = np.isin(d["place"], theirs["test_places"]), np.isin(name, theirs["test_objects"]), size == "4inch"
    files = lambda kind, skip: {task: OTHER.format(short, kind) for task, short in (("location", "loc"), ("object", "obj"), ("size", "size")) if task != skip}
    return (("at random, the split for location", paper_split(n), {"location": MAIN.format("reg")}),
            ("at random, the split for object", paper_split(n, name), {"object": MAIN.format("obj")}),
            ("at random, the split for size", paper_split(n, size), {"size": MAIN.format("size")}),
            ("repeats kept together", grouped_split(d["group"]), files("random_grouped", None)),
            ("places held out", (every[~held], every[held]), files("by_location", None)),
            ("shapes held out", (every[~shape], every[shape]), files("by_object", "object")),
            ("4 inch to 8 inch", (every[small], every[~small]), files("by_size", "size")))


if __name__ == "__main__":
    for grid in ("3x3", "8x8"):
        load("denali-data/data", "denali/assets/tag1_positions.json", grid)
