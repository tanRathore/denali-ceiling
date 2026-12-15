import argparse
import codecs
import json
import os
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

import data as D

CORE = (getattr(np, "_core", None) or np.core).multiarray
SAFE = {"OrderedDict": OrderedDict, "ndarray": np.ndarray, "dtype": np.dtype, "_reconstruct": CORE._reconstruct, "scalar": CORE.scalar, "encode": codecs.encode}


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "torch":
            return lambda *a, **k: None
        if module.split(".")[0] in ("collections", "numpy", "_codecs") and name in SAFE:
            return SAFE[name]
        raise pickle.UnpicklingError(f"{module}.{name} is not read")

    def persistent_load(self, pid):
        return None


def plain(v):
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items() if not str(k).endswith("state_dict") and str(k) != "predictions"}
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="denali")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    spots = D.places(os.path.join(args.repo, "assets", "tag1_positions.json"))
    res = {"files": {}}
    for path in sorted(Path(args.repo, "benchmark").rglob("*.pth")):
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        res["files"][path.relative_to(args.repo).as_posix()] = plain(Reader(z.open(name)).load())
    info = res["files"]["benchmark/generalization/split_checkpoints/splits_loc_by_location.pth"]["split_info"]
    for side in ("train", "test"):
        res[side + "_places"] = sorted(k for k, v in spots.items() if list(v) in info[side + "_locations"])
    res["test_objects"] = res["files"]["benchmark/generalization/split_checkpoints/splits_loc_by_object.pth"]["split_info"]["test_objects"]
    path = os.path.join(args.out, "theirs.json")
    json.dump(res, open(path, "w"), indent=1)
    print(len(res["files"]), "checkpoints read,", len(res["train_places"]), "places to learn from,", len(res["test_places"]), "held out")
    print("wrote", path)


if __name__ == "__main__":
    main()
