import argparse
import json
import os
import time

import numpy as np
import torch
from torch import nn

import data as D

KINDS = (("average over time, raw counts", "mean", False, False),
         ("average over time", "mean", True, False),
         ("no average", "flat", True, False),
         ("average over time, with a clock", "mean", True, True))
SPLITS = ("at random, the split for location", "places held out")


class Net(nn.Module):
    def __init__(self, pixels, bins, head, clock):
        super().__init__()
        block = lambda a, b, k: nn.Sequential(nn.Conv1d(a, b, k, padding=k // 2, bias=False), nn.BatchNorm1d(b), nn.GELU())
        self.body = nn.Sequential(block(pixels + clock, 128, 5), block(128, 128, 3), block(128, 64, 3))
        self.head = nn.Sequential(nn.Linear(64 * (bins if head == "flat" else 1), 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 2))
        self.flat, self.clock = head == "flat", clock
        self.register_buffer("time", torch.linspace(-1, 1, bins)[None, None])

    def forward(self, x):
        if self.clock:
            x = torch.cat([x, self.time.expand(len(x), -1, -1)], 1)
        x = self.body(x)
        return self.head(x.flatten(1) if self.flat else x.mean(2))


def errors(model, x, y, rows):
    model.eval()
    with torch.no_grad():
        diff = torch.cat([model(x[rows[i:i + 2048]]) for i in range(0, len(rows), 2048)]) - y[rows]
    return {"rmse": float(100 * diff.pow(2).mean().sqrt()), "mae": float(100 * diff.abs().mean())}


def run(x, y, train, test, head, clock, seed, epochs):
    torch.manual_seed(seed)
    order = torch.from_numpy(np.random.default_rng(seed).permutation(train)).to(x.device)
    held, fit = order[:len(order) // 10], order[len(order) // 10:]
    test = torch.from_numpy(test).to(x.device)
    model = Net(x.shape[1], x.shape[2], head, clock).to(x.device)
    optim, loss, history = torch.optim.Adam(model.parameters(), lr=1e-3), nn.MSELoss(reduction="sum"), []
    for epoch in range(epochs):
        model.train()
        for rows in fit[torch.randperm(len(fit), device=x.device)].split(64):
            if len(rows) > 1:
                optim.zero_grad()
                loss(model(x[rows]), y[rows]).backward()
                optim.step()
        history.append({"train": errors(model, x, y, fit)["rmse"], "held_back": errors(model, x, y, held)["rmse"], "test": errors(model, x, y, test)})
    pick = lambda key: min(range(epochs), key=key)
    return {"last": history[-1], "best_held_back_epoch": history[pick(lambda e: history[e]["held_back"])],
            "best_test_epoch": history[pick(lambda e: history[e]["test"]["mae"])], "history": history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="denali-data/data")
    ap.add_argument("--positions", default="denali/assets/tag1_positions.json")
    ap.add_argument("--grid", default="3x3")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("training on", device)
    theirs = json.load(open(os.path.join(args.out, "theirs.json")))
    d = D.load(args.data, args.positions, args.grid)
    raw = torch.from_numpy(d["hist"].reshape(len(d["hist"]), -1, d["hist"].shape[-1])).to(device)
    y = torch.from_numpy(d["xy"].astype(np.float32)).to(device)
    splits = {title: split for title, split, _ in D.splits(d, theirs) if title in SPLITS}
    path = os.path.join(args.out, f"learn_{args.grid}.json")
    res = json.load(open(path)) if os.path.exists(path) else {"epochs": args.epochs, "runs": {}}
    for title in SPLITS:
        train, test = splits[title]
        if args.limit:
            train, test = train[:args.limit], test[:args.limit]
        logs = torch.log1p(raw.clamp(min=0))
        scaled = (logs - logs[train].mean()) / logs[train].std()
        for name, head, scale, clock in KINDS:
            for seed in range(args.seeds):
                key = f"{name} | {title} | seed {seed}"
                if key in res["runs"]:
                    continue
                start = time.time()
                out = run(scaled if scale else raw, y, train, test, head, clock, seed, args.epochs)
                res["runs"][key] = out
                json.dump(res, open(path, "w"), indent=1)
                print(f"{key}: {out['last']['test']['rmse']:.2f} cm at the last epoch, {out['best_held_back_epoch']['test']['rmse']:.2f} at the best held-back epoch, "
                      f"{out['best_test_epoch']['test']['rmse']:.2f} at the best test epoch, train {out['last']['train']:.2f}, {time.time() - start:.0f} s", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()
