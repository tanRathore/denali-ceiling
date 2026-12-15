import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TEXT = (".json", ".txt", ".csv", ".md", ".yaml", ".yml")
PART = 64 << 20


def ask(url, a, b):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "denali-ceiling"}), timeout=300)


def again(job, what):
    for wait in (2, 10, 40, 120, 300, None):
        try:
            return job()
        except Exception as e:
            if wait is None:
                raise
            print(what, "failed, trying again:", e, flush=True)
            time.sleep(wait)


def part(url, store, i, size):
    path, a, b = os.path.join(store, f"part-{i:05d}"), i * PART, min((i + 1) * PART, size)
    if os.path.exists(path) and os.path.getsize(path) == b - a:
        return b - a

    def job():
        with ask(url, a, b) as r, open(path + ".tmp", "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if os.path.getsize(path + ".tmp") != b - a:
            raise IOError("short answer")
        os.replace(path + ".tmp", path)
        return b - a

    return again(job, f"part {i}")


class Parts:
    def __init__(self, store, count):
        self.paths, self.f, self.sha = [os.path.join(store, f"part-{i:05d}") for i in range(count)], None, hashlib.sha256()

    def read(self, n):
        out = b""
        while len(out) < n and (self.f or self.paths):
            self.f = self.f or open(self.paths.pop(0), "rb")
            got = self.f.read(n - len(out))
            if not got:
                self.f.close()
                self.f = None
            out += got
        self.sha.update(out)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--most", type=float, default=20)
    args = ap.parse_args()
    listing = os.path.join(args.out, "data", "listing.json")
    if os.path.exists(listing) and json.load(open(listing))["sha256"] == args.sha256:
        print("already fetched and checked")
        return
    os.makedirs(os.path.dirname(listing), exist_ok=True)
    os.makedirs(args.store, exist_ok=True)

    def total():
        with ask(args.url, 0, 1) as r:
            return int(r.headers["Content-Range"].rsplit("/", 1)[1])

    size = again(total, "asking for the size")
    count = -(-size // PART)
    print(f"archive of {size / 1e9:.1f} GB in {count} parts", flush=True)
    done, said, start = 0, 0, time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        for n in pool.map(lambda i: part(args.url, args.store, i, size), range(count)):
            done += n
            if done - said >= 2e9:
                said = done
                print(f"{done / 1e9:.0f} of {size / 1e9:.0f} GB here, {(time.time() - start) / 60:.0f} min", flush=True)

    stream, kinds, folders, kept = Parts(args.store, count), {}, set(), [0, 0]
    tar = tarfile.open(fileobj=stream, mode="r|gz", bufsize=1 << 20)
    for m in tar:
        tar.members = []
        parts = [p for p in m.name.split("/") if p not in ("", ".")]
        if ".." in parts:
            continue
        folders.update(p for p in parts if p.endswith("_NLOSdata"))
        kind = "/".join("<scene>" if p.endswith("_NLOSdata") else re.sub(r"\d+", "<n>", p) for p in parts)
        row = kinds.setdefault(kind, [0, 0])
        row[0], row[1] = row[0] + 1, row[1] + m.size
        if m.isfile() and ("spad_histogram" in parts or (m.size < 1 << 20 and m.name.endswith(TEXT))):
            path = os.path.join(args.out, *parts)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(tar.extractfile(m).read())
            kept[0], kept[1] = kept[0] + 1, kept[1] + m.size
            if kept[1] > args.most * 1e9:
                raise SystemExit(f"kept more than {args.most} GB, stopping")
            if kept[0] % 5000 == 0:
                print(kept[0], "files unpacked", flush=True)
    while stream.read(1 << 20):
        pass
    ok = stream.sha.hexdigest() == args.sha256
    print("sha256", stream.sha.hexdigest(), "matches" if ok else "DOES NOT MATCH")
    if not ok:
        raise SystemExit("the archive is not the one the checksum was given for")
    json.dump({"sha256": args.sha256, "bytes": size, "kept": kept, "folders": sorted(folders), "kinds": kinds}, open(listing, "w"), indent=1)
    print("kept", kept[0], "files,", round(kept[1] / 1e9, 2), "GB, wrote", listing)


if __name__ == "__main__":
    main()
