"""
The subset parquets store absolute frame paths under one root (see README, "Frames").
Point them at your own copy of the frames:

  python rewrite_frame_root.py <new_root> [--old_root /mnt/lustre/work/kuehne/kqr828/data/EduVideo]

Rewrites data/ttavid_v3/parquet/*.parquet in place (only the path prefix changes).
"""
import argparse
import glob
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("new_root")
ap.add_argument("--old_root", default="/mnt/lustre/work/kuehne/kqr828/data/EduVideo")
args = ap.parse_args()
old, new = args.old_root.rstrip("/"), os.path.abspath(args.new_root).rstrip("/")
here = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(here, "data/ttavid_v3/parquet/*.parquet"))):
    df = pd.read_parquet(f)
    n = 0
    def fix(images):
        global n
        out = []
        for x in images:
            p = x["image"]
            if p.startswith(old + "/"):
                p, n = new + p[len(old):], n + 1
            out.append({"image": p})
        return out
    df["images"] = df["images"].apply(fix)
    df.to_parquet(f)
    print(f"{os.path.basename(f)}: {n} paths rewritten")
