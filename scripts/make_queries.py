#!/usr/bin/env python3
"""Draw queries from a dataset and write the input files of the twann tool, as in Sec. 5.1 of the paper.

Each query is a random object of the dataset, which is removed from the base. Its time depends on the workload:

  as-now     the newest timestamp of the base         (run twann with the default --side past)
  as-past    uniform over the time span of the base   (run twann with --side past)
  prox-rand  uniform over the time span of the base   (run twann with --side both)

The timestamps are counted from the first object and divided by --unit, and written as float32. The default of
250 queries gives the 50 warm-up and 200 test queries of the paper (run twann with --warmup 50).

Writes, in --out:
  base.fvecs, base.ts     the objects that are not queries, in their original order
  base.ids                int32: for each base row, its row in the input (twann reports base rows)
  query.fvecs, query.ts   the queries, in random order
  query.ids               int32: for each query, its row in the input

Example (timestamps in seconds, written in hours):
  python3 scripts/make_queries.py --base raw/base.fvecs --base-ts raw/base.ts --ts-dtype float64 \\
      --unit 3600 --workload prox-rand --out prox-rand
"""
import argparse
import os
import sys

import numpy as np


def open_fvecs(path):
    raw = np.memmap(path, dtype=np.int32, mode="r")
    if raw.size == 0:
        sys.exit(f"{path} is empty")
    dim = int(raw[0])
    if dim <= 0 or raw.size % (dim + 1) != 0:
        sys.exit(f"{path} is not a valid .fvecs file")
    rows = raw.reshape(-1, dim + 1)
    if np.any(rows[:, 0] != dim):
        sys.exit(f"{path} mixes dimensions")
    return rows, dim


def write_rows(path, rows, which, normalize, chunk=100_000):
    """Writes the rows `which` of `rows` (int32, the dimension in column 0, then the float32 values)."""
    with open(path, "wb") as f:
        for s in range(0, len(which), chunk):
            block = np.array(rows[which[s:s + chunk]])
            if normalize:
                v = block[:, 1:].view(np.float32)
                norms = np.linalg.norm(v, axis=1, keepdims=True)
                v /= np.where(norms > 0, norms, 1)
            block.tofile(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help=".fvecs file of all objects")
    ap.add_argument("--base-ts", required=True, help="one timestamp per object, in the same order")
    ap.add_argument("--ts-dtype", choices=["float32", "float64", "int64"], default="float32",
                    help="type of the values in --base-ts (default: float32)")
    ap.add_argument("--unit", type=float, default=1.0,
                    help="divide the timestamps by this, e.g. 3600 to turn seconds into hours (default: 1)")
    ap.add_argument("--max-time", type=float,
                    help="keep only the objects up to this time, after --unit, counted from the first object")
    ap.add_argument("--workload", choices=["as-now", "as-past", "prox-rand"], required=True)
    ap.add_argument("--queries", type=int, default=250, help="number of queries (default: 250)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalize", action="store_true", help="scale every vector to unit length")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()

    rows, dim = open_fvecs(a.base)
    n = len(rows)
    t = np.fromfile(a.base_ts, dtype=a.ts_dtype)
    if len(t) != n:
        sys.exit(f"{a.base_ts} has {len(t)} timestamps, expected {n}")
    if a.unit <= 0:
        sys.exit("--unit must be positive")
    t = (t.astype(np.float64) - t.min()) / a.unit

    kept = np.arange(n) if a.max_time is None else np.flatnonzero(t <= a.max_time)
    if not 0 < a.queries < len(kept):
        sys.exit(f"--queries must be positive and less than the {len(kept)} objects")
    rng = np.random.default_rng(a.seed)
    query = rng.choice(kept, size=a.queries, replace=False)
    base = np.setdiff1d(kept, query)

    base_ts = t[base].astype(np.float32)
    first, last = float(base_ts.min()), float(base_ts.max())
    if a.workload == "as-now":
        query_ts = np.full(a.queries, last, dtype=np.float32)
    else:
        query_ts = rng.uniform(first, last, a.queries).astype(np.float32)

    os.makedirs(a.out, exist_ok=True)
    write_rows(os.path.join(a.out, "base.fvecs"), rows, base, a.normalize)
    write_rows(os.path.join(a.out, "query.fvecs"), rows, query, a.normalize)
    base_ts.tofile(os.path.join(a.out, "base.ts"))
    query_ts.tofile(os.path.join(a.out, "query.ts"))
    base.astype(np.int32).tofile(os.path.join(a.out, "base.ids"))
    query.astype(np.int32).tofile(os.path.join(a.out, "query.ids"))

    print(f"{len(base)} base objects of dimension {dim} and {a.queries} {a.workload} queries in {a.out}")
    print(f"time span {first:g} to {last:g}; float32 resolution at the end: {np.spacing(np.float32(last)):g}")
    side = " --side both" if a.workload == "prox-rand" else ""
    print(f"run: twann --base {a.out}/base.fvecs --base-ts {a.out}/base.ts --query {a.out}/query.fvecs "
          f"--query-ts {a.out}/query.ts{side} --warmup 50 --h0 <h0> --recall 1")


if __name__ == "__main__":
    main()
