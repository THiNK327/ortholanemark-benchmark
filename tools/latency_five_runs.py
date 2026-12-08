"""Combine five latency runs into the reported values (Table 5 of the paper).

Each run folder holds the latency.json written by `python -m ortholanemark.retrain.latency`. Per method, the
per-run value is the median of the timed calls on one image (learning methods, `median_ms`) or the mean over
the test images (traditional methods, `mean_ms`); the reported value is the median over the five runs, with
the minimum and maximum over the runs, rounded to 0.1 ms.

  python tools/latency_five_runs.py --runs run1 run2 run3 run4 run5 --out work/latency_final.csv
  python tools/latency_five_runs.py --runs r1 ... r5 --replace steger_ridge s1 s2 s3 s4 s5 --out ...

`--replace METHOD DIR1..DIR5` takes that method from five other runs (for example, after a correction of one
method that left the other methods unchanged).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

NAMES = {"laneatt": "LaneATT", "unet_seg": "U-Net", "scnn": "SCNN", "ufldv2": "UFLDv2", "clrnet": "CLRNet",
         "polylanenet": "PolyLaneNet", "canny_hough": "Canny–Hough", "lsd": "LSD", "steger_ridge": "Steger ridge"}


def load(d):
    return json.loads((Path(d) / "latency.json").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs=5, required=True, metavar="DIR")
    ap.add_argument("--replace", nargs=6, action="append", default=[], metavar="ARG",
                    help="METHOD DIR1 DIR2 DIR3 DIR4 DIR5")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = [load(d) for d in a.runs]
    repl = {r[0]: [load(d) for d in r[1:]] for r in a.replace}
    rows = []
    for group, key in (("learning", "median_ms"), ("traditional", "mean_ms")):
        for m in runs[0][group]:
            src = repl.get(m, runs)
            v = [r[group][m][key] for r in src]
            if group == "learning":
                ck = {r[group][m]["checkpoint"] for r in src}
                assert len(ck) == 1, f"{m}: the five runs timed different checkpoints"
                what = "median of 100 timed calls on one image, per run"
            else:
                n = {r[group][m]["n_images"] for r in src}
                assert len(n) == 1, f"{m}: the five runs timed different image sets"
                what = f"mean over {n.pop()} test_seen images, per run"
            rows.append({"method": NAMES.get(m, m), "value_ms": round(float(np.median(v)), 1),
                         "min_ms": round(min(v), 1), "max_ms": round(max(v), 1),
                         "value_is": what + "; median over 5 runs"})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['method']:14s} {r['value_ms']:7.1f} ms  (min {r['min_ms']:.1f}, max {r['max_ms']:.1f})")


if __name__ == "__main__":
    main()
