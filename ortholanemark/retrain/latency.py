"""Latency and model size, run after the selection lock.

Learning methods (`scripts/benchmark_latency_all.py` procedure): the method adapter's
`predict_image` (preprocess + forward + decoding + fitting, image already loaded) on one fixed
image, `--warmup` warm-up calls then `--reps` timed calls with `torch.cuda.synchronize()`
before and after each; median and 95th percentile in ms. Weights: the seed-0 checkpoint of each
learning method under `--rule` (B = epoch and threshold selected jointly, the checkpoints of the
paper; A = training-time selection). Latency is not independent of the weights: for LaneATT and
CLRNet the decoding and NMS run in Python and their work grows with the number of proposals
above the confidence threshold, which depends on the trained weights and the image. The fixed
image is the first image of `--image-split` in manifest order; the released split order differs
from the order used for the paper, so the fixed image can differ. The paper reports, for every
method, the median over five runs of this module (tools/latency_five_runs.py).
Traditional methods (single-thread CPU mean over the test set after three warm-ups):
OpenCV threads = 1, `--warmup-trad` warm-up calls on the first image, then the mean over all
images of `--image-split`, excluding image loading. Parameters: the locked configurations.
Model size: parameter count and checkpoint size. Every harness setting is written to the output.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ortholanemark.literature import build_method
from ortholanemark.scripts.benchmark_latency_all import time_method


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, required=True,
                    help="folder that holds the training runs (lock checkpoint paths are relative to it)")
    ap.add_argument("--rule", choices=["A", "B"], default="B")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-split", default="test_seen")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--warmup-trad", type=int, default=3)
    a = ap.parse_args()
    lock = json.loads(a.lock.read_text())
    entries = json.load(open(a.manifest, encoding="utf-8"))["splits"][a.image_split]
    img = cv2.imread(entries[0]["image_path"], cv2.IMREAD_GRAYSCALE)
    cuda = torch.cuda.is_available()
    res = {"settings": {"reps": a.reps, "warmup": a.warmup, "warmup_traditional": a.warmup_trad,
                        "image_split": a.image_split, "fixed_image": entries[0]["stem"], "cuda_synchronize": cuda,
                        "gpu": torch.cuda.get_device_name(0) if cuda else None, "torch": torch.__version__,
                        "cuda": torch.version.cuda, "python": platform.python_version(), "opencv": cv2.__version__,
                        "cpu": platform.processor(), "opencv_threads_traditional": 1},
           "learning": {}, "traditional": {}}
    seen = set()
    for run in lock["learning"]:
        m = run["method"]
        if m in seen or run["seed"] != 0:
            continue
        seen.add(m)
        rel = run[f"rule_{a.rule}"]["checkpoint"]
        ck = str(rel if Path(rel).is_absolute() else a.runs_root / rel)
        meth = build_method(m, ckpt_path=ck)
        meth.predict_image(img)
        med, p95 = time_method(lambda: meth.predict_image(img), a.reps, a.warmup, cuda)
        n_params = sum(p.numel() for p in meth._model.parameters())
        res["learning"][m] = {"median_ms": med, "p95_ms": p95, "params": int(n_params),
                              "checkpoint": f"{run['name']}/{Path(ck).name}", "rule": a.rule,
                              "checkpoint_bytes": os.path.getsize(ck)}
        print(m, round(med, 2), round(p95, 2), n_params, flush=True)
        del meth; torch.cuda.empty_cache()
    cv2.setNumThreads(1)
    imgs = [cv2.imread(e["image_path"], cv2.IMREAD_GRAYSCALE) for e in entries]
    for name, sel in lock.get("traditional", {}).items():
        meth = build_method(name, **sel["selected_parameters"])
        for _ in range(a.warmup_trad):
            cv2.setRNGSeed(0); meth.predict_image(imgs[0])
        ts = []
        for im in imgs:
            cv2.setRNGSeed(0)
            t0 = time.perf_counter(); meth.predict_image(im); ts.append((time.perf_counter() - t0) * 1000)
        res["traditional"][name] = {"mean_ms": float(np.mean(ts)), "n_images": len(ts)}
        print(name, round(float(np.mean(ts)), 2), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "latency.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
