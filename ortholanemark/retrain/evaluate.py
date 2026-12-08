"""Evaluate locked selections once per test set.

Reads the selection lock (`lock.py`); refuses to run without it. For every learning run and
rule (A = best_gra.pth + its swept threshold, B = best_final.pth + its joint threshold) and
every traditional method (locked configuration), and for each requested set, writes into
`<out>/<rule>/<run>/<set>/` the per-run layout:

  raw_test.npz          stems, projects, xL, xR (every original row, decoder output: NaN where
                        the fitted curve is outside the image or no curve exists), cL, cR
                        (continuous presence scores, before thresholding), nativeL/R, heights,
                        widths, gra4 (per-image GRA for the four presence combinations)
  predictions_test.npz  xL, xR, existsL/R after the locked threshold, cL, cR, ...
  report_tuned.json     reselect_eval._build_report (per-image presence, IoU, GRA, errors)
  threshold_grid.json   the locked threshold and the validation curve it came from
  wheelpath.json        scripts.wheelpath_diagnostic.assess
  row_cases.npz         case[i, side, row] = 0 predicted absent; 1 predicted present, no
                        fitted curve; 2 predicted present, curve outside the image at that row;
                        3 predicted present, valid coordinate.

`--stand-in-val` evaluates the validation set under the name `val_standin` instead of the test
sets (for testing the pipeline); test lists are not opened in that mode.

Checkpoint paths in the lock are relative to `--runs-root`.

  python -m ortholanemark.retrain.evaluate --lock <out>/selection_lock.json --runs-root <out>/runs
         --manifest <resolved manifest> --out <out>/eval --rules B
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from ortholanemark.literature import build_method
from ortholanemark.retrain.selection import compute_val_all, _gt, TAUS
from ortholanemark.scripts.reselect_eval import _build_report
from ortholanemark.scripts.wheelpath_diagnostic import assess

LEARN_KW = {  # predict kwargs exactly as in each train.py's validation call
    "unet_seg": lambda c: {"input_h": c.get("input_h", 800), "input_w": c.get("input_w", 320)},
    "scnn": lambda c: {"input_h": c.get("input_h", 800), "input_w": c.get("input_w", 320), "num_lanes": c.get("num_lanes", 2)},
    "ufldv2": lambda c: {"input_h": c.get("input_h", 800), "input_w": c.get("input_w", 320), "num_lanes": c.get("num_lanes", 2),
                         "num_cls_row": c.get("num_cls_row", 56), "num_cell_row": c.get("num_cell_row", 100)},
    "laneatt": lambda c: {"img_h": c.get("img_h", 360), "img_w": c.get("img_w", 640), "S": c.get("S", 72),
                          "max_lanes": c.get("max_lanes", 2)},
    "clrnet": lambda c: {},
    "polylanenet": lambda c: {"img_h": c.get("img_h", 360), "img_w": c.get("img_w", 640), "max_lanes": c.get("max_lanes", 2)},
}
PRESENCE_RULE = {"unet_seg": "confidence", "clrnet": "confidence", "scnn": "native", "ufldv2": "native",
                 "laneatt": "native", "polylanenet": "native"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def row_cases(x, exists):
    """(H,) case codes for one side; see module docstring."""
    H = len(x)
    if not exists:
        return np.zeros(H, np.uint8)
    fin = np.isfinite(x)
    if not fin.any():
        return np.ones(H, np.uint8)
    return np.where(fin, 3, 2).astype(np.uint8)


def records_from_raw(raw, entries):
    recs = []
    for i, e in enumerate(entries):
        gL, gR = _gt(e["clean_gt_path"])
        recs.append(dict(xL=raw["xL"][i], xR=raw["xR"][i], cL=float(raw["cL"][i]), cR=float(raw["cR"][i]),
                         gL=gL, gR=gR, H=int(raw["heights"][i]), W=int(raw["widths"][i]), ms=0.0,
                         stem=str(raw["stems"][i]), project=str(raw["projects"][i])))
    return recs


def write_set(out: Path, raw: dict, entries: list, tau: float, ckpt, n_params, val_curve=None, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "raw_test.npz", **raw)
    eL = np.asarray(raw["cL"]) >= tau
    eR = np.asarray(raw["cR"]) >= tau
    pred = {k: raw[k] for k in ("stems", "projects", "xL", "xR", "cL", "cR", "nativeL", "nativeR", "heights", "widths")}
    pred.update(existsL=eL, existsR=eR)
    np.savez(out / "predictions_test.npz", **pred)
    recs = records_from_raw(raw, entries)
    rep = _build_report(recs, tau, out.name, str(ckpt), n_params)
    if extra:
        rep.update(extra)
    (out / "report_tuned.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    (out / "threshold_grid.json").write_text(json.dumps(
        {"thresholds": TAUS.tolist(), "validation_gra": val_curve, "selected": tau}, indent=1), encoding="utf-8")
    wp = assess({"stems": raw["stems"], "projects": raw["projects"], "xL": raw["xL"], "xR": raw["xR"],
                 "existsL": eL, "existsR": eR}, entries)
    (out / "wheelpath.json").write_text(json.dumps(wp, indent=1, default=float), encoding="utf-8")
    cases = np.stack([np.stack([row_cases(raw["xL"][i], eL[i]), row_cases(raw["xR"][i], eR[i])])
                      for i in range(len(entries))]) if len(entries) else np.zeros((0, 2, 0), np.uint8)
    np.savez_compressed(out / "row_cases.npz", stems=raw["stems"], cases=cases,
                        legend=np.array(["0 predicted absent", "1 present, no fitted curve",
                                         "2 present, curve outside image at row", "3 present, valid coordinate"]))
    return rep


def resolve_checkpoint(runs_root, rel):
    """Lock entries are `<run>/<file>` relative to the runs root."""
    p = Path(rel)
    return p if p.is_absolute() else Path(runs_root) / p


def eval_learning(run, rule, sel, manifest, sets, out_root, runs_root, device="cuda"):
    method = run["method"]
    ckpt = str(resolve_checkpoint(runs_root, sel["checkpoint"]))
    assert sha256(ckpt) == sel["sha256"], f"checkpoint changed since the lock: {ckpt}"
    ad = build_method(method, ckpt_path=ckpt)
    ad._lazy_load()
    model = ad._model
    cfg = torch.load(ckpt, map_location="cpu", weights_only=False).get("config", {}) or {}
    fn = importlib.import_module(f"ortholanemark.literature.{method}.train")._val_predict_batch_fn
    n_params = sum(p.numel() for p in model.parameters())
    for s in sets:
        split = "val" if s == "val_standin" else s
        v = compute_val_all(model, manifest, fn, predict_kwargs=LEARN_KW[method](cfg), batch_size=8,
                            presence_rule=PRESENCE_RULE[method], split=split)
        entries = json.load(open(manifest, encoding="utf-8"))["splits"][split]
        rep = write_set(out_root / rule / run["name"] / s, v["raw"], entries, sel["tau"],
                        f"{run['name']}/{Path(ckpt).name}", n_params,
                        sel.get("val_curve"), {"rule": rule, "selected_epoch": sel["epoch"], "run": run["name"]})
        print(f"{rule} {run['name']:22s} {s:12s} GRA={rep['region']['gated_region_accuracy']:.4f} "
              f"n={rep['n_images']}", flush=True)
    del ad, model
    torch.cuda.empty_cache()


def eval_traditional(name, sel, manifest, sets, out_root):
    import cv2
    method = build_method(name, **sel["selected_parameters"])
    for s in sets:
        split = "val" if s == "val_standin" else s
        entries = json.load(open(manifest, encoding="utf-8"))["splits"][split]
        raw = {k: [] for k in ("stems", "projects", "xL", "xR", "cL", "cR", "nativeL", "nativeR", "heights", "widths")}
        for e in entries:
            img = cv2.imread(e["image_path"], cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(e["image_path"])
            cv2.setRNGSeed(0)
            p = method.predict_image(img)
            raw["stems"].append(e["stem"]); raw["projects"].append(e["project"])
            raw["xL"].append(np.asarray(p["pred_x_L"], float)); raw["xR"].append(np.asarray(p["pred_x_R"], float))
            raw["cL"].append(float(p["pred_exists_L"])); raw["cR"].append(float(p["pred_exists_R"]))
            raw["nativeL"].append(bool(p["pred_exists_L"])); raw["nativeR"].append(bool(p["pred_exists_R"]))
            raw["heights"].append(img.shape[0]); raw["widths"].append(img.shape[1])
        raw = {k: (np.stack(v) if k in ("xL", "xR") else np.asarray(v)) for k, v in raw.items()}
        rep = write_set(out_root / "traditional" / name / s, raw, entries, 0.5, None, None, None,
                        {"rule": "locked configuration", "selected_parameters": sel["selected_parameters"]})
        print(f"traditional {name:14s} {s:12s} GRA={rep['region']['gated_region_accuracy']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, required=True,
                    help="folder that holds the training runs (lock checkpoint paths are relative to it)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["test_seen", "test_unseen"])
    ap.add_argument("--stand-in-val", action="store_true")
    ap.add_argument("--rules", nargs="+", default=["A", "B"])
    ap.add_argument("--only", nargs="*", default=None, help="run names / traditional names to evaluate")
    a = ap.parse_args()
    lock = json.loads(a.lock.read_text(encoding="utf-8"))
    sets = ["val_standin"] if a.stand_in_val else a.sets
    for run in lock["learning"]:
        if a.only and run["name"] not in a.only:
            continue
        for rule in a.rules:
            done = a.out / rule / run["name"]
            if all((done / s / "row_cases.npz").exists() for s in sets):   # written last by write_set
                print("exists", rule, run["name"]); continue
            eval_learning(run, rule, run[f"rule_{rule}"], a.manifest, sets, a.out, a.runs_root)
    for name, sel in lock.get("traditional", {}).items():
        if a.only and name not in a.only:
            continue
        if all((a.out / "traditional" / name / s / "row_cases.npz").exists() for s in sets):
            print("exists traditional", name); continue
        eval_traditional(name, sel, a.manifest, sets, a.out)


if __name__ == "__main__":
    main()
