"""Selection lock. Written once, when every main run is
finished; never changed afterwards (an existing lock is only compared, never overwritten).

Per learning run:
  rule A (training-time presence rules): best_gra.pth = epoch maximizing validation GRA under
          the method's training-time presence rule; threshold = final-pipeline sweep of that
          epoch's validation outputs (0:0.02:1; 0.5 if the confidences are binary), as
          scripts/reselect_eval.py tunes it.
  rule B (joint):     best_final.pth = epoch maximizing the swept validation GRA, with
          its threshold. Rule B gives the checkpoints and thresholds of the paper.
  Both with epoch, threshold, validation curve and SHA-256 of the weights.
Per traditional method: the selected configuration from the validation search.
Checkpoint paths are stored relative to --runs-root (`<run>/<file>`).

  python -m ortholanemark.retrain.lock --runs-root <out>/runs --run-list configs/run_list.txt
         --trad-root <out>/traditional --out <out>/selection_lock.json
"""
from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path

import numpy as np
import torch

from ortholanemark.retrain.evaluate import sha256
from ortholanemark.retrain.selection import sweep
from ortholanemark.retrain.runlist import parse_run_list


def run_selection(run_dir: Path, epochs: int) -> dict:
    hist = json.loads((run_dir / "history.json").read_text())["history"]
    if len(hist) < epochs or hist[-1]["epoch"] < epochs:
        raise RuntimeError(f"{run_dir.name}: unfinished ({hist[-1]['epoch'] if hist else 0}/{epochs})")
    a = torch.load(run_dir / "best_gra.pth", map_location="cpu", weights_only=False)
    b = torch.load(run_dir / "best_final.pth", map_location="cpu", weights_only=False)
    ea, eb = int(a["epoch"]), int(b["epoch"])
    # rule A threshold from that epoch's saved validation outputs
    z = np.load(run_dir / "epochs" / f"raw_val_e{ea:03d}.npz", allow_pickle=False)
    curve_a, tau_a, _ = sweep(z["cL"], z["cR"], z["gra4"])
    zb = np.load(run_dir / "epochs" / f"raw_val_e{eb:03d}.npz", allow_pickle=False)
    # consistency: logged selections agree with the per-epoch records
    first_max_a = max(hist, key=lambda r: r["val_gra"])["epoch"]
    first_max_b = max(hist, key=lambda r: r["val_gra_final_max"])["epoch"]
    assert first_max_a == ea, (run_dir.name, "rule A epoch mismatch", first_max_a, ea)
    assert first_max_b == eb, (run_dir.name, "rule B epoch mismatch", first_max_b, eb)
    return {
        "rule_A": {"checkpoint": f"{run_dir.name}/best_gra.pth", "sha256": sha256(run_dir / "best_gra.pth"),
                   "epoch": ea, "tau": tau_a, "val_curve": curve_a.tolist()},
        "rule_B": {"checkpoint": f"{run_dir.name}/best_final.pth", "sha256": sha256(run_dir / "best_final.pth"),
                   "epoch": eb, "tau": float(b["tau_final"]), "val_curve": [float(x) for x in zb["gra_curve"]]},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--run-list", type=Path, required=True)
    ap.add_argument("--trad-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    steps = parse_run_list(a.run_list)
    learning = []
    for s in steps:
        if s["kind"] != "train" or s["optional"]:
            continue
        sel = run_selection(a.runs_root / s["name"], s["epochs"])
        learning.append({"name": s["name"], "method": s["method"], "seed": s["seed"], **sel})
    trad = {}
    for s in steps:
        if s["kind"] == "trad":
            p = a.trad_root / s["name"] / "selected_configuration.json"
            if not p.exists():
                raise RuntimeError(f"traditional search unfinished: {s['name']}")
            trad[s["name"]] = json.loads(p.read_text())
    lock = {"rule_A": "training-time presence rules: best_gra.pth of the training run, presence threshold "
                      "maximizing validation GRA",
            "rule_B": "joint selection (paper): epoch and presence threshold maximizing validation GRA under the "
                      "final conversion pipeline",
            "learning": learning, "traditional": trad,
            "checkpoint_paths": "Relative to the training output folder (<run>/<file>). rule_B best_final.pth is "
                                "distributed as weights/<run>/best_gra.pth in the checkpoint package (same SHA-256)."}
    if a.out.exists():
        old = json.loads(a.out.read_text())
        if old != json.loads(json.dumps(lock)):
            raise SystemExit("selection lock exists and differs; nothing written")
        print("selection lock exists and is identical"); return
    tmp = a.out.with_suffix(".tmp")            # write then rename: a stop cannot leave a partial lock
    tmp.write_text(json.dumps(lock, indent=1), encoding="utf-8")
    os.chmod(tmp, stat.S_IREAD)
    os.replace(tmp, a.out)
    print("selection lock written:", a.out, len(learning), "runs,", len(trad), "traditional")


if __name__ == "__main__":
    main()
