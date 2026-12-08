"""Selection-sensitivity ranks, from the locked evaluation (rules A and B).

Per test set (seen, unseen): the rank of each of the nine methods by mean test GRA over seeds
under rule B (joint selection of epoch and presence threshold, the selection of the paper) and
under rule A (training-time presence rules). Traditional methods have one locked
configuration, the same under both rules. Writes sensitivity.json and sensitivity.md.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LABEL = {"unet_seg": "U-Net", "scnn": "SCNN", "ufldv2": "UFLDv2", "laneatt": "LaneATT", "clrnet": "CLRNet",
         "polylanenet": "PolyLaneNet", "canny_hough": "Canny–Hough", "lsd": "LSD", "steger_ridge": "Steger ridge"}
SET_LABEL = {"test_seen": "Seen-route test set", "test_unseen": "Unseen-route test set"}
RANK_KEY = {"B": "rank_joint_selection", "A": "rank_training_time_presence_rules"}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["test_seen", "test_unseen"])
    a = ap.parse_args()
    lock = load(a.lock)
    out = {}
    md = []
    for s in a.sets:
        gra = defaultdict(lambda: defaultdict(list))
        for run in lock["learning"]:
            for rule in ("A", "B"):
                rep = load(a.eval / rule / run["name"] / s / "report_tuned.json")
                gra[run["method"]][rule].append(rep["region"]["gated_region_accuracy"])
        for name in lock.get("traditional", {}):
            rep = load(a.eval / "traditional" / name / s / "report_tuned.json")
            for rule in ("A", "B"):
                gra[name][rule].append(rep["region"]["gated_region_accuracy"])
        tab = {m: {} for m in gra}
        for rule, key in RANK_KEY.items():
            order = sorted(gra, key=lambda m: -float(np.mean(gra[m][rule])))
            for i, m in enumerate(order, 1):
                tab[m][key] = i
        out[s] = tab
        md.append(f"## {SET_LABEL.get(s, s)}\n\n| Method | Rank, joint selection | Rank, training-time presence rules |\n|---|---|---|")
        for m in sorted(tab, key=lambda m: tab[m]["rank_joint_selection"]):
            t = tab[m]
            md.append(f"| {LABEL.get(m, m)} | {t['rank_joint_selection']} | {t['rank_training_time_presence_rules']} |")
        md.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "sensitivity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (a.out / "sensitivity.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
