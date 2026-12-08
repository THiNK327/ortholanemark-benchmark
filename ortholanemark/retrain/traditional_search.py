"""Traditional-method validation search (bounded grid of the paper's Supplement, Parameter
search), re-runnable on any validation split. Same grids, candidate order and tie rule as the
v1.0.0 search, with the data paths and split name as parameters.

Scoring: validation GRA from the final evaluation pipeline
(`metrics.per_image_boundary_errors_full(...)['gated_region_accuracy']`, presence = the
method's own decision). The published search computed gate x `operational_region_iou`; both are
computed here for every image and must be equal (asserted), which confirms the published search
already scored with the final pipeline.

  python -m ortholanemark.retrain.traditional_search --method canny_hough \
      --manifest <train+val manifest> --out <out>/traditional [--split val] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ortholanemark.literature import build_method
from ortholanemark.evaluation.metrics import operational_region_iou, per_image_boundary_errors_full
from ortholanemark.retrain.selection import _gt

GRIDS = {  # published grids (bounded_classical_validation.prepare)
    'canny_hough': dict(hough_threshold=[30, 60, 120], max_angle_from_vertical_deg=[15, 25],
                        min_total_length_px=[80, 400, 1600]),
    'lsd': dict(max_angle_from_vertical_deg=[15, 25, 35], min_segment_length_px=[15, 30, 60],
                min_total_length_px=[80, 400, 1600]),
    'steger_ridge': dict(sigmas=[[1, 2, 4], [2, 4, 6, 8], [4, 6, 8, 12]],
                         response_threshold_percentile=[95, 97, 99]),
}
DEFAULTS = {
    'canny_hough': dict(hough_threshold=60, max_angle_from_vertical_deg=25, min_total_length_px=80),
    'lsd': dict(max_angle_from_vertical_deg=25, min_segment_length_px=30, min_total_length_px=80),
    'steger_ridge': dict(sigmas=[2, 4, 6, 8], response_threshold_percentile=97),
}


def candidates(name):
    grid = GRIDS[name]
    cs = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    cs.sort(key=lambda c: (c != DEFAULTS[name], json.dumps(c, sort_keys=True)))
    return cs


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method', required=True, choices=sorted(GRIDS))
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--split', default='val')
    ap.add_argument('--limit', type=int, default=None, help='dry run: first N images only')
    a = ap.parse_args()
    cv2.setNumThreads(1)
    man_bytes = Path(a.manifest).read_bytes()
    entries = json.loads(man_bytes)['splits'][a.split][:a.limit]
    plan_path = a.out / 'search_plan.json'
    plan = dict(selection_split=a.split, selection_metric='mean GRA (final pipeline)',
                manifest_sha256=hashlib.sha256(man_bytes).hexdigest(), n_images=len(entries),
                grids=GRIDS, defaults=DEFAULTS, candidates={m: candidates(m) for m in GRIDS})
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        assert old['manifest_sha256'] == plan['manifest_sha256'] and old['n_images'] == plan['n_images'], \
            'search plan exists for different data; use a new --out'
    else:
        save(plan_path, plan)
    d = a.out / a.method
    imgs = [(e, cv2.imread(e['image_path'], cv2.IMREAD_GRAYSCALE)) for e in entries]
    for e, im in imgs:
        if im is None:
            raise FileNotFoundError(e['image_path'])
    gts = [_gt(e['clean_gt_path']) for e, _ in imgs]
    native_lsd = cv2.createLineSegmentDetector() if a.method == 'lsd' else None
    cache = {}

    class CachedLSD:  # as published: LSD's raw segments do not depend on the searched arguments
        def detect(self, image):
            key = (image.shape, hashlib.sha256(image.tobytes()).digest())
            if key not in cache:
                cache[key] = native_lsd.detect(image)
            return cache[key]

    results = []
    for idx, config in enumerate(candidates(a.method)):
        out = d / f'validation_{idx:02d}.json'
        if out.exists():
            r = json.loads(out.read_text()); assert r['parameters'] == config
        else:
            m = build_method(a.method, **config)
            if a.method == 'lsd':
                m.detector = CachedLSD()
            scores, t0 = [], time.perf_counter()
            for (e, im), (gl, gr) in zip(imgs, gts):
                cv2.setRNGSeed(0)
                p = m.predict_image(im)
                eL, eR = bool(p['pred_exists_L']), bool(p['pred_exists_R'])
                H, W = im.shape
                g = per_image_boundary_errors_full(p['pred_x_L'], eL, p['pred_x_R'], eR, gl, gr, H, W)['gated_region_accuracy']
                gate = (eL == gl.has_marking) and (eR == gr.has_marking)
                old = operational_region_iou(p['pred_x_L'], eL, p['pred_x_R'], eR, gl, gr, H, W) if gate else 0.0
                assert abs(g - old) < 1e-12, (e['stem'], g, old)
                scores.append(g)
            r = dict(candidate=idx, parameters=config, n_images=len(scores), validation_gra=float(np.mean(scores)),
                     per_image_gra=scores, elapsed_seconds=time.perf_counter() - t0,
                     scoring='final pipeline GRA; equal to published gate x operational_region_iou for every image')
            save(out, r)
        results.append(r)
        print(a.method, idx + 1, '/', len(candidates(a.method)), 'GRA', round(r['validation_gra'], 6), flush=True)
    winner = max(results, key=lambda r: r['validation_gra'])          # first maximum = tie rule
    save(d / 'selected_configuration.json', dict(
        method=a.method, selected_parameters=winner['parameters'], selected_candidate=winner['candidate'],
        selection_split=a.split, n_candidates=len(results),
        plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest()))
    print('SELECTED', a.method, winner['parameters'], round(winner['validation_gra'], 6), flush=True)


if __name__ == '__main__':
    main()
