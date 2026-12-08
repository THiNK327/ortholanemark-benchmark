"""Joint checkpoint + threshold selection under the final pipeline (rule B, the selection of the paper).

`compute_val_all` replaces `_val_strict_iou.compute_val_strict_iou` in the six
training scripts. It runs ONE batched validation inference pass through the method's
final full-height decoder (`predict_batch_with_model`, the path that produces
`raw_val.npz`) and returns:

  - exactly the keys of `compute_val_strict_iou` (val_strict_iou, val_op_iou,
    val_gra, n_images, n_with_strict), computed with the same calls and the same
    presence rules, so best.pth and best_gra.pth (rule A, the training-time presence rules) are selected
    as before;
  - the final-pipeline threshold sweep (rule B): GRA at each of the 51 thresholds
    0, 0.02, ..., 1 with presence := confidence >= tau, the maximum V(e) and its
    threshold (lowest maximizing threshold, as in `scripts/reselect_eval.py`);
    when all confidences are binary the threshold is 0.5, as in reselect_eval;
  - the raw outputs in the `raw_val.npz` layout.

Changing the threshold only switches each side between its predicted boundary and
the image edge, so each image is scored once for each of the four presence
combinations (left on/off x right on/off) and the sweep is a lookup.

`JointSelector` keeps `best_final.pth` (first epoch maximizing V(e), with its
threshold), writes per-epoch weights (weights only) and raw validation outputs,
stores its own state and the DataLoader shuffle generator in the checkpoint for
resume, and writes a progress file when OLM_STATUS_FILE is set.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

import cv2
from ortholanemark.literature import _image_cache
import numpy as np
import torch

from ortholanemark.data.lane_gt import LaneGeometricTruth
from ortholanemark.evaluation.metrics import per_image_boundary_errors_full
from ortholanemark.literature._train_helpers import atomic_save, atomic_json
from ortholanemark.literature._val_strict_iou import _load_val_entries, _selection_presence

TAUS = np.linspace(0.0, 1.0, 51)


def _gt(path):
    with open(path, 'r', encoding='utf-8') as f:
        d = json.load(f)
    gL = LaneGeometricTruth.from_clean_gt_dict(d['left_lane'])
    gR = LaneGeometricTruth.from_clean_gt_dict(d['right_lane'])
    z = LaneGeometricTruth(False, np.zeros(1), 0, None, [])
    return (gL or z), (gR or z)


def sweep(cL, cR, gra4):
    """gra4[i, eL, eR] -> (curve over TAUS, best tau, best GRA). Lowest maximizing tau;
    binary confidences -> tau 0.5 (reselect_eval rule)."""
    cL = np.asarray(cL, float); cR = np.asarray(cR, float)
    idx = np.arange(len(cL))
    curve = np.array([gra4[idx, (cL >= t).astype(int), (cR >= t).astype(int)].mean() if len(cL) else 0.0
                      for t in TAUS])
    confs = np.concatenate([cL, cR])
    if confs.size and len(np.unique(confs)) <= 2:
        t = 0.5
        g = float(gra4[idx, (cL >= t).astype(int), (cR >= t).astype(int)].mean())
        return curve, t, g
    k = int(np.argmax(curve))          # first index of the maximum = lowest threshold
    return curve, float(TAUS[k]), float(curve[k])


def compute_val_all(model, manifest_path: str, predict_batch_fn: Callable,
                    predict_kwargs: dict | None = None, batch_size: int = 8,
                    presence_rule: str = 'confidence', split: str = 'val') -> dict:
    entries = (_load_val_entries(manifest_path) if split == 'val' else
               list(json.load(open(manifest_path, encoding='utf-8'))['splits'].get(split, [])))
    predict_kwargs = predict_kwargs or {}
    strict_vals, op_vals, gra_vals = [], [], []
    raw = {k: [] for k in ('stems', 'projects', 'xL', 'xR', 'cL', 'cR', 'nativeL', 'nativeR',
                           'heights', 'widths')}
    gra4 = []
    for start in range(0, len(entries), batch_size):
        batch = entries[start:start + batch_size]
        imgs, gts, sizes, metas = [], [], [], []
        for e in batch:
            img = _image_cache.imread(e['image_path'], cv2.IMREAD_GRAYSCALE)  # image cache (off unless OLM_IMAGE_CACHE=1)
            if img is None:
                raise FileNotFoundError(e['image_path'])   # the run can be resumed
            imgs.append(img); gts.append(_gt(e['clean_gt_path'])); sizes.append(img.shape[:2])
            metas.append(e)
        results = predict_batch_fn(model, imgs, **predict_kwargs)
        for (H, W), (gL, gR), out, e in zip(sizes, gts, results, metas):
            recs = {}
            for eL in (False, True):
                for eR in (False, True):
                    recs[(eL, eR)] = per_image_boundary_errors_full(
                        pred_xs_L=out['pred_x_L'], pred_exists_L=eL,
                        pred_xs_R=out['pred_x_R'], pred_exists_R=eR,
                        gt_L=gL, gt_R=gR, H=H, W=W)
            nat = (bool(out['pred_exists_L']), bool(out['pred_exists_R']))
            rec = recs[nat]                                        # = released first pass
            s, o = rec.get('strict_operational_iou'), rec.get('operational_iou')
            if s is not None and np.isfinite(s):
                strict_vals.append(s)
            if o is not None and np.isfinite(o):
                op_vals.append(o)
            g = recs[_selection_presence(out, presence_rule)].get('gated_region_accuracy')  # rule A
            if g is not None and np.isfinite(g):
                gra_vals.append(g)
            gra4.append([[recs[(a, b)]['gated_region_accuracy'] for b in (False, True)] for a in (False, True)])
            raw['stems'].append(e.get('stem', '')); raw['projects'].append(e.get('project', ''))
            raw['xL'].append(np.asarray(out['pred_x_L'], np.float64)); raw['xR'].append(np.asarray(out['pred_x_R'], np.float64))
            raw['cL'].append(float(out.get('pred_conf_L', float(out['pred_exists_L']))))
            raw['cR'].append(float(out.get('pred_conf_R', float(out['pred_exists_R']))))
            raw['nativeL'].append(nat[0]); raw['nativeR'].append(nat[1])
            raw['heights'].append(H); raw['widths'].append(W)
    gra4 = np.asarray(gra4, np.float64)
    curve, tau, vmax = sweep(raw['cL'], raw['cR'], gra4) if len(gra4) else (np.zeros(len(TAUS)), 0.5, 0.0)
    rawnp = {k: np.asarray(v) for k, v in raw.items()}
    for k in ('xL', 'xR'):
        rawnp[k] = np.stack(raw[k]) if raw[k] else np.zeros((0, 0))
    rawnp['gra4'] = gra4
    return {
        'val_strict_iou': float(np.mean(strict_vals)) if strict_vals else 0.0,
        'val_op_iou': float(np.mean(op_vals)) if op_vals else 0.0,
        'val_gra': float(np.mean(gra_vals)) if gra_vals else 0.0,
        'n_images': len(entries),
        'n_with_strict': len(strict_vals),
        'val_gra_final_max': vmax,
        'tau_final': tau,
        'gra_curve': curve.tolist(),
        'raw': rawnp,
    }


def _atomic_npz(path: Path, arrays: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class JointSelector:
    """Rule B bookkeeping inside a training script.

    js = JointSelector(save_dir, loader_generator)
    js.load(resume_ckpt)                 # after the released resume block
    rec.update(js.history_fields(v))     # before history.append
    js.update(ep, ckpt, v, model)        # after the released best_* bookkeeping, before last.pth
    """

    def __init__(self, save_dir, loader_generator=None, epochs: int | None = None):
        self.dir = Path(save_dir)
        self.gen = loader_generator
        self.epochs = epochs
        self.best = -1.0
        self.best_epoch = None
        self.best_tau = None
        self.best_a = -1.0          # rule A best so far (mirrors train.py's best_val_gra)
        self.t0 = time.time()
        print(f'image cache: {"on" if _image_cache.enabled() else "off"} '
              f'(OLM_IMAGE_CACHE={os.environ.get("OLM_IMAGE_CACHE", "unset")})', flush=True)

    def load(self, ckpt):
        if not ckpt:
            return
        self.best_a = float(ckpt.get('best_val_gra', -1.0))
        st = ckpt.get('joint_selector') or {}
        self.best = float(st.get('best', -1.0))
        self.best_epoch = st.get('best_epoch')
        self.best_tau = st.get('best_tau')
        if self.gen is not None and ckpt.get('loader_generator') is not None:
            self.gen.set_state(ckpt['loader_generator'])

    @staticmethod
    def history_fields(v):
        return {'val_gra_final_max': v['val_gra_final_max'], 'tau_final': v['tau_final']}

    def update(self, ep, ckpt, v, model):
        ckpt.setdefault('config', {})['image_cache'] = _image_cache.enabled()
        new = v['val_gra_final_max'] > self.best          # first epoch maximizing V(e)
        if new:
            self.best, self.best_epoch, self.best_tau = v['val_gra_final_max'], ep, v['tau_final']
        ckpt['joint_selector'] = {'best': self.best, 'best_epoch': self.best_epoch, 'best_tau': self.best_tau,
                                  'rule': 'first epoch maximizing max_tau val GRA (final pipeline); '
                                          'tau = lowest maximizing on 0:0.02:1'}
        if self.gen is not None:
            ckpt['loader_generator'] = self.gen.get_state()
        ed = self.dir / 'epochs'
        if os.environ.get('OLM_KEEP_EPOCH_WEIGHTS', '1') != '0':   # checks may switch this off; main runs keep it
            atomic_save({'model': model.state_dict(), 'epoch': ep}, ed / f'weights_e{ep:03d}.pth')
        raw = dict(v['raw']); raw['gra_curve'] = np.asarray(v['gra_curve']); raw['taus'] = TAUS
        _atomic_npz(ed / f'raw_val_e{ep:03d}.npz', raw)
        if new:
            bf = dict(ckpt); bf['tau_final'] = self.best_tau; bf['val_gra_final_max'] = self.best
            atomic_save(bf, self.dir / 'best_final.pth')
            print(f'  ** new best final-pipeline val GRA = {self.best:.4f} at tau {self.best_tau:.2f}, '
                  f'best_final.pth updated')
        # Pause-and-resume safety: train.py writes best_gra.pth only AFTER last.pth,
        # and last.pth already carries the new best_val_gra. A stop between the two would leave
        # best_gra.pth one best behind for good. Write it here too, before last.pth; train.py's
        # later save of the same dict is then a repeat with identical content.
        if v['val_gra'] > self.best_a:
            self.best_a = v['val_gra']
            atomic_save(ckpt, self.dir / 'best_gra.pth')
        self._status(ep, ckpt)
        try:                                               # memory of this process (logging only)
            import psutil
            mi = psutil.Process().memory_info()
            print(f'  memory: peak {getattr(mi, "peak_wset", mi.rss) / 1e9:.2f} GB, now {mi.rss / 1e9:.2f} GB; '
                  f'image cache {_image_cache.stats()}', flush=True)
        except Exception:                                  # noqa: BLE001 - logging only
            pass

    def _status(self, ep, ckpt):
        path = os.environ.get('OLM_STATUS_FILE')
        if not path:
            return
        hist = ckpt.get('history') or []
        el = float(hist[-1].get('elapsed_min', 0.0)) if hist else (time.time() - self.t0) / 60
        epochs = self.epochs or int((ckpt.get('config') or {}).get('epochs', 0) or 0)
        per = el / max(ep, 1)
        try:
            atomic_json({'run': os.environ.get('OLM_RUN_NAME', self.dir.name), 'epoch': ep, 'epochs': epochs,
                         'elapsed_min_run': round(el, 1), 'min_per_epoch': round(per, 2),
                         'run_eta_min': round(per * max(epochs - ep, 0), 1),
                         'time': time.strftime('%Y-%m-%d %H:%M:%S')}, Path(path))
        except OSError:
            pass
