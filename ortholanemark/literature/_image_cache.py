"""In-memory cache of decoded images, for training and the per-epoch validation only.

On only when the environment variable OLM_IMAGE_CACHE is "1" (it was set for the training runs
of the paper); otherwise, and in every evaluation step, images are read exactly as released.

Each image is decoded once, with the caller's own `cv2.imread(path, flags)` call, and kept.
Every caller gets a copy (`ndarray.copy()`: same values, dtype, shape and C layout), so no
augmentation can change the stored array. A file that cannot be read is not cached: it stays an
error on every call, as before.
"""
from __future__ import annotations

import os

import cv2

_CACHE: dict = {}
_BYTES = 0


def enabled() -> bool:
    return os.environ.get("OLM_IMAGE_CACHE", "0") == "1"


def imread(path, flags=cv2.IMREAD_COLOR):
    global _BYTES
    if not enabled():
        return cv2.imread(path, flags)
    key = (str(path), int(flags))
    arr = _CACHE.get(key)
    if arr is None:
        arr = cv2.imread(path, flags)
        if arr is None:
            return None
        _CACHE[key] = arr
        _BYTES += arr.nbytes
    return arr.copy()


def stats() -> dict:
    return {"enabled": enabled(), "images": len(_CACHE), "mb": round(_BYTES / 1e6, 1)}
