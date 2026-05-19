"""
Target tracker for continuous visual lock between VLM calls.
============================================================

A small, dependency-light tracker that runs on every frame and produces a
current bbox for whatever the executor has been asked to track. It bridges
the latency gap between Kimi calls (2-3 s) so the closed-loop control has
fresh perception at 30 FPS instead of stale snapshots.

Why custom instead of cv2.TrackerCSRT/KCF: the venv's opencv-python build
ships without the contrib trackers (no cv2.legacy, no TrackerCSRT_create).
We could install opencv-contrib-python but that's a 100 MB swap and a
potential version regression on a CUDA-paired build. A normalized cross-
correlation tracker with multi-scale search is ~80 lines and handles the
specific failure mode that matters here — *the target grows as the drone
approaches it* — which the standard CSRT/KCF do poorly anyway.

Algorithm:
  acquire(frame, box):
    - cache the bbox patch as a template (resized to a fixed reference size)
    - record last_box = box
  update(frame):
    - search a window around last_box (a few times bigger than the box)
    - try matching the template at 3 scales: 0.85x, 1.0x, 1.15x
    - pick the location+scale with the highest NCC score
    - if best score < MIN_NCC_SCORE: report lost
    - else: update last_box (location and size), slowly blend template

Scale adaptation matters because the drone's distance to a target changes
fast: in 2 s of closing range, a target can grow 30%. A fixed-template
tracker drifts onto a sub-region; multi-scale matching tracks the whole
object.

Public API mirrors what cv2 trackers expose:
  t = TargetTracker()
  t.acquire(frame_bgr, (x, y, w, h))      → bool
  found, (x,y,w,h) = t.update(frame_bgr)
  t.reset()
  t.is_lost                                → bool (>N consecutive losses)
  t.last_box                               → (x,y,w,h) or None
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import cv2
import numpy as np


# Tracker tuning. Conservative defaults; tune via env if needed.
TEMPLATE_REF_SIZE   = int(os.environ.get("TRACKER_TEMPLATE_SIZE", "48"))   # px
SEARCH_MARGIN_RATIO = float(os.environ.get("TRACKER_SEARCH_RATIO", "1.5")) # × bbox dim
# Scales to try each frame for size adaptation. Paired with SCALE_BIAS below.
SCALES              = (0.92, 1.0, 1.08)
# Per-frame penalty applied to off-scale matches. Without this, a 1.08-scale
# match that happens to score 0.001 higher than 1.0 wins every frame and the
# box compounds itself oversized. With ~0.02 bias, off-scale must beat 1.0
# by at least 0.02 NCC to be picked — quiet steady-state stays at 1.0,
# genuine growth still wins.
SCALE_BIAS          = float(os.environ.get("TRACKER_SCALE_BIAS", "0.02"))
MIN_NCC_SCORE       = float(os.environ.get("TRACKER_MIN_NCC", "0.55"))
TEMPLATE_LR         = float(os.environ.get("TRACKER_TEMPLATE_LR", "0.08")) # blend new patch into template (0=no, 1=replace)
LOST_THRESHOLD      = int(os.environ.get("TRACKER_LOST_THRESHOLD", "5"))   # frames

Box = Tuple[int, int, int, int]    # x, y, w, h


def _clip_box(box: Box, frame_shape) -> Box:
    fh, fw = frame_shape[:2]
    x, y, w, h = box
    x = max(0, min(x, fw - 1))
    y = max(0, min(y, fh - 1))
    w = max(1, min(w, fw - x))
    h = max(1, min(h, fh - y))
    return (int(x), int(y), int(w), int(h))


def _to_gray(frame) -> np.ndarray:
    """NCC works better on grayscale and is ~3× cheaper. Color channels
    don't help us identify the object — appearance does."""
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


class TargetTracker:
    def __init__(self):
        self._template: Optional[np.ndarray] = None
        self._template_size: Tuple[int, int] = (TEMPLATE_REF_SIZE,
                                                TEMPLATE_REF_SIZE)
        self._last_box: Optional[Box] = None
        self._lost_count: int = 0

    # ------------------------------------------------------------------ public

    @property
    def last_box(self) -> Optional[Box]:
        return self._last_box

    @property
    def is_lost(self) -> bool:
        return (self._template is None) or (self._lost_count >= LOST_THRESHOLD)

    def reset(self) -> None:
        self._template = None
        self._last_box = None
        self._lost_count = 0

    def acquire(self, frame, box: Box) -> bool:
        """Seed the tracker. box = (x, y, w, h) in pixel coordinates."""
        if frame is None:
            return False
        clipped = _clip_box(box, frame.shape)
        x, y, w, h = clipped
        if w < 8 or h < 8:
            return False
        gray = _to_gray(frame)
        patch = gray[y:y + h, x:x + w]
        # Normalize template size so multi-scale search has consistent costs.
        # Aspect ratio is preserved by scaling the longer side and centre-
        # cropping to a square; we lose some context on long thin objects but
        # gain a uniform compute budget.
        side = max(w, h)
        # First square-pad
        sq = np.full((side, side), patch.mean(), dtype=patch.dtype)
        dx = (side - w) // 2
        dy = (side - h) // 2
        sq[dy:dy + h, dx:dx + w] = patch
        # Then resize to TEMPLATE_REF_SIZE
        self._template = cv2.resize(sq,
                                    (TEMPLATE_REF_SIZE, TEMPLATE_REF_SIZE),
                                    interpolation=cv2.INTER_AREA)
        self._last_box = clipped
        self._lost_count = 0
        return True

    def update(self, frame) -> Tuple[bool, Optional[Box]]:
        """Per-frame update. Returns (found, last_box). `last_box` is the
        new bbox when found=True, or the previous one when found=False so
        the executor can still know where to *try* to look."""
        if self._template is None or self._last_box is None or frame is None:
            return False, self._last_box

        gray = _to_gray(frame)
        fh, fw = gray.shape[:2]

        x, y, w, h = self._last_box
        side = max(w, h)
        margin = int(side * SEARCH_MARGIN_RATIO)

        # Search ROI around last_box, clipped to frame.
        sx1 = max(0, x - margin)
        sy1 = max(0, y - margin)
        sx2 = min(fw, x + w + margin)
        sy2 = min(fh, y + h + margin)
        search = gray[sy1:sy2, sx1:sx2]
        if search.shape[0] < TEMPLATE_REF_SIZE or search.shape[1] < TEMPLATE_REF_SIZE:
            # Not enough room to search — likely we're against the edge.
            self._lost_count += 1
            return False, self._last_box

        best_score = -1.0
        best_raw_score = -1.0
        best_loc = None
        best_size = None
        for scale in SCALES:
            tsize = max(8, int(round(TEMPLATE_REF_SIZE * scale)))
            tmpl = cv2.resize(self._template, (tsize, tsize),
                              interpolation=cv2.INTER_AREA)
            if search.shape[0] < tsize or search.shape[1] < tsize:
                continue
            res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            # Bias against off-scale matches so steady-state stays at 1.0.
            biased = max_val - (SCALE_BIAS if scale != 1.0 else 0.0)
            if biased > best_score:
                best_score = biased
                best_raw_score = max_val
                best_loc = max_loc
                best_size = tsize

        # Use the unbiased raw score for the lost-lock threshold so the
        # bias doesn't make us declare lost prematurely.
        if best_raw_score < MIN_NCC_SCORE or best_loc is None:
            self._lost_count += 1
            return False, self._last_box

        # Map best_loc (in search frame) back to absolute coords; size is in
        # template-space so we have to re-derive a sensible w/h. Use the
        # aspect ratio of last_box scaled by the winning scale.
        cur_scale = best_size / TEMPLATE_REF_SIZE
        new_w = max(8, int(round(w * cur_scale)))
        new_h = max(8, int(round(h * cur_scale)))
        new_x = sx1 + best_loc[0]
        new_y = sy1 + best_loc[1]
        new_box = _clip_box((new_x, new_y, new_w, new_h), frame.shape)

        # Slowly blend the new patch into the template so the tracker
        # adapts to gradual appearance change (lighting, angle drift).
        # If we update too aggressively the tracker drifts; LR ~0.08 is
        # the sweet spot in our scenes.
        nx, ny, nw, nh = new_box
        patch = gray[ny:ny + nh, nx:nx + nw]
        if patch.size > 0:
            side2 = max(nw, nh)
            sq2 = np.full((side2, side2), patch.mean(), dtype=patch.dtype)
            sq2[(side2 - nh) // 2:(side2 - nh) // 2 + nh,
                (side2 - nw) // 2:(side2 - nw) // 2 + nw] = patch
            new_tmpl = cv2.resize(sq2,
                                  (TEMPLATE_REF_SIZE, TEMPLATE_REF_SIZE),
                                  interpolation=cv2.INTER_AREA)
            self._template = (
                (1.0 - TEMPLATE_LR) * self._template.astype(np.float32)
                + TEMPLATE_LR * new_tmpl.astype(np.float32)
            ).astype(self._template.dtype)

        self._last_box = new_box
        self._lost_count = 0
        return True, new_box
