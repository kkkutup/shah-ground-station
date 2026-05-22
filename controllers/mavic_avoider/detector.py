"""
Multi-target IoU tracker for the YOLO-World pipeline.
=====================================================

Sits between the raw detector and the rest of the controller. Raw detections
become `Track` records that persist across frames with:

  - bbox matched IoU-style across ticks (per-label)
  - EMA-smoothed bbox & confidence — one bad frame doesn't kill a track
  - velocity-based coast prediction when YOLO misses or is blur-skipped
  - generous miss budget (~1 s @ 30 FPS by default)

Tunings prefer "keep the track" over "kill ghosts" — designed for an FPV
camera that shakes hard and a CPU YOLO that drops frames under load. Adjust
via constructor.

The returned `Track` is structurally a superset of `commands.Detection` —
executors that read .label/.confidence/.x_center/etc. work unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class Track:
    label: str
    confidence: float
    x_center: float
    y_center: float
    width: float
    height: float
    frame_w: int
    frame_h: int
    track_id: int = -1
    age: int = 0
    last_seen_tick: int = 0
    misses: int = 0
    vx: float = 0.0
    vy: float = 0.0


def _iou(ax, ay, aw, ah, bx, by, bw, bh) -> float:
    ax1, ay1 = ax - aw / 2, ay - ah / 2
    ax2, ay2 = ax + aw / 2, ay + ah / 2
    bx1, by1 = bx - bw / 2, by - bh / 2
    bx2, by2 = bx + bw / 2, by + bh / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class DetectionTracker:
    def __init__(self,
                 iou_threshold: float = 0.15,
                 miss_budget: int     = 30,
                 conf_alpha: float    = 0.30,
                 bbox_alpha: float    = 0.75,
                 vel_alpha: float     = 0.40,
                 vel_decay: float     = 0.90,
                 vel_cap_frac: float  = 0.04):
        self.iou_threshold = iou_threshold
        self.miss_budget   = miss_budget
        self.conf_alpha    = conf_alpha
        self.bbox_alpha    = bbox_alpha
        self.vel_alpha     = vel_alpha
        # vel_decay: per-coast multiplier on (vx, vy) so a long miss streak
        # doesn't keep extrapolating at full speed. 0.90 = ~halves over ~7 ticks.
        self.vel_decay     = vel_decay
        # vel_cap_frac: hard limit on |vx|, |vy| as a fraction of frame width.
        # 0.04 ≈ 16 px/tick on a 400-wide frame, ~500 px/s @ 32 ms — well above
        # anything we'd see in normal flight but below "track fled off-screen".
        self.vel_cap_frac  = vel_cap_frac
        self._tracks: list[Track] = []
        self._next_id: int = 1

    # --------------------------------------------------------------- public

    def update(self, detections: Iterable, tick: int) -> list[Track]:
        """Match new detections, coast unmatched tracks, drop expired ones.
        Returns the post-update active track list."""
        dets = list(detections)

        # Greedy IoU match within same label.
        pairs = []
        for ti, tr in enumerate(self._tracks):
            for di, det in enumerate(dets):
                if det.label.lower() != tr.label.lower():
                    continue
                iou = _iou(tr.x_center, tr.y_center, tr.width, tr.height,
                           det.x_center, det.y_center, det.width, det.height)
                if iou >= self.iou_threshold:
                    pairs.append((iou, ti, di))
        pairs.sort(reverse=True, key=lambda p: p[0])

        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            self._match(self._tracks[ti], dets[di], tick)
            used_t.add(ti); used_d.add(di)

        # Coast tracks that didn't get a match this tick.
        for ti, tr in enumerate(self._tracks):
            if ti not in used_t:
                self._coast(tr)

        # Spawn for unmatched detections.
        for di, det in enumerate(dets):
            if di not in used_d:
                self._tracks.append(self._spawn(det, tick))

        # Drop expired.
        self._tracks = [t for t in self._tracks if t.misses <= self.miss_budget]
        return list(self._tracks)

    def coast(self, tick: int) -> list[Track]:
        """Tick with no new detections (YOLO blur-skipped or output starved).
        All current tracks coast one step."""
        return self.update([], tick)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    # ------------------------------------------------------------- internal

    def _match(self, tr: Track, det, tick: int) -> None:
        # Per-tick velocity from displacement since the LAST match. YOLO on CPU
        # can be many ticks slow, so dividing by elapsed ticks is what makes
        # the per-tick coast in _coast() match reality. Without this, vx ends
        # up scaled by however many ticks passed and the track flies off.
        dt_ticks = max(1, tick - tr.last_seen_tick)
        dx_pt = (det.x_center - tr.x_center) / dt_ticks
        dy_pt = (det.y_center - tr.y_center) / dt_ticks
        tr.vx = (1 - self.vel_alpha) * tr.vx + self.vel_alpha * dx_pt
        tr.vy = (1 - self.vel_alpha) * tr.vy + self.vel_alpha * dy_pt
        # Cap velocity so a noisy match (e.g. YOLO swapped to a different
        # instance of the same class on the other side of frame) can't shoot
        # the track across the image.
        cap = self.vel_cap_frac * max(det.frame_w, 1)
        tr.vx = max(-cap, min(cap, tr.vx))
        tr.vy = max(-cap, min(cap, tr.vy))

        a = self.bbox_alpha
        tr.x_center = (1 - a) * tr.x_center + a * det.x_center
        tr.y_center = (1 - a) * tr.y_center + a * det.y_center
        tr.width    = (1 - a) * tr.width    + a * det.width
        tr.height   = (1 - a) * tr.height   + a * det.height

        # Confidence only updates on match — misses leave it sticky so a brief
        # YOLO dip can't drag a real track below the detection floor.
        c = self.conf_alpha
        tr.confidence = (1 - c) * tr.confidence + c * det.confidence

        tr.age += 1
        tr.last_seen_tick = tick
        tr.misses = 0
        tr.frame_w = det.frame_w
        tr.frame_h = det.frame_h

    def _coast(self, tr: Track) -> None:
        # Move bbox along last-known velocity so a re-detection lands near it.
        tr.x_center += tr.vx
        tr.y_center += tr.vy
        # Decay velocity each missed tick — if we keep missing, the prediction
        # becomes uncertain, so dampen toward zero rather than extrapolate
        # off-screen.
        tr.vx *= self.vel_decay
        tr.vy *= self.vel_decay
        tr.age += 1
        tr.misses += 1

    def _spawn(self, det, tick: int) -> Track:
        tid = self._next_id
        self._next_id += 1
        return Track(
            label=det.label,
            confidence=det.confidence,
            x_center=det.x_center,
            y_center=det.y_center,
            width=det.width,
            height=det.height,
            frame_w=det.frame_w,
            frame_h=det.frame_h,
            track_id=tid,
            age=1,
            last_seen_tick=tick,
            misses=0,
        )
