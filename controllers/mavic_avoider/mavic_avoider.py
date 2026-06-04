"""
Webots Mavic 2 Pro — Depth-First Obstacle Avoidance Controller
================================================================
Complete rewrite of the perception + control pipeline.

What this controller does NOT do (vs the old version):
  - It does NOT use YOLO/COCO classes for control. YOLO can't see trees,
    walls, terrain, windmills, or anything outside its 80 training classes,
    so it's the wrong tool for drone obstacle avoidance.
  - It does NOT use a discrete FSM (CRUISE / AVOID_LEFT / AVOID_RIGHT etc).
    Discrete state machines bounce in/out per frame and produce jerky,
    unintuitive behaviour.

What it does instead:
  1. Depth Anything V2 produces a per-pixel depth map of the WHOLE scene.
  2. We mask the bottom band (always ground) and threshold the rest:
     pixels closer than NEAR_THRESHOLD are "obstacle" pixels.
  3. We compute the weighted centroid of the obstacle pixels — that's
     the centre of mass of "stuff in the way".
  4. The lateral offset of that centroid drives a yaw command directly.
     The vertical offset drives a target-altitude delta. The maximum
     proximity drives a forward-speed brake. All proportional, no states.
  5. Mavic 2 Pro stabilization PIDs (from the official Webots reference)
     turn those disturbances into rotor velocities.

Output goes to /tmp/mavic_view.png (atomic write) for the tkinter viewer
or feh, with a translucent depth heatmap so you can see what the drone
is actually reacting to.
"""

import os
import sys
import queue
import threading

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from models import load_models, YOLO_DEVICE      # YOLO-World + Depth Anything V2
from target_tracker import TargetTracker         # ~3-8 ms/frame NCC pixel
                                                 # tracker — single locked bbox
                                                 # for approach/orbit pursuit.
from detector import DetectionTracker            # multi-target IoU tracker that
                                                 # smooths raw YOLO output into
                                                 # persistent Track records.

# Local module — sits next to this file in the same controller directory.
from commands import Hypervisor, DroneState, Detection

from ultralytics import YOLOWorld

from controller import Robot

# =============================================================================
# CONFIGURATION
# =============================================================================

# ---- FPV airframe tuning ----
# Lowered attitude P-gains so the airframe is allowed to assume big pitch/
# roll angles before correction kicks in — gives the "FPV freestyle" feel.
K_VERTICAL_THRUST = 68.5
K_VERTICAL_OFFSET = 0.6
K_VERTICAL_P      = 3.0
K_ROLL_P          = 18.0       # was 50 (Webots ref); FPV style
K_PITCH_P         = 10.0       # was 30 (Webots ref); FPV style

# Fixed-camera mount. 10° upward bias — see ahead during forward dive
# without making hover views all sky.
# Webots Mavic2Pro camera pitch motor: NEGATIVE = camera up, positive = down.
CAMERA_PITCH_FIXED = -0.175    # rad ≈ 10° upward
CAMERA_ROLL_FIXED  = 0.0

# ---- Mission ----
TARGET_ALTITUDE_INIT = 2.0     # cruise altitude (above box, below trees)
WARMUP_SECONDS       = 5.0     # let stabiliser reach altitude before we move
MISSION_FORWARD_PITCH = -4.0   # aggressive forward dive at speed 1.0
                               # (was -1.5 in Webots reference)

# ---- Depth-based avoidance ----
# Depth values are uint8 [0-255]. Higher = closer. CRUCIAL: Depth Anything V2
# output is RELATIVE and re-normalised every frame — the nearest object in
# view is ~255 even in an otherwise empty scene. So peak depth is a useless
# "is something close" signal (it's almost always maxed). We instead engage on
# the AREA of the view occupied by near pixels: a distant tree lights up a few
# pixels; a wall you're about to hit lights up a big chunk of the frame.
NEAR_THRESHOLD       = 140     # relative-depth cutoff. Only the nearest band
                               # of the per-frame depth counts as a candidate
                               # obstacle (was 75 — far too permissive, which
                               # combined with peak-depth gating made the drone
                               # react to everything).
ENGAGE_AREA_FRAC     = 0.045   # avoidance stays OFF until near pixels exceed
                               # this fraction of the active (non-ground) view.
                               # Below it the drone flies its commanded path
                               # undisturbed — no twitching at distant scenery.
FULL_AREA_FRAC       = 0.32    # near pixels at/above this fraction of the view
                               # = full-strength ("sharp") avoidance. Between
                               # ENGAGE and FULL the response ramps linearly.
LATERAL_DEADBAND     = 0.08    # ignore centroid offsets this small — stops the
                               # airframe twitching when the obstacle is roughly
                               # centred but noisy.
GROUND_MASK_FRAC     = 0.45    # fallback ground-mask fraction when we don't
                               # have a horizon estimate (e.g. depth_map size
                               # changes mid-flight). Pitch-aware logic in
                               # _horizon_ground_mask_y() supersedes this when
                               # the IMU is healthy.
DEPTH_INPUT_SCALE    = 0.5     # downscale ratio fed to the depth model
                               # (was 0.25 — bumped now that we accept the
                               # added GPU cost in exchange for visibly
                               # sharper depth on small obstacles)
BLUR_YAW_THRESHOLD   = 1.0     # rad/s — skip YOLO submission when the body
                               # is yawing faster than this; the frame is
                               # motion-blurred enough that the detector
                               # produces noise / hallucinated boxes.
                               # The IoU tracker coasts through the skip.

# ---- Avoidance control gains ----
# Tuning philosophy: heading-preserving strafe. `forward` should *go forward*
# — the obstacle avoider must not permanently rotate the drone's heading.
# Instead we bank the airframe (roll) so it slides sideways past the obstacle
# while still pointing along its commanded direction. Yaw avoidance is left
# in but small, as a tiny last-resort correction when the obstacle is too
# wide to strafe past.
AVOID_ROLL_GAIN      = 4.0     # primary lateral dodge. Positive roll
                               # banks LEFT → drone strafes LEFT. (Was 6.0 —
                               # produced ±3.8 roll disturbances that dwarfed
                               # the stabiliser and slammed the airframe over.)
AVOID_ROLL_CLAMP     = 3.0     # hard ceiling on |roll disturbance| after
                               # smoothing. The stabiliser's own roll term is
                               # ~1.8 at a steep bank, so 3.0 is a firm dodge
                               # without the airframe flipping past recovery.
AVOID_SMOOTH         = 0.65    # EMA retention on the roll/yaw avoidance
                               # command: smoothed = 0.65·prev + 0.35·new.
                               # The per-frame depth centroid is noisy and
                               # flips sides frame-to-frame; feeding that raw
                               # to roll caused the +3/-3 oscillation that
                               # crashed the drone. ~3-frame time constant
                               # keeps the dodge committed and smooth while
                               # still engaging fast on a real obstacle.
                               # Lower = sharper/twitchier, higher = calmer.
AVOID_YAW_GAIN       = 0.8     # tiny residual yaw bias toward open space —
                               # small enough that a dodge doesn't rotate
                               # the drone's path permanently.
AVOID_YAW_DAMPING    = 1.0     # subtract this × yaw_rate from yaw command
                               # — kills the left-right oscillation when the
                               # drone overshoots an obstacle.
AVOID_BRAKE_MAX      = 0.50    # cap forward-speed reduction at 50% at full
                               # severity. Now that avoidance only fires on a
                               # genuinely-blocked view, slowing the forward
                               # dive while banking hard buys time to clear the
                               # obstacle instead of diving into it. Scaled by
                               # severity, so light obstacles barely brake.
AVOID_CLIMB_GAIN     = 0.04    # m / step that target_altitude shifts when
                               # vertical avoidance is active

# ---- Follow-the-gap steering ----
# We steer TOWARD the clearest image column, not away from the danger centroid.
# The centroid approach crashes on two obstacles (e.g. two trees): the centroid
# lands in the safe gap between them and flips side-to-side as the trunks trade
# weight, whipping roll ±3. Gap-finding aims at the actual opening instead.
GAP_SMOOTH_FRAC      = 0.10    # moving-average kernel width (fraction of frame
                               # width) applied to the per-column danger profile
                               # so a 1-px notch isn't read as a gap and nearby
                               # blobs merge into one obstacle.
CENTER_BIAS          = 0.30    # how strongly to prefer gaps near the current
                               # heading over gaps at the frame edge. Small: the
                               # column-danger term still decides WHETHER a
                               # column is open; this only breaks ties toward
                               # centre (fly straight through a centred gap
                               # instead of strafing to an edge). Raise to make
                               # it commit harder to straight-ahead; lower to let
                               # it strafe to side gaps more readily.

# ---- Hypervisor / command system ----
INTENT_YAW_GAIN      = 1.5     # max yaw_disturbance from intent.yaw_rate=1
                               # (matches the reference controller's keyboard
                               # turn rate of ±1.3)
INTENT_ROLL_GAIN     = 3.0     # max roll (strafe) disturbance from
                               # intent.roll_rate=1. Used by orbit to slide
                               # sideways around a target. Comparable to the
                               # avoidance roll scale so a strafe feels as
                               # responsive as a dodge.
LIVE_COMMANDS_PATH   = "/tmp/mavic_commands.jsonl"
MISSION_PATH         = os.path.join(os.path.dirname(__file__), "mission.txt")

# ---- YOLO-World object detection (for look_for verb) ----
WORLD_MODEL_NAME     = "yolov8s-world.pt"     # ~26MB, auto-downloads on first use
WORLD_CONFIDENCE     = 0.20                   # YOLO-World tends to be confident-or-nothing
WORLD_INPUT_SCALE    = 1.0                    # detection runs on full camera frame

# ---- Visualization ----
DRAW_HEATMAP_ALPHA   = 0.45    # blend factor for depth heatmap on camera frame

# =============================================================================
# LOAD MODELS *FIRST* (Webots stays paused until Robot() is constructed)
# =============================================================================

print("[mavic_avoider] Loading Depth Anything V2 + YOLO-World...")
yolo_model, depth_pipe = load_models()

# Reuse the YOLO-World instance from load_models() as the look_for detector
# instead of loading a second copy — a second model would just sit idle on the
# GPU eating VRAM. The detection worker re-sets the class vocabulary per
# request (set_classes), so the fixed YOLO_CLASSES baked in at load time is
# only a default. Device follows models.YOLO_DEVICE (GPU by default).
world_model = yolo_model
print(f"[mavic_avoider] YOLO-World ready on {YOLO_DEVICE} for look_for.")

print("[mavic_avoider] Models loaded. Initialising Webots devices.")

# =============================================================================
# WEBOTS DEVICE INIT
# =============================================================================

robot      = Robot()
basic_step = int(robot.getBasicTimeStep())

camera = robot.getDevice("camera")
camera.enable(32)
print(f"[mavic_avoider] camera: {camera.getWidth()}x{camera.getHeight()} @ 32 ms")

# Camera FOV is needed to convert body pitch into a horizon row in the depth
# map. Webots reports a horizontal FOV; vertical FOV follows from aspect.
CAMERA_HFOV_RAD = float(camera.getFov())
_cam_aspect     = camera.getHeight() / max(1, camera.getWidth())
CAMERA_VFOV_RAD = 2.0 * np.arctan(np.tan(CAMERA_HFOV_RAD / 2.0) * _cam_aspect)
print(f"[mavic_avoider] camera FOV: H={np.degrees(CAMERA_HFOV_RAD):.1f}° "
      f"V={np.degrees(CAMERA_VFOV_RAD):.1f}°")

imu  = robot.getDevice("inertial unit");  imu.enable(basic_step)
gyro = robot.getDevice("gyro");           gyro.enable(basic_step)

# GPS is intentionally disabled to mirror a real FPV drone (no positioning
# system). The Mavic2Pro proto still ships with one wired in, so we open the
# device but only enable its altitude channel as a stand-in for what a real
# FPV would read from a barometer. X/Y are never read; they're zeroed in the
# DroneState below.
gps = robot.getDevice("gps")
gps.enable(basic_step)
print("[mavic_avoider] GPS device opened but x/y are masked; z is treated "
      "as a barometer reading.")

camera_roll_motor  = robot.getDevice("camera roll")
camera_pitch_motor = robot.getDevice("camera pitch")

fl_motor = robot.getDevice("front left propeller")
fr_motor = robot.getDevice("front right propeller")
rl_motor = robot.getDevice("rear left propeller")
rr_motor = robot.getDevice("rear right propeller")

for m in (fl_motor, fr_motor, rl_motor, rr_motor):
    m.setPosition(float("inf"))
    m.setVelocity(1.0)

# =============================================================================
# ASYNC DEPTH WORKER
# =============================================================================

_depth_in_q  = queue.Queue(maxsize=1)
_depth_out_q = queue.Queue(maxsize=1)


def _depth_worker():
    while True:
        frame_rgb = _depth_in_q.get()
        if frame_rgb is None:
            return
        try:
            raw = depth_pipe(Image.fromarray(frame_rgb))["depth"]
            arr = np.array(raw)
            if not _depth_out_q.full():
                _depth_out_q.put(arr)
        except Exception as e:
            print(f"[depth_worker] {e}")


threading.Thread(target=_depth_worker, daemon=True).start()

# =============================================================================
# ASYNC YOLO-WORLD DETECTION WORKER
# =============================================================================
# Same pattern as the depth worker. Input: (frame_rgb, class_names).
# Output: list[Detection]. set_classes() is only called when class names
# change, since it's relatively expensive.

_world_in_q     = queue.Queue(maxsize=1)
_world_out_q    = queue.Queue(maxsize=1)
_world_classes  = []   # currently-set class names on the model


def _world_worker():
    if world_model is None:
        return
    while True:
        item = _world_in_q.get()
        if item is None:
            return
        frame_rgb, classes = item
        try:
            global _world_classes
            if classes != _world_classes:
                world_model.set_classes(list(classes))
                _world_classes = list(classes)
            results = world_model.predict(
                frame_rgb, conf=WORLD_CONFIDENCE, verbose=False)
            dets = []
            if results:
                r = results[0]
                # boxes.xywh is centre-xy + wh in pixel coords
                if r.boxes is not None and len(r.boxes) > 0:
                    xywh = r.boxes.xywh.cpu().numpy()
                    conf = r.boxes.conf.cpu().numpy()
                    cls  = r.boxes.cls.cpu().numpy().astype(int)
                    fh, fw = frame_rgb.shape[:2]
                    for i in range(len(xywh)):
                        cx, cy, w, h = xywh[i]
                        label = (_world_classes[cls[i]]
                                 if 0 <= cls[i] < len(_world_classes) else "?")
                        dets.append(Detection(
                            label=label, confidence=float(conf[i]),
                            x_center=float(cx), y_center=float(cy),
                            width=float(w), height=float(h),
                            frame_w=int(fw), frame_h=int(fh),
                        ))
            if not _world_out_q.full():
                _world_out_q.put(dets)
        except Exception as e:
            print(f"[world_worker] {e}")


if world_model is not None:
    threading.Thread(target=_world_worker, daemon=True).start()

# =============================================================================
# HYPERVISOR — eats mission.txt + tails /tmp/mavic_commands.jsonl
# =============================================================================

HYPERVISOR = Hypervisor(
    mission_path=MISSION_PATH,
    live_jsonl_path=LIVE_COMMANDS_PATH,
)
print(f"[mavic_avoider] Hypervisor ready. "
      f"Mission: {MISSION_PATH}   Live: {LIVE_COMMANDS_PATH}")

# Two trackers serve different jobs.
#
#   PIXEL_TRACKER — NCC patch tracker, locks a single bbox for approach/orbit
#                   so the executor has a per-frame visual anchor even when
#                   YOLO blinks. Lives across commands; executors call
#                   ds.tracker.acquire() to seed it.
#
#   DETECTION_TRACKER — IoU multi-target tracker. Eats raw YOLO output,
#                       returns persistent Track records that survive
#                       blur-skips and one-frame detector dropouts. Used as
#                       last_detections for executors + overlay.
PIXEL_TRACKER     = TargetTracker()
# miss_budget is in CONTROL TICKS, not detector frames. This loop steps every
# basic_step ms (8 ms → 125 ticks/s), but a coast tick only happens when YOLO
# has no fresh output. On CPU, YOLO-World runs ~3-8 fps and is blur-skipped
# while yawing, so the gap between detections is often 200-500 ms. The library
# default of 30 ticks (~240 ms here) expires the track inside that gap and the
# box flickers/vanishes. Budget ~1.5 s of coast so a real target survives the
# slow detection cadence; vel_decay still freezes a coasting box in place after
# ~0.25 s, so the extra budget holds position rather than drifting off-screen.
_DET_MISS_BUDGET  = max(30, int(round(1.5 / (basic_step / 1000.0))))   # ~187 @ 8 ms
DETECTION_TRACKER = DetectionTracker(miss_budget=_DET_MISS_BUDGET)
print(f"[mavic_avoider] Trackers ready: NCC pixel tracker + IoU detection tracker "
      f"(miss_budget={_DET_MISS_BUDGET} ticks @ {basic_step} ms).")

# =============================================================================
# OBSTACLE AVOIDANCE — DEPTH-ONLY, CONTINUOUS PROPORTIONAL
# =============================================================================

def _horizon_ground_mask_y(body_pitch_rad: float, frame_h: int,
                           vfov_rad: float) -> int:
    """
    Return the Y row in the frame at which the depth band ends and the ground
    band begins. Above this row is fed to the avoider; below it is treated as
    ground and zeroed out. Tracks the visual horizon as the airframe pitches.

    Conventions:
        - Webots Mavic2Pro IMU returns body pitch with positive = nose-DOWN
          (verified from the reference controller's PID steady state: forward
          flight, which dives the nose, drives pitch_rad positive).
        - CAMERA_PITCH_FIXED is the pitch-motor position; negative = camera up.
          So the camera's elevation above the body's forward axis is
          `-CAMERA_PITCH_FIXED` (positive when the camera lens is tilted up).
        - When the camera lens points ABOVE the horizon, the real horizon
          appears LOWER in the image (more sky on top) — so horizon_frac > 0.5.
          When it points BELOW horizon, the horizon appears higher → frac < 0.5.
    """
    # Camera elevation above horizon (rad, positive = looking up).
    world_camera_pitch_up = -body_pitch_rad + (-CAMERA_PITCH_FIXED)

    # 0 = top of frame, 1 = bottom. At dead-level (camera_up = 0), horizon
    # sits at the centerline (0.5). Camera-up shifts the horizon downward
    # in the image at a rate of 1/vfov per radian of tilt.
    horizon_frac = 0.5 + world_camera_pitch_up / max(vfov_rad, 1e-3)

    # Keep the depth band at least 40% of the frame tall — even in a steep
    # forward dive we want enough sky area for obstacle reactivity, not just
    # a 10-pixel sliver. Cap at 95% so we don't extend into the literal
    # ground pixels right under the camera.
    horizon_frac = float(np.clip(horizon_frac, 0.40, 0.95))
    return int(frame_h * horizon_frac)


def compute_avoidance(depth_map, target_w, target_h, ground_y=None):
    """
    Read the depth map and produce continuous control commands.

    Args:
        depth_map: (h_d, w_d) uint8 array. 255 = closest, 0 = farthest.
                   May be smaller than the camera frame (it's downscaled
                   for the depth model). Pass None if not yet available.
        target_w, target_h: dimensions of the camera frame, used to map
                   depth-map coordinates back to camera-frame coordinates
                   for visualization.

    Returns:
        dict with:
          yaw_cmd       — float, positive = yaw LEFT (CCW), in approx [-AVOID_YAW_GAIN, +AVOID_YAW_GAIN]
          climb_cmd     — float, positive = climb, in approx [-1, +1] (scaled by gain at apply time)
          brake_factor  — float in [0, 1], how much to reduce forward speed
          max_danger    — float in [0, 1], avoidance SEVERITY (area-based engagement,
                          0 = calm, 1 = full sharp dodge). Kept under this key for the
                          overlay/HUD which scale the arrow by it.
          danger_frac   — float in [0, 1], raw fraction of the active view occupied by
                          near pixels (the signal severity is derived from; for tuning)
          centroid_xy   — (x, y) in target camera coords, for drawing the avoidance arrow
          danger_mask   — uint8 array same size as depth_map, the active obstacle pixels (for heatmap)
    """
    if depth_map is None:
        return {
            "yaw_cmd":      0.0,
            "roll_cmd":     0.0,
            "climb_cmd":    0.0,
            "brake_factor": 0.0,
            "max_danger":   0.0,
            "danger_frac":  0.0,
            "raw_max":      0,
            "centroid_xy":  None,
            "danger_mask":  None,
        }

    h_d, w_d = depth_map.shape

    # 1. Ground mask: zero out everything below the horizon row.
    #    ground_y is supplied by the caller from the IMU-aware horizon helper;
    #    if missing (defensive), fall back to the static fraction.
    if ground_y is None:
        gy = int(h_d * (1.0 - GROUND_MASK_FRAC))
    else:
        # Caller passes ground_y in camera-frame coords; translate to depth-map.
        gy = int(ground_y * (h_d / max(1, target_h)))
    gy = max(1, min(h_d - 1, gy))
    masked = depth_map.copy()
    masked[gy:, :] = 0

    # 2. Threshold: keep only the nearest band (pixels >= NEAR_THRESHOLD).
    danger = np.where(masked >= NEAR_THRESHOLD,
                      masked.astype(np.float32) - NEAR_THRESHOLD,
                      0.0)

    raw_max = int(masked.max())

    # 3. Engagement by AREA, not by peak depth (see NEAR_THRESHOLD comment).
    #    severity ramps 0 → 1 across [ENGAGE_AREA_FRAC, FULL_AREA_FRAC] of the
    #    active (above-ground) view. Below ENGAGE the drone stays calm and flies
    #    its commanded path; at/above FULL it dodges at full ("sharp") strength.
    active_area = max(1, gy * w_d)
    near_count  = int((danger > 0.0).sum())
    danger_frac = near_count / active_area

    severity = ((danger_frac - ENGAGE_AREA_FRAC)
                / max(1e-6, FULL_AREA_FRAC - ENGAGE_AREA_FRAC))
    severity = float(np.clip(severity, 0.0, 1.0))

    total_weight = danger.sum()
    if severity <= 0.0 or total_weight < 1.0:   # not blocked enough — stay calm
        return {
            "yaw_cmd":      0.0,
            "roll_cmd":     0.0,
            "climb_cmd":    0.0,
            "brake_factor": 0.0,
            "max_danger":   0.0,
            "danger_frac":  danger_frac,
            "raw_max":      raw_max,
            "centroid_xy":  None,
            "danger_mask":  danger.astype(np.uint8),
        }

    # 4. FOLLOW-THE-GAP lateral steering. Steering away from the danger centroid
    #    fails with obstacles on both sides (two trees): the centroid sits in the
    #    safe gap between them and flips side-to-side as the trunks trade weight,
    #    whipping roll ±3 into a crash. Instead, steer TOWARD the clearest column.
    col_danger = danger.sum(axis=0)                    # (w_d,) how blocked each col
    k = max(3, int(w_d * GAP_SMOOTH_FRAC))             # smooth: merge blobs, kill
    kernel = np.ones(k, dtype=np.float32) / k          # 1-px notches
    col_s = np.convolve(col_danger, kernel, mode="same")

    center  = (w_d - 1) / 2.0
    xs_cols = np.arange(w_d, dtype=np.float32)
    # Cost = column blockage (normalised) + a gentle centre-pull so a centred gap
    # (fly straight between two trees) wins over a wild strafe to an edge. The
    # blockage term still decides whether a column is actually open; the pull
    # only breaks ties toward the current heading.
    col_norm   = col_s / max(1e-6, float(col_s.max()))
    center_pen = ((xs_cols - center) / center) ** 2 * CENTER_BIAS
    target_x   = float(np.argmin(col_norm + center_pen))

    # gap_offset > 0 → clearest path is RIGHT of centre. Moving toward it means
    # banking RIGHT (negative roll), so the steering term is its negation.
    gap_offset = (target_x - center) / center          # ∈ [-1, 1]
    if abs(gap_offset) < LATERAL_DEADBAND:
        gap_offset = 0.0
    steer = -gap_offset                                # +steer = bank/strafe LEFT

    # 5. Vertical: climb over low obstacles. Row-centroid of the danger band;
    #    a gentle bias, not the primary axis.
    row_danger = danger.sum(axis=1)
    rw = float(row_danger.sum())
    ys_rows = np.arange(h_d, dtype=np.float32)
    cy_d = float((ys_rows * row_danger).sum() / rw) if rw > 0.0 else h_d / 2.0
    cy_t = cy_d * (target_h / h_d)
    vertical_offset = (cy_t - target_h / 2.0) / (target_h / 2.0)  # ∈ [-1, 1]
    climb_cmd = max(0.0, vertical_offset) * severity

    # 6. Severity gates intensity: distant/small obstacles (low danger_frac)
    #    barely nudge; a view-filling obstacle gets the full sharp dodge. Roll is
    #    the primary lateral axis; yaw is a small bias.
    roll_cmd = steer * severity * AVOID_ROLL_GAIN
    yaw_cmd  = steer * severity * AVOID_YAW_GAIN

    # Arrow/HUD: point toward the steering target (the gap) at mid-height, so the
    # overlay shows where the drone is trying to GO, not where the obstacle is.
    cx_t = target_x * (target_w / w_d)

    return {
        "yaw_cmd":      yaw_cmd,
        "roll_cmd":     roll_cmd,
        "climb_cmd":    climb_cmd,
        "brake_factor": severity * AVOID_BRAKE_MAX,
        "max_danger":   severity,        # HUD/arrow "danger" indicator (0..1)
        "danger_frac":  danger_frac,
        "raw_max":      raw_max,
        "centroid_xy":  (cx_t, target_h / 2.0),
        "danger_mask":  danger.astype(np.uint8),
    }


# =============================================================================
# VISUALIZATION HELPERS
# =============================================================================

def render_overlay(frame_bgr, avoid, depth_map, status_lines,
                   detections=None, ground_y=None):
    """
    Compose the live-view PNG: camera frame + heatmap + avoidance arrow +
    YOLO-World detections (when present) + HUD.
    """
    h, w = frame_bgr.shape[:2]
    out = frame_bgr.copy()

    # Resolve the ground row used by both the heatmap mask and the HUD line.
    gy = ground_y if ground_y is not None else int(h * (1.0 - GROUND_MASK_FRAC))
    gy = max(1, min(h - 1, int(gy)))

    # 1. Heatmap: upscale the depth_map to camera size and apply a colormap.
    if depth_map is not None:
        heat_src = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)
        # Show only pixels above NEAR_THRESHOLD; everything else stays dark.
        heat_src = np.where(heat_src >= NEAR_THRESHOLD, heat_src, 0).astype(np.uint8)
        # Mask the ground band on the overlay too.
        heat_src[gy:, :] = 0
        if heat_src.max() > 0:
            heat_col = cv2.applyColorMap(heat_src, cv2.COLORMAP_JET)
            mask = (heat_src > 0).astype(np.float32)[..., None] * DRAW_HEATMAP_ALPHA
            out = (out * (1 - mask) + heat_col * mask).astype(np.uint8)

    # 2. Crosshair
    cx0, cy0 = w // 2, h // 2
    cv2.line(out, (cx0, 0), (cx0, h), (255, 255, 255), 1)
    cv2.line(out, (0, cy0), (w, cy0), (255, 255, 255), 1)

    # 3. Ground-mask line (tracks the horizon, so it can shift each frame).
    cv2.line(out, (0, gy), (w, gy), (60, 60, 60), 1)

    # 4. Avoidance vector arrow: from frame centre toward the danger centroid,
    #    length proportional to max_danger.
    if avoid["centroid_xy"] is not None and avoid["max_danger"] > 0.05:
        cx_t, cy_t = avoid["centroid_xy"]
        # Vector from centre to centroid, scaled.
        dx = (cx_t - cx0) * avoid["max_danger"] * 1.5
        dy = (cy_t - cy0) * avoid["max_danger"] * 1.5
        end = (int(cx0 + dx), int(cy0 + dy))
        # Yellow arrow showing where the obstacle's centre of mass is.
        cv2.arrowedLine(out, (cx0, cy0), end, (0, 255, 255), 2, tipLength=0.25)
        # Red dot at centroid.
        cv2.circle(out, (int(cx_t), int(cy_t)), 5, (0, 0, 255), -1)

    # 5. YOLO-World detection boxes (only present while look_for is active).
    if detections:
        for det in detections:
            x1 = int(det.x_center - det.width  / 2)
            y1 = int(det.y_center - det.height / 2)
            x2 = int(det.x_center + det.width  / 2)
            y2 = int(det.y_center + det.height / 2)
            # Green-to-yellow ramp by confidence.
            c = max(0.0, min(1.0, det.confidence))
            color = (0, 255, int(255 * (1.0 - c)))   # BGR: bright green→yellow
            # Track records carry track_id / age / misses; raw Detections
            # don't. Show them when present so identity stability is visible.
            tid    = getattr(det, "track_id", None)
            age    = getattr(det, "age",      None)
            misses = getattr(det, "misses",   0)
            # Dashed-style box when coasting (misses > 0) to flag predicted vs
            # confirmed positions.
            thickness = 2
            if misses and misses > 0:
                # half-tone color when coasting, plus 1px border
                color = tuple(int(c * 0.55) for c in color)
                thickness = 1
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
            label = f"{det.label} {det.confidence:.2f}"
            if tid is not None:
                label += f"  #{tid}"
            if age is not None:
                label += f" a{age}"
            if misses:
                label += f" m{misses}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
            cv2.putText(out, label, (x1 + 2, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

    # 6. HUD bar at the bottom.
    bar_h = 18 * len(status_lines) + 8
    cv2.rectangle(out, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    for i, line in enumerate(status_lines):
        cv2.putText(out, line, (10, h - bar_h + 16 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    return out


def _atomic_png_write(tmp_path, dst_path, img):
    """cv2.imwrite + os.replace, with a brief retry loop on Windows.

    On Linux POSIX rename is atomic even while a reader has the destination
    open. On Windows, the same os.replace fails with WinError 5 if anything
    momentarily holds either file — most commonly Defender's on-write scan
    or a viewer that hasn't yet released its read handle. The retry loop
    rides through those brief locks (typical: <100 ms) without crashing the
    whole controller."""
    import time as _t
    cv2.imwrite(tmp_path, img)
    delay = 0.01
    for _ in range(6):    # ~0.01 + 0.02 + 0.04 + 0.08 + 0.16 + 0.32 ≈ 0.63 s
        try:
            os.replace(tmp_path, dst_path)
            return
        except PermissionError:
            _t.sleep(delay)
            delay *= 2
    os.replace(tmp_path, dst_path)   # final attempt; let the error surface


def write_view(img):
    _atomic_png_write("/tmp/mavic_view.tmp.png", "/tmp/mavic_view.png", img)


def write_raw(img):
    """Atomic write of the raw camera frame — no heatmap, no HUD.
    Consumed by the viewer's VLM visual queries (`/`-prefix in the entry box)
    so SmolVLM2 sees the actual scene instead of our colored overlays."""
    _atomic_png_write("/tmp/mavic_raw.tmp.png", "/tmp/mavic_raw.png", img)


# ---- Status bus: telemetry + live detections for the GCS GUI ----------------
# The viewer (ground control) polls this small JSON file to drive its telemetry
# readout and detections list, and to colour the connection state. Written by
# the viz worker so the control loop never touches disk for it.
STATUS_PATH = "/tmp/mavic_status.json"


def _atomic_json_write(obj, dst_path=STATUS_PATH):
    import json as _json
    import time as _t
    tmp = dst_path + ".tmp"
    with open(tmp, "w") as f:
        _json.dump(obj, f)
    delay = 0.01
    for _ in range(6):
        try:
            os.replace(tmp, dst_path)
            return
        except PermissionError:
            _t.sleep(delay)
            delay *= 2
    os.replace(tmp, dst_path)


def detections_to_json(detections, frame_w, frame_h):
    """Serialize tracker/YOLO detections into the compact form the GUI shows:
    label, confidence, lateral position (−1 left … +1 right) and size fraction."""
    out = []
    for det in (detections or []):
        fw = getattr(det, "frame_w", frame_w) or frame_w
        fh = getattr(det, "frame_h", frame_h) or frame_h
        lateral = (det.x_center - fw / 2.0) / (fw / 2.0) if fw else 0.0
        size = (det.width * det.height) / max(1, fw * fh)
        out.append({
            "label": det.label,
            "conf":  round(float(det.confidence), 2),
            "lat":   round(float(lateral), 2),
            "size":  round(float(size), 3),
            "tid":   getattr(det, "track_id", None),
        })
    return out


# =============================================================================
# ASYNC VIZ WORKER — render overlay + write PNGs OFF the control thread
# =============================================================================
# render_overlay (~4.5 ms) + two PNG writes (~4.6 ms) + os.replace's Windows
# lock-retry backoff (up to ~0.6 s when the viewer or Defender momentarily
# holds a file) used to run INLINE in the Webots step loop. With basicTimeStep
# = 8 ms that work alone blew the per-step budget, and the retry stalls
# throttled the whole simulation — worst exactly when the viewer was open.
# Moving it to a daemon thread lets robot.step() run free: the worker renders
# and writes the most recent frame it's been handed and silently drops any it
# can't keep up with (size-1 queue, newest wins). cv2 + numpy release the GIL
# during the heavy ops, so this genuinely overlaps the control loop.

_viz_q = queue.Queue(maxsize=1)


def _viz_worker():
    while True:
        item = _viz_q.get()
        if item is None:
            return
        frame_bgr, avoid, depth_map, status_lines, detections, ground_y, status = item
        try:
            overlay = render_overlay(frame_bgr, avoid, depth_map, status_lines,
                                     detections=detections, ground_y=ground_y)
            write_view(overlay)
            write_raw(frame_bgr)   # clean copy for the VLM
            if status is not None:
                _atomic_json_write(status)
        except Exception as e:
            print(f"[viz_worker] {e}")


threading.Thread(target=_viz_worker, daemon=True).start()


def submit_viz(frame_bgr, avoid, depth_map, status_lines, detections, ground_y,
               status=None):
    """Hand the latest frame state to the viz worker without blocking. If the
    worker is still busy with the previous frame, drop that one and keep the
    newest — a live view only ever wants the most recent frame. Every value
    passed is a fresh per-iteration object (the camera frame, avoid dict and
    status list are rebuilt each step; depth_map is read-only after creation),
    so the worker can render from them while the control loop moves on."""
    item = (frame_bgr, avoid, depth_map, status_lines, detections, ground_y, status)
    if _viz_q.full():
        try:
            _viz_q.get_nowait()
        except queue.Empty:
            pass
    try:
        _viz_q.put_nowait(item)
    except queue.Full:
        pass


# Initial placeholder + HTML viewer (one-shot)
_placeholder = np.zeros((240, 400, 3), dtype=np.uint8)
cv2.putText(_placeholder, "Waiting for first frame...", (40, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
write_view(_placeholder)
with open("/tmp/mavic_view.html", "w") as _f:
    _f.write(
        "<!doctype html><html><head><title>Mavic Avoider</title>"
        "<style>body{margin:0;background:#111;text-align:center}"
        "img{max-width:100%;height:auto;image-rendering:pixelated}</style>"
        "<script>setInterval(()=>{document.getElementById('v').src="
        "'mavic_view.png?t='+Date.now()},100)</script></head>"
        "<body><img id='v' src='mavic_view.png'></body></html>"
    )
print("[mavic_avoider] Live view: python ../../viewer.py   "
      "or  feh --reload 0.1 /tmp/mavic_view.png")

# =============================================================================
# MAIN LOOP — no separate warmup; mission.txt's takeoff handles the climb
# =============================================================================

depth_map       = None
last_detections = []
frame_count     = 0
target_altitude = TARGET_ALTITUDE_INIT   # shown in HUD before first hypervisor tick

# EMA state for the avoidance dodge (see AVOID_SMOOTH). Persisted across steps
# so the roll/yaw command can't whip sign frame-to-frame.
roll_avoid_smoothed = 0.0
yaw_avoid_smoothed  = 0.0

while robot.step(basic_step) != -1:
    frame_count += 1

    # ------------------------------------------------------------------
    # 1. Sensors
    # ------------------------------------------------------------------
    roll_rad, pitch_rad, yaw_rad = imu.getRollPitchYaw()
    # altitude reading — real FPVs would get this from a barometer; the
    # Mavic2Pro proto has no barometer device, so we use the GPS Z channel
    # as a stand-in. X/Y from GPS are intentionally never read.
    altitude                     = gps.getValues()[2]
    roll_vel, pitch_vel, yaw_vel = gyro.getValues()
    heading_deg = float(np.degrees(yaw_rad)) % 360.0

    # ------------------------------------------------------------------
    # 2. Camera frame (BGRA → BGR)
    # ------------------------------------------------------------------
    raw   = camera.getImage()
    cam_w = camera.getWidth()
    cam_h = camera.getHeight()
    frame_bgr = None
    if raw and len(raw) == cam_w * cam_h * 4:
        frame_bgra = np.frombuffer(raw, dtype=np.uint8).reshape((cam_h, cam_w, 4))
        frame_bgr  = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)

    # ------------------------------------------------------------------
    # 3. Camera — FIXED to airframe (FPV style). No gimbal stabilization.
    #    The body now pitches/rolls with the camera; perception layer must
    #    cope with image shake, which mirrors real-flight conditions.
    # ------------------------------------------------------------------
    camera_roll_motor.setPosition(CAMERA_ROLL_FIXED)
    camera_pitch_motor.setPosition(CAMERA_PITCH_FIXED)

    # ------------------------------------------------------------------
    # 4. Submit a frame to the depth worker; collect any ready depth map.
    # ------------------------------------------------------------------
    if frame_bgr is not None and not _depth_in_q.full():
        small_w = max(1, int(cam_w * DEPTH_INPUT_SCALE))
        small_h = max(1, int(cam_h * DEPTH_INPUT_SCALE))
        small   = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                             (small_w, small_h), interpolation=cv2.INTER_AREA)
        _depth_in_q.put(small)
    if not _depth_out_q.empty():
        depth_map = _depth_out_q.get()

    # ------------------------------------------------------------------
    # 4b. YOLO-World detector — only fed when an active command or persistent
    #     class set wants it. Hypervisor.requested_classes() returns the union
    #     of (persistent classes from `_classes set ...`) and the active verb's
    #     subject; empty means nothing is wanted and the detector idles.
    #
    #     Two filters wrap the submission:
    #       - Blur skip: when |yaw_vel| exceeds BLUR_YAW_THRESHOLD the frame
    #         is too motion-blurred for reliable detection. We skip submission
    #         and let DETECTION_TRACKER coast its tracks on velocity.
    #       - Empty wanted: drop stale tracks so a freshly started look_for
    #         doesn't inherit ghosts from a previous command.
    # ------------------------------------------------------------------
    if world_model is not None and frame_bgr is not None:
        wanted = HYPERVISOR.requested_classes()
        blur_skip = abs(yaw_vel) > BLUR_YAW_THRESHOLD

        if wanted and not blur_skip and not _world_in_q.full():
            world_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            _world_in_q.put((world_rgb, wanted))

        if not _world_out_q.empty():
            raw_dets = _world_out_q.get()
            last_detections = DETECTION_TRACKER.update(raw_dets, frame_count)
        elif not wanted:
            DETECTION_TRACKER.reset()
            last_detections = []
        else:
            # No new YOLO output this tick — coast existing tracks one step.
            last_detections = DETECTION_TRACKER.coast(frame_count)

    # ------------------------------------------------------------------
    # 5. Compute continuous avoidance commands from the depth map
    #    Ground mask follows the visual horizon — as the airframe pitches
    #    nose-down for forward cruise, more of the frame is ground and the
    #    mask moves up so the avoider doesn't react to terrain.
    # ------------------------------------------------------------------
    ground_y_cam = _horizon_ground_mask_y(pitch_rad, cam_h, CAMERA_VFOV_RAD)
    avoid = compute_avoidance(depth_map, cam_w, cam_h, ground_y=ground_y_cam)

    # ------------------------------------------------------------------
    # 6. Hypervisor → ControlIntent → merge with avoidance veto
    #    The hypervisor reads the active command (mission file or live
    #    typed input) and produces a target intent. Avoidance can override
    #    forward speed, yaw, and altitude — unless the intent has opted
    #    out per-axis (turn owns yaw, takeoff/land own altitude) or is_force.
    # ------------------------------------------------------------------
    # Per-frame NCC tracker update. Runs unconditionally — when no executor
    # has seeded it, is_lost is True and update() is a fast no-op. When
    # seeded (by approach/orbit acquiring on a YOLO match), this is what
    # gives the executors fresh per-frame bbox without re-polling the model.
    if frame_bgr is not None:
        tk_found, tk_box = PIXEL_TRACKER.update(frame_bgr)
        tracked_box = tk_box if tk_found else None
    else:
        tracked_box = None

    # x, y masked: no GPS in real FPV. Only z (altitude / barometer-proxy) is used.
    ds = DroneState(
        x=0.0, y=0.0, z=altitude,
        yaw=yaw_rad, yaw_rate=yaw_vel, t=robot.getTime(),
        detections=last_detections,
        tracker=PIXEL_TRACKER,
        tracked_box=tracked_box,
        frame_bgr=frame_bgr,
    )
    intent = HYPERVISOR.step(ds)

    if intent.is_force:
        brake = 0.0; yaw_avoid = 0.0; roll_avoid = 0.0; climb_bias = 0.0
        # Drop the smoother to zero so a force command isn't fighting a
        # decaying dodge from the previous obstacle.
        roll_avoid_smoothed = 0.0
        yaw_avoid_smoothed  = 0.0
    else:
        brake      = avoid["brake_factor"] if intent.accept_brake       else 0.0
        # Both yaw and roll avoidance ride the same intent flag — the verb
        # opts into "let the avoider steer me" or it doesn't. Roll is the
        # dominant axis (heading-preserving strafe); yaw is a tiny bias.
        yaw_raw    = avoid["yaw_cmd"]      if intent.accept_yaw_avoid   else 0.0
        roll_raw   = avoid["roll_cmd"]     if intent.accept_yaw_avoid   else 0.0
        climb_bias = (avoid["climb_cmd"] * AVOID_CLIMB_GAIN
                      if intent.accept_climb_avoid else 0.0)

        # Temporal smoothing (EMA) + hard clamp. The raw centroid-driven roll
        # flips sign on noisy frames; smoothing keeps the dodge committed to
        # one side so the airframe slides past instead of oscillating into the
        # ground. The clamp bounds the worst-case bank.
        roll_avoid_smoothed = (AVOID_SMOOTH * roll_avoid_smoothed
                               + (1.0 - AVOID_SMOOTH) * roll_raw)
        yaw_avoid_smoothed  = (AVOID_SMOOTH * yaw_avoid_smoothed
                               + (1.0 - AVOID_SMOOTH) * yaw_raw)
        roll_avoid = float(np.clip(roll_avoid_smoothed,
                                   -AVOID_ROLL_CLAMP, AVOID_ROLL_CLAMP))
        yaw_avoid  = yaw_avoid_smoothed

        # Bank-authority cap. Some maneuvers (e.g. the high-altitude sweep) keep
        # avoidance ON but limit how hard it may bank — at altitude the ground in
        # view drove the avoider to ±3-4 roll and it oscillated into a flip. This
        # scales the dodge so it can still steer/brake but can't tip the airframe.
        # Default authority is 1.0 (no change) for every normal command.
        roll_avoid *= intent.avoid_authority
        yaw_avoid  *= intent.avoid_authority

    pitch_disturbance = intent.forward_speed * MISSION_FORWARD_PITCH * (1.0 - brake)
    yaw_disturbance   = (intent.yaw_rate * INTENT_YAW_GAIN
                         + yaw_avoid - AVOID_YAW_DAMPING * yaw_vel)
    # Executor strafe (orbit) + avoidance dodge share the roll axis.
    roll_disturbance  = roll_avoid + intent.roll_rate * INTENT_ROLL_GAIN
    target_altitude   = float(np.clip(intent.target_altitude + climb_bias, 0.1, 30.0))

    # ------------------------------------------------------------------
    # 7. Mavic 2 Pro stabilization PIDs (unchanged from reference)
    # ------------------------------------------------------------------
    roll_input  = K_ROLL_P  * np.clip(roll_rad,  -1.0, 1.0) + roll_vel  + roll_disturbance
    pitch_input = K_PITCH_P * np.clip(pitch_rad, -1.0, 1.0) + pitch_vel + pitch_disturbance
    yaw_input   = yaw_disturbance
    clamped_alt = np.clip(target_altitude - altitude + K_VERTICAL_OFFSET, -1.0, 1.0)
    vertical_input = K_VERTICAL_P * (clamped_alt ** 3)

    fl = K_VERTICAL_THRUST + vertical_input - roll_input + pitch_input - yaw_input
    fr = K_VERTICAL_THRUST + vertical_input + roll_input + pitch_input + yaw_input
    rl = K_VERTICAL_THRUST + vertical_input - roll_input - pitch_input + yaw_input
    rr = K_VERTICAL_THRUST + vertical_input + roll_input - pitch_input - yaw_input

    fl_motor.setVelocity( fl); fr_motor.setVelocity(-fr)
    rl_motor.setVelocity(-rl); rr_motor.setVelocity( rr)

    # ------------------------------------------------------------------
    # 8. Visualization + status print
    # ------------------------------------------------------------------
    if frame_bgr is None:
        continue

    status_lines = [
        "{}  {}".format("!FORCE!" if intent.is_force else " norm  ",
                        intent.status),
        "avoid: sev={:.2f} frac={:.3f} brk={:.2f} roll={:+.2f} yaw={:+.2f} "
        "raw_max={:3d} thr={}".format(
            avoid["max_danger"], avoid.get("danger_frac", 0.0),
            avoid["brake_factor"], avoid["roll_cmd"], avoid["yaw_cmd"],
            avoid.get("raw_max", 0), NEAR_THRESHOLD),
        "alt={:.2f}m (tgt={:.2f})  hdg={:.0f}°  yaw_rate={:+.2f} rad/s  "
        "pitch={:+.2f} ground_y={}".format(
            altitude, target_altitude, heading_deg, yaw_vel,
            pitch_rad, ground_y_cam),
    ]
    # Telemetry + detections bus for the GCS GUI. Assembling this is cheap
    # (a handful of numbers + a short list); the actual disk write happens on
    # the viz thread so the control loop stays clear.
    status_json = {
        "t":          round(robot.getTime(), 2),
        "alt":        round(float(altitude), 2),
        "target_alt": round(float(target_altitude), 2),
        "heading":    round(float(heading_deg), 1),
        "yaw_rate":   round(float(yaw_vel), 2),
        "sev":        round(float(avoid["max_danger"]), 2),
        "frac":       round(float(avoid.get("danger_frac", 0.0)), 3),
        "brake":      round(float(avoid["brake_factor"]), 2),
        "force":      bool(intent.is_force),
        "status":     intent.status,
        "detections": detections_to_json(last_detections, cam_w, cam_h),
    }

    # Off-thread render + write. The control loop never blocks on overlay
    # compositing, PNG encoding, or Windows file-lock retries (see _viz_worker).
    submit_viz(frame_bgr, avoid, depth_map, status_lines,
               last_detections, ground_y_cam, status=status_json)

    # Print to console every ~1s
    if frame_count % 30 == 1:
        print("[status] {} | {}".format(status_lines[0], status_lines[1]))

# Shutdown
_depth_in_q.put(None)
