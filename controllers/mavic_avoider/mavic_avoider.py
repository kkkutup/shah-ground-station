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

from models import load_models                  # YOLO-World + Depth Anything V2
from target_tracker import TargetTracker         # ~3-8 ms/frame pixel tracker
                                                 # — bridges the gap between
                                                 # Kimi calls with continuous
                                                 # per-frame visual lock.

# Local module — sits next to this file in the same controller directory.
from commands import Hypervisor, DroneState, Detection

from ultralytics import YOLOWorld

from controller import Robot

# =============================================================================
# CONFIGURATION
# =============================================================================

# ---- Mavic 2 Pro stabilization (reference Webots controller) ----
K_VERTICAL_THRUST = 68.5
K_VERTICAL_OFFSET = 0.6
K_VERTICAL_P      = 3.0
K_ROLL_P          = 50.0
K_PITCH_P         = 30.0

# ---- Mission ----
TARGET_ALTITUDE_INIT = 2.0     # cruise altitude (above box, below trees)
WARMUP_SECONDS       = 5.0     # let stabiliser reach altitude before we move
MISSION_FORWARD_PITCH = -1.5   # constant forward bias (negative = forward)

# ---- Depth-based avoidance ----
# Depth values are uint8 [0-255]. Higher = closer (Depth Anything V2 output
# is normalised so the brightest pixels are nearest the camera).
NEAR_THRESHOLD       = 110     # depth < this is "far enough, ignore"
                               # (raised from 80: the desert ground triggers
                               # constantly at 80 even at altitude 2m)
GROUND_MASK_FRAC     = 0.45    # ignore the bottom 45% of frame
                               # (raised from 0.30: at low altitude the floor
                               # extends well above the bottom 30%)
DEPTH_INPUT_SCALE    = 0.25    # downscale ratio fed to the depth model

# ---- Avoidance control gains ----
AVOID_YAW_GAIN       = 4.0     # max yaw_disturbance from avoidance vector
AVOID_YAW_DAMPING    = 1.5     # subtract this × yaw_rate from yaw command
                               # — kills the left-right oscillation when the
                               # drone yaws past the obstacle and overshoots
AVOID_BRAKE_MAX      = 0.6     # cap forward-speed reduction at 60% so the
                               # drone always retains 40% cruise speed —
                               # rotating in place doesn't get past obstacles
AVOID_CLIMB_GAIN     = 0.04    # m / step that target_altitude shifts when
                               # vertical avoidance is active
DEAD_AHEAD_BIAS      = 0.30    # if obstacle is within ±5% of frame center
                               # AND close, force this much lateral_offset
                               # to commit to a side (positive = act as if
                               # obstacle is on the right → yaw left)

# ---- Hypervisor / command system ----
INTENT_YAW_GAIN      = 1.5     # max yaw_disturbance from intent.yaw_rate=1
                               # (matches the reference controller's keyboard
                               # turn rate of ±1.3)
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

print("[mavic_avoider] Loading Depth Anything V2 + YOLO (informational)...")
yolo_model, depth_pipe = load_models()

print(f"[mavic_avoider] Loading YOLO-World ({WORLD_MODEL_NAME}) for look_for...")
try:
    world_model = YOLOWorld(WORLD_MODEL_NAME)
    # Pin to CPU. The depth model owns the GPU on this 4GB card; letting
    # ultralytics auto-select would put YOLO-World on cuda:0 too and OOM
    # the moment both are warmed up.
    world_model.to("cpu")
    print("[mavic_avoider] YOLO-World loaded on CPU.")
except Exception as _e:
    world_model = None
    print(f"[mavic_avoider] !! YOLO-World failed to load: {_e}\n"
          f"   look_for verb will be a no-op. Other verbs unaffected.")

print("[mavic_avoider] Models loaded. Initialising Webots devices.")

# =============================================================================
# WEBOTS DEVICE INIT
# =============================================================================

robot      = Robot()
basic_step = int(robot.getBasicTimeStep())

camera = robot.getDevice("camera")
camera.enable(32)
print(f"[mavic_avoider] camera: {camera.getWidth()}x{camera.getHeight()} @ 32 ms")

imu  = robot.getDevice("inertial unit");  imu.enable(basic_step)
gps  = robot.getDevice("gps");            gps.enable(basic_step)
gyro = robot.getDevice("gyro");           gyro.enable(basic_step)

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

# Single shared tracker. Lives across commands — when approach/orbit ends,
# the next one can re-acquire on the still-locked patch if applicable.
# Executors call ds.tracker.acquire() to seed and rely on the per-tick
# update() done in the main loop below.
TRACKER = TargetTracker()
print("[mavic_avoider] TargetTracker ready (CSRT-equivalent NCC tracker).")

# =============================================================================
# OBSTACLE AVOIDANCE — DEPTH-ONLY, CONTINUOUS PROPORTIONAL
# =============================================================================

def compute_avoidance(depth_map, target_w, target_h):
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
          max_danger    — float in [0, 1], normalised closeness of nearest obstacle
          centroid_xy   — (x, y) in target camera coords, for drawing the avoidance arrow
          danger_mask   — uint8 array same size as depth_map, the active obstacle pixels (for heatmap)
    """
    if depth_map is None:
        return {
            "yaw_cmd":      0.0,
            "climb_cmd":    0.0,
            "brake_factor": 0.0,
            "max_danger":   0.0,
            "centroid_xy":  None,
            "danger_mask":  None,
        }

    h_d, w_d = depth_map.shape

    # 1. Ground mask: zero out the bottom GROUND_MASK_FRAC of the frame.
    ground_y = int(h_d * (1.0 - GROUND_MASK_FRAC))
    masked = depth_map.copy()
    masked[ground_y:, :] = 0

    # 2. Threshold: keep only pixels closer than NEAR_THRESHOLD.
    #    Use the EXCESS over the threshold as the danger weight, so a pixel
    #    just barely above threshold contributes ~0, and a maxed-out pixel
    #    contributes (255 - NEAR_THRESHOLD).
    danger = np.where(masked >= NEAR_THRESHOLD,
                      masked.astype(np.float32) - NEAR_THRESHOLD,
                      0.0)

    total_weight = danger.sum()
    if total_weight < 1.0:   # nothing close enough
        return {
            "yaw_cmd":      0.0,
            "climb_cmd":    0.0,
            "brake_factor": 0.0,
            "max_danger":   0.0,
            "centroid_xy":  None,
            "danger_mask":  danger.astype(np.uint8),
        }

    # 3. Weighted centroid of the danger map.
    ys, xs = np.indices(danger.shape)
    cx_d = float((xs * danger).sum() / total_weight)
    cy_d = float((ys * danger).sum() / total_weight)

    # 4. Map back to camera-frame coords for visualisation.
    cx_t = cx_d * (target_w / w_d)
    cy_t = cy_d * (target_h / h_d)

    # 5. Lateral offset → yaw command.
    #    cx_t > target_w/2 (obstacle on RIGHT) → vertical_offset > 0.
    #    To DODGE we yaw LEFT (yaw_disturbance > 0 in the reference convention).
    #    So yaw_cmd = +lateral_offset, NOT -lateral_offset (was inverted).
    lateral_offset = (cx_t - target_w / 2.0) / (target_w / 2.0)   # ∈ [-1, 1]

    # Dead-ahead tiebreaker: if obstacle is essentially centred, we'd compute
    # near-zero yaw and just sit there rotating uselessly. Force a small bias
    # so the drone commits to one side. Only kicks in for genuinely close
    # obstacles (max_danger > 0.4) — far ones don't need a forced dodge.
    # We also need max_danger before this; compute it now.
    max_danger = float(danger.max() / max(1.0, 255.0 - NEAR_THRESHOLD))
    max_danger = min(max_danger, 1.0)

    if abs(lateral_offset) < 0.05 and max_danger > 0.4:
        lateral_offset = DEAD_AHEAD_BIAS

    # 6. Vertical offset → climb command.
    #    cy_t > target_h/2 means obstacle is in the LOWER half of the image
    #    (closer to ground/horizon). To dodge we want to CLIMB OVER it, so
    #    climb_cmd should be POSITIVE. Was inverted (caused continuous descent).
    vertical_offset = (cy_t - target_h / 2.0) / (target_h / 2.0)  # ∈ [-1, 1]
    # Don't ever auto-DESCEND for obstacles above us — descending is closer to
    # the ground anyway, so for tall obstacles we just yaw around.
    climb_cmd = max(0.0, vertical_offset) * max_danger

    return {
        # Multiply by max_danger so far obstacles barely affect the drone.
        "yaw_cmd":      lateral_offset * max_danger * AVOID_YAW_GAIN,
        "climb_cmd":    climb_cmd,
        "brake_factor": min(max_danger, AVOID_BRAKE_MAX),
        "max_danger":   max_danger,
        "centroid_xy":  (cx_t, cy_t),
        "danger_mask":  danger.astype(np.uint8),
    }


# =============================================================================
# VISUALIZATION HELPERS
# =============================================================================

def render_overlay(frame_bgr, avoid, depth_map, status_lines, detections=None):
    """
    Compose the live-view PNG: camera frame + heatmap + avoidance arrow +
    YOLO-World detections (when present) + HUD.
    """
    h, w = frame_bgr.shape[:2]
    out = frame_bgr.copy()

    # 1. Heatmap: upscale the depth_map to camera size and apply a colormap.
    if depth_map is not None:
        heat_src = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)
        # Show only pixels above NEAR_THRESHOLD; everything else stays dark.
        heat_src = np.where(heat_src >= NEAR_THRESHOLD, heat_src, 0).astype(np.uint8)
        # Mask the ground band on the overlay too.
        ground_y = int(h * (1.0 - GROUND_MASK_FRAC))
        heat_src[ground_y:, :] = 0
        if heat_src.max() > 0:
            heat_col = cv2.applyColorMap(heat_src, cv2.COLORMAP_JET)
            mask = (heat_src > 0).astype(np.float32)[..., None] * DRAW_HEATMAP_ALPHA
            out = (out * (1 - mask) + heat_col * mask).astype(np.uint8)

    # 2. Crosshair
    cx0, cy0 = w // 2, h // 2
    cv2.line(out, (cx0, 0), (cx0, h), (255, 255, 255), 1)
    cv2.line(out, (0, cy0), (w, cy0), (255, 255, 255), 1)

    # 3. Ground-mask line
    ground_y = int(h * (1.0 - GROUND_MASK_FRAC))
    cv2.line(out, (0, ground_y), (w, ground_y), (60, 60, 60), 1)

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
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"{det.label} {det.confidence:.2f}"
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


def write_view(img):
    """Atomic PNG write so feh / the viewer never see a half-written file."""
    cv2.imwrite("/tmp/mavic_view.tmp.png", img)
    os.replace("/tmp/mavic_view.tmp.png", "/tmp/mavic_view.png")


def write_raw(img):
    """Atomic write of the raw camera frame — no heatmap, no HUD.
    Consumed by the viewer's VLM visual queries (`/`-prefix in the entry box)
    so SmolVLM2 sees the actual scene instead of our colored overlays."""
    cv2.imwrite("/tmp/mavic_raw.tmp.png", img)
    os.replace("/tmp/mavic_raw.tmp.png", "/tmp/mavic_raw.png")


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

while robot.step(basic_step) != -1:
    frame_count += 1

    # ------------------------------------------------------------------
    # 1. Sensors
    # ------------------------------------------------------------------
    roll_rad, pitch_rad, yaw_rad = imu.getRollPitchYaw()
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
    # 3. Camera gimbal (clamped to ±0.5 rad — Webots motor limit)
    # ------------------------------------------------------------------
    camera_roll_motor.setPosition( float(np.clip(-0.115 * roll_vel,  -0.5, 0.5)))
    camera_pitch_motor.setPosition(float(np.clip(-0.100 * pitch_vel, -0.5, 0.5)))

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
    # 4b. YOLO-World detector — only fed when an active command needs it.
    #     Hypervisor.requested_classes() returns [] for everything except
    #     look_for, so the detector idles and uses no GPU when not needed.
    # ------------------------------------------------------------------
    if world_model is not None and frame_bgr is not None:
        wanted = HYPERVISOR.requested_classes()
        if wanted and not _world_in_q.full():
            world_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            _world_in_q.put((world_rgb, wanted))
        if not _world_out_q.empty():
            last_detections = _world_out_q.get()
        elif not wanted:
            # No verb wants detections — drop stale ones so look_for starts clean.
            last_detections = []

    # ------------------------------------------------------------------
    # 5. Compute continuous avoidance commands from the depth map
    # ------------------------------------------------------------------
    avoid = compute_avoidance(depth_map, cam_w, cam_h)

    # ------------------------------------------------------------------
    # 6. Hypervisor → ControlIntent → merge with avoidance veto
    #    The hypervisor reads the active command (mission file or live
    #    typed input) and produces a target intent. Avoidance can override
    #    forward speed, yaw, and altitude — unless the intent has opted
    #    out per-axis (turn owns yaw, takeoff/land own altitude) or is_force.
    # ------------------------------------------------------------------
    # Per-frame tracker update. Runs unconditionally — when no executor has
    # seeded it, tracker.is_lost is True and update() is a fast no-op. When
    # seeded (by approach/orbit acquiring on a YOLO match), this is what
    # gives the executors fresh per-frame bbox without re-polling the model.
    if frame_bgr is not None:
        tk_found, tk_box = TRACKER.update(frame_bgr)
        tracked_box = tk_box if tk_found else None
    else:
        tracked_box = None

    ds = DroneState(
        x=gps.getValues()[0], y=gps.getValues()[1], z=altitude,
        yaw=yaw_rad, yaw_rate=yaw_vel, t=robot.getTime(),
        detections=last_detections,
        tracker=TRACKER,
        tracked_box=tracked_box,
        frame_bgr=frame_bgr,
    )
    intent = HYPERVISOR.step(ds)

    if intent.is_force:
        brake = 0.0; yaw_avoid = 0.0; climb_bias = 0.0
    else:
        brake      = avoid["brake_factor"] if intent.accept_brake       else 0.0
        yaw_avoid  = avoid["yaw_cmd"]      if intent.accept_yaw_avoid   else 0.0
        climb_bias = (avoid["climb_cmd"] * AVOID_CLIMB_GAIN
                      if intent.accept_climb_avoid else 0.0)

    pitch_disturbance = intent.forward_speed * MISSION_FORWARD_PITCH * (1.0 - brake)
    yaw_disturbance   = (intent.yaw_rate * INTENT_YAW_GAIN
                         + yaw_avoid - AVOID_YAW_DAMPING * yaw_vel)
    roll_disturbance  = 0.0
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
        "avoid: danger={:.2f} brake={:.2f} yaw={:+.2f} climb={:+.2f}".format(
            avoid["max_danger"], avoid["brake_factor"],
            avoid["yaw_cmd"], avoid["climb_cmd"]),
        "alt={:.2f}m (tgt={:.2f})  hdg={:.0f}°  yaw_rate={:+.2f} rad/s".format(
            altitude, target_altitude, heading_deg, yaw_vel),
    ]
    overlay = render_overlay(frame_bgr, avoid, depth_map, status_lines,
                             detections=last_detections)
    write_view(overlay)
    write_raw(frame_bgr)   # clean copy for the VLM

    # Print to console every ~1s
    if frame_count % 30 == 1:
        print("[status] {} | {}".format(status_lines[0], status_lines[1]))

# Shutdown
_depth_in_q.put(None)
