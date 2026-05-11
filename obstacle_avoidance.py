"""
Real-Time Obstacle Detection & Avoidance Pathing
=================================
A single-file, off-the-shelf implementation using:
    - OpenCV (webcam + visualization)
    - Ultralytics (YOLO11 object detection)
    - Hugging Face Transformers (Depth Anything V2 depth estimation)

Data Flow:
----------
1. Webcam Feed (BGR) → RGB
2. YOLO11 → 2D bounding boxes (every frame)
3. Depth Anything V2 → depth map (async, background thread)
4. IoU Tracker → stable object tracks across frames
5. Threat Scorer → ranks obstacles by danger (closeness × size × position)
6. Finite State Machine → decides drone behaviour (CRUISE, AVOID, etc.)
7. Virtual Potential Field → avoidance vector (weighted by threat scores)
8. Bezier Path → projected flight path from avoidance vector
9. Visualisation → boxes, vectors, path, FSM state, threat scores

Controls:
---------
    Press 'q' to quit the application.
"""

import os

# Reduce CUDA allocator fragmentation on small (≤4GB) cards. Must be set
# BEFORE torch is imported; setdefault keeps a caller-provided value intact.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import torch
import threading
import queue
from ultralytics import YOLOWorld
from transformers import pipeline
from PIL import Image


# =============================================================================
# CONFIGURATION
# =============================================================================

# ---- Potential Field ----
REPULSION_GAIN = 800.0
DEPTH_THRESHOLD = 50.0   # uint8: values BELOW this ignored (too far)

# ---- Depth Model ----
DEPTH_SCALE = 0.25        # 160x120 input → ~35ms GPU

# ---- YOLO ----
# Bumped from 0.15 → 0.40 to suppress the wave of hallucinated detections
# YOLO11-nano produces on outdoor / synthetic scenes (windmills get classified
# as "umbrella", manor walls as "stop sign", etc.).
YOLO_CONFIDENCE = 0.40

# ---- Depth Sampling ----
DEPTH_SAMPLE_RADIUS = 6   # median filter region around centroid

# ---- Tracker ----
TRACK_COAST_FRAMES = 5    # frames to keep lost tracks alive
IOU_MATCH_THRESHOLD = 0.3

# ---- Steering ----
STEER_THRESHOLD = 0.10
CENTER_DEADZONE_X = 30
CENTER_DEADZONE_Y = 30

# ---- Threat Scorer ----
# Weights for the threat score formula:
#   threat = w_closeness * closeness
#          + w_size      * box_area / frame_area
#          + w_headon    * (1 - |lateral_offset| / half_width)
#          + w_age       * min(track_age / 30, 1.0)
THREAT_W_CLOSENESS = 0.50
THREAT_W_SIZE      = 0.10
THREAT_W_HEADON    = 0.30
THREAT_W_AGE       = 0.10
# Objects with threat score above this are considered "dangerous".
# Lowered from 0.30 → 0.20 so distant detections still trigger an evasion.
THREAT_DANGER_THRESHOLD = 0.20

# ---- Finite State Machine ----
# The drone operates in one of these states:
#   CRUISE           – fly straight, normal flight
#   AVOID_LEFT       – committed leftward turn
#   AVOID_RIGHT      – committed rightward turn
#   CLIMB            – committed upward move
#   DESCEND          – committed downward move
#   EMERGENCY_STOP   – obstacle too close, hover and reassess

# How many consecutive frames the primary threat must exceed the danger
# threshold before entering an avoidance state.
# Lowered from 3 → 2 so the drone commits to a dodge faster.
FSM_ENGAGE_FRAMES = 2
# How many frames to STAY in an avoidance state AFTER the threat drops
# below threshold.  Prevents oscillation.
# Bumped from 8 → 24: with yaw-based avoidance, the drone needs more time
# to actually rotate past the obstacle before resuming the cruise heading.
FSM_HYSTERESIS_FRAMES = 24
# How close (uint8 depth value) an obstacle must be to trigger EMERGENCY_STOP.
FSM_EMERGENCY_CLOSENESS = 220   # ~86% closeness

# ---- Path Planning ----
PATH_WAYPOINTS = 30
PATH_MAX_OFFSET_X = 220.0
PATH_MAX_OFFSET_Y = 100.0

# ---- Display ----
SHOW_FPS = True
WEBCAM_INDEX = 0

# ---- Detection model ----
# YOLO-World replaces YOLO11n: it's open-vocabulary, so we get the classes we
# actually care about ("windmill", "tree", "pole") instead of COCO surrogates
# ("umbrella", "stop sign"). The model runs on CPU because a 4GB GPU does not
# have room for both Depth Anything V2 and YOLO once the desktop is loaded.
YOLO_MODEL_NAME = "yolov8s-world.pt"
YOLO_DEVICE = "cpu"
# Vocabulary the detector is locked to at load time. Add classes here if the
# environment grows (e.g. "drone", "car", "person" for mixed scenes).
YOLO_CLASSES = [
    "car", "truck", "bus", "person",
    "windmill", "wind turbine",
    "tree", "pole", "lamp post",
    "building", "house", "wall",
    "rock", "fence",
]

DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
# fp16 on the GPU roughly halves the depth model's VRAM footprint and is
# enough to fit alongside other processes on a 4GB card. Falls back to fp32
# on CPU if CUDA is unavailable.
DEPTH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
# ---- OSD (On-Screen Display) ----
# Stick overlay circle radius (pixels).
OSD_STICK_RADIUS = 55
# Margin from frame edge to stick centre.
OSD_STICK_MARGIN = 80
# Background opacity (0-1, where 1 = fully opaque).
OSD_BG_ALPHA = 0.35
# Compass tape height (pixels).
OSD_COMPASS_HEIGHT = 36
# Compass tape width (full frame or less).
OSD_COMPASS_WIDTH_FRAC = 1.0

# ---- Artificial Horizon ----
HORIZON_WIDTH = 140
HORIZON_HEIGHT = 80
HORIZON_MAX_ROLL_DEG = 30.0
HORIZON_MAX_PITCH_DEG = 20.0

# ---- Hover Micro-Adjustments (simulated wind + PD stabilizer) ----
WIND_CHANGE_INTERVAL = 35
WIND_MAX_FORCE = 12.0       # degrees of tilt from wind (stronger gusts)
WIND_SMOOTH_FACTOR = 0.03   # lerp factor toward wind target
STAB_P_GAIN = 0.35          # proportional correction gain (strong centering)
STAB_D_GAIN = 0.12          # derivative damping gain


# =============================================================================
# 1. MODEL LOADING
# =============================================================================

def load_models():
    # YOLO-World on CPU. set_classes() bakes a text-prompt vocabulary into
    # the model so result.boxes.cls indexes into YOLO_CLASSES directly —
    # the predict() return then carries the labels we asked for, not COCO.
    print(f"[INFO] Loading YOLO-World ({YOLO_MODEL_NAME}) on {YOLO_DEVICE}...")
    yolo_model = YOLOWorld(YOLO_MODEL_NAME)
    yolo_model.set_classes(YOLO_CLASSES)
    yolo_model.to(YOLO_DEVICE)

    depth_device_id = 0 if torch.cuda.is_available() else -1
    depth_device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading Depth Anything V2 on {depth_device_str} "
          f"(dtype={DEPTH_DTYPE})...")
    # `dtype` is the newer transformers kwarg; older versions only accept
    # `torch_dtype`. Try the new one first and fall back.
    try:
        depth_pipe = pipeline(
            task="depth-estimation",
            model=DEPTH_MODEL_NAME,
            device=depth_device_id,
            dtype=DEPTH_DTYPE,
        )
    except TypeError:
        depth_pipe = pipeline(
            task="depth-estimation",
            model=DEPTH_MODEL_NAME,
            device=depth_device_id,
            torch_dtype=DEPTH_DTYPE,
        )

    print("[INFO] Models loaded successfully.")
    return yolo_model, depth_pipe


# =============================================================================
# 2. IoU TRACKER
# =============================================================================

def box_iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def sample_depth_region(depth_map, cx, cy, radius):
    dh, dw = depth_map.shape[:2]
    x1, x2 = max(int(cx) - radius, 0), min(int(cx) + radius + 1, dw)
    y1, y2 = max(int(cy) - radius, 0), min(int(cy) + radius + 1, dh)
    return float(np.median(depth_map[y1:y2, x1:x2]))


def update_tracks(tracked, detections, frame_count):
    track_boxes = [t["box"] for t in tracked]
    det_boxes = [d["box"] for d in detections]

    matched_ti = set()
    matched_di = set()

    if track_boxes and det_boxes:
        for di, dbox in enumerate(det_boxes):
            best_iou, best_ti = IOU_MATCH_THRESHOLD, -1
            for ti, tbox in enumerate(track_boxes):
                if ti in matched_ti:
                    continue
                iou = box_iou(dbox, tbox)
                if iou > best_iou:
                    best_iou, best_ti = iou, ti
            if best_ti >= 0:
                matched_ti.add(best_ti)
                matched_di.add(di)
                d = detections[di]
                t = tracked[best_ti]
                for key in ("box", "centroid_x", "centroid_y", "depth", "class_name"):
                    t[key] = d[key]
                t["last_seen"] = frame_count

    active = []
    for ti, t in enumerate(tracked):
        if ti in matched_ti:
            active.append(t)
        elif frame_count - t["last_seen"] < TRACK_COAST_FRAMES:
            active.append(t)

    for di, d in enumerate(detections):
        if di not in matched_di:
            active.append({
                "box": d["box"],
                "centroid_x": d["centroid_x"],
                "centroid_y": d["centroid_y"],
                "depth": d["depth"],
                "class_name": d["class_name"],
                "age": frame_count,
                "last_seen": frame_count,
            })

    return active


# =============================================================================
# 3. THREAT SCORER
# =============================================================================

def score_threats(tracked_objects, frame_width, frame_height, frame_count):
    """
    Rank every tracked object by how dangerous it is to the drone.

    Returns a list of dicts (sorted highest-threat first).  Each dict adds
    'threat_score', 'closeness', 'box_area_frac', 'headon_factor' to the
    original track data so the FSM and visualisation can use them.
    """
    cx_frame = frame_width / 2.0
    half_w = frame_width / 2.0
    frame_area = frame_width * frame_height

    scored = []
    for t in tracked_objects:
        depth_raw = t["depth"]
        if depth_raw < DEPTH_THRESHOLD:
            continue

        closeness = depth_raw / 255.0

        x1, y1, x2, y2 = t["box"]
        box_area = max(0.0, (x2 - x1) * (y2 - y1))
        box_area_frac = box_area / frame_area

        lateral_offset = abs(t["centroid_x"] - cx_frame)
        headon = 1.0 - min(lateral_offset / half_w, 1.0)

        track_age = min((frame_count - t["age"]) / 30.0, 1.0)

        # Size term: previously `box_area_frac * 100`, which let a single big
        # bounding box (e.g. 25% of frame) contribute 2.5+ to the score and
        # drown out everything else. Now saturates at 1.0 when the box covers
        # 10% of the frame, so size never dominates closeness/head-on geometry.
        size_factor = min(box_area_frac * 10.0, 1.0)

        threat = (
            THREAT_W_CLOSENESS * closeness +
            THREAT_W_SIZE      * size_factor +
            THREAT_W_HEADON    * headon +
            THREAT_W_AGE       * track_age
        )
        # Hard cap: each component is in [0,1] and weights sum to 1, so the
        # raw threat is in [0,1]. Clamp defensively in case future changes
        # break that invariant.
        threat = min(threat, 1.0)

        scored.append({
            **t,
            "threat_score": threat,
            "closeness": closeness,
            "box_area_frac": box_area_frac,
            "headon_factor": headon,
        })

    scored.sort(key=lambda x: x["threat_score"], reverse=True)
    return scored


# =============================================================================
# 4. FINITE STATE MACHINE
# =============================================================================

# Valid states and the transitions between them.
FSM_STATES = {"CRUISE", "AVOID_LEFT", "AVOID_RIGHT", "CLIMB",
              "DESCEND", "EMERGENCY_STOP"}


def fsm_update(current_state, danger_counter, clear_counter,
               primary_threat, frame_width, frame_height):
    """
    Decide the next FSM state.

    Parameters
    ----------
    current_state : str
    danger_counter : int  — consecutive frames danger threshold exceeded
    clear_counter  : int  — consecutive frames threat below threshold
    primary_threat : dict or None  — the #1 ranked threat
    frame_width, frame_height : int

    Returns
    -------
    next_state : str
    danger_counter : int
    clear_counter : int
    reason : str  — human-readable explanation of the transition
    """
    next_state = current_state
    reason = ""

    cx = frame_width / 2.0

    # Determine whether we are in danger right now.
    in_danger = (
        primary_threat is not None and
        primary_threat["threat_score"] >= THREAT_DANGER_THRESHOLD
    )

    # Emergency check: very close obstacle filling a large portion of the frame.
    if primary_threat is not None:
        if primary_threat["depth"] >= FSM_EMERGENCY_CLOSENESS:
            if next_state != "EMERGENCY_STOP":
                reason = "Obstacle extremely close, emergency stop"
            return "EMERGENCY_STOP", 0, 0, reason

    # Danger / clear counters.
    if in_danger:
        danger_counter += 1
        clear_counter = 0
    else:
        danger_counter = max(0, danger_counter - 1)
        clear_counter += 1

    if current_state == "CRUISE":
        # Need both: enough danger frames AND a current threat to evade.
        # primary_threat can be None on a frame where YOLO blinks out, even
        # though danger_counter is still high from prior frames.
        if danger_counter >= FSM_ENGAGE_FRAMES and primary_threat is not None:
            px, py = primary_threat["centroid_x"], primary_threat["centroid_y"]
            dx = px - cx

            if abs(dx) < CENTER_DEADZONE_X * 2:
                # Obstacle dead ahead — pick a side based on secondary threats
                # or default to right.
                if dx > 0:
                    next_state = "AVOID_LEFT"
                else:
                    next_state = "AVOID_RIGHT"
                reason = "Obstacle dead ahead, evading"
            elif dx > 0:
                next_state = "AVOID_LEFT"
                reason = "Obstacle on right, avoiding left"
            else:
                next_state = "AVOID_RIGHT"
                reason = "Obstacle on left, avoiding right"

    elif current_state in ("AVOID_LEFT", "AVOID_RIGHT"):
        if clear_counter >= FSM_HYSTERESIS_FRAMES:
            next_state = "CRUISE"
            reason = "Path clear, resuming cruise"

    elif current_state in ("CLIMB", "DESCEND"):
        if clear_counter >= FSM_HYSTERESIS_FRAMES:
            next_state = "CRUISE"
            reason = "Path clear, resuming cruise"

    elif current_state == "EMERGENCY_STOP":
        if clear_counter >= FSM_HYSTERESIS_FRAMES * 2:
            next_state = "CRUISE"
            reason = "Emergency cleared, resuming cruise"

    return next_state, danger_counter, clear_counter, reason


def fsm_steering_bias(state, avoidance_x, avoidance_y):
    """
    Modify the raw avoidance vector based on the FSM state.
    Returns (biased_x, biased_y).

    When the FSM commits to a direction, we amplify that component and
    suppress the opposite to prevent conflicting forces from flipping the
    decision mid-manoeuvre.
    """
    if state == "CRUISE":
        return avoidance_x, avoidance_y

    if state == "AVOID_LEFT":
        # Amplify leftward push, kill rightward push.
        biased_x = min(avoidance_x, 0.0) * 1.5
        return max(biased_x, -1.0), avoidance_y

    if state == "AVOID_RIGHT":
        biased_x = max(avoidance_x, 0.0) * 1.5
        return min(biased_x, 1.0), avoidance_y

    if state == "CLIMB":
        biased_y = max(avoidance_y, 0.0) * 1.5
        return avoidance_x, min(biased_y, 1.0)

    if state == "DESCEND":
        biased_y = min(avoidance_y, 0.0) * 1.5
        return avoidance_x, max(biased_y, -1.0)

    if state == "EMERGENCY_STOP":
        return 0.0, 0.0

    return avoidance_x, avoidance_y


# =============================================================================
# 5. VIRTUAL POTENTIAL FIELD
# =============================================================================

def compute_avoidance_vector(detections, frame_width, frame_height):
    center_x = frame_width / 2.0
    center_y = frame_height / 2.0

    total_force_x = 0.0
    total_force_y = 0.0
    forces = []

    for det in detections:
        cx, cy = det["centroid_x"], det["centroid_y"]
        depth_raw = det["depth"]

        if depth_raw < DEPTH_THRESHOLD:
            continue

        closeness = depth_raw / 255.0

        delta_x = cx - center_x
        delta_y = cy - center_y

        if abs(delta_x) < CENTER_DEADZONE_X:
            delta_x = 0.0
        if abs(delta_y) < CENTER_DEADZONE_Y:
            delta_y = 0.0

        direction_x = -np.sign(delta_x) if delta_x != 0 else 0
        direction_y = -np.sign(delta_y) if delta_y != 0 else 0

        magnitude = closeness * REPULSION_GAIN
        force_x = direction_x * (magnitude / frame_width)
        force_y = direction_y * (magnitude / frame_height)

        draw_scale = 150.0 * closeness
        end_x = cx + direction_x * draw_scale
        end_y = cy + direction_y * draw_scale

        forces.append({
            "start_x": int(cx), "start_y": int(cy),
            "end_x": int(end_x), "end_y": int(end_y),
            "force_x": force_x, "force_y": force_y,
            "magnitude": np.sqrt(force_x ** 2 + force_y ** 2),
        })

        total_force_x += force_x
        total_force_y += force_y

    horizontal_vector = np.clip(total_force_x, -1.0, 1.0)
    vertical_vector = np.clip(total_force_y, -1.0, 1.0)

    return horizontal_vector, vertical_vector, forces


# =============================================================================
# 6. PATH PLANNING
# =============================================================================

def trace_avoidance_path(w, h, avoidance_x, avoidance_y):
    start_x = w / 2.0
    start_y = h - 20.0
    forward_reach = h * 0.65

    offset_x = avoidance_x * PATH_MAX_OFFSET_X
    offset_y = avoidance_y * PATH_MAX_OFFSET_Y

    ctrl_x = start_x + offset_x * 0.45
    ctrl_y = start_y - forward_reach * 0.50 + offset_y * 0.35
    end_x = start_x + offset_x
    end_y = start_y - forward_reach + offset_y

    waypoints = []
    for i in range(PATH_WAYPOINTS):
        t = i / (PATH_WAYPOINTS - 1)
        x = (1 - t) ** 2 * start_x + 2 * (1 - t) * t * ctrl_x + t ** 2 * end_x
        y = (1 - t) ** 2 * start_y + 2 * (1 - t) * t * ctrl_y + t ** 2 * end_y
        waypoints.append((
            int(np.clip(x, 10.0, w - 10.0)),
            int(np.clip(y, 10.0, h - 80.0)),
        ))
    return waypoints


# =============================================================================
# 7. OSD DRAWING FUNCTIONS
# =============================================================================

def _draw_transparent_rect(frame, x1, y1, x2, y2, color, alpha):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def draw_stick_overlay(frame, cx, cy, x_val, y_val, label):
    r = OSD_STICK_RADIUS
    x1, y1 = cx - r - 8, cy - r - 8
    x2, y2 = cx + r + 8, cy + r + 8

    _draw_transparent_rect(frame, x1, y1, x2, y2, (0, 0, 0), OSD_BG_ALPHA)
    cv2.circle(frame, (cx, cy), r, (80, 80, 80), 2, cv2.LINE_AA)

    # Crosshair
    cv2.line(frame, (cx - r, cy), (cx + r, cy), (60, 60, 60), 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - r), (cx, cy + r), (60, 60, 60), 1, cv2.LINE_AA)

    # Dot: x = right/left, y = screen-Y-flipped
    dx = int(np.clip(x_val, -1.0, 1.0) * r * 0.8)
    dy = int(-np.clip(y_val, -1.0, 1.0) * r * 0.8)
    cv2.circle(frame, (cx + dx, cy + dy), 8, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + dx, cy + dy), 8, (0, 180, 180), 2, cv2.LINE_AA)

    cv2.putText(frame, label, (cx - 8, cy + r + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)


def draw_compass(frame, heading_deg):
    h, w = frame.shape[:2]
    tape_y = 2
    tape_h = OSD_COMPASS_HEIGHT
    tape_w = int(w * OSD_COMPASS_WIDTH_FRAC)

    _draw_transparent_rect(frame, 0, tape_y, tape_w, tape_y + tape_h,
                           (0, 0, 0), OSD_BG_ALPHA)

    cx = w // 2
    tri_pts = np.array([[cx, tape_y + tape_h - 2],
                         [cx - 6, tape_y + tape_h + 8],
                         [cx + 6, tape_y + tape_h + 8]], np.int32)
    cv2.fillPoly(frame, [tri_pts], (0, 255, 255))

    cardinal = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S",
                225: "SW", 270: "W", 315: "NW", 360: "N"}
    pixels_per_deg = tape_w / 120.0

    for deg, name in cardinal.items():
        rel = (deg - heading_deg + 360 + 180) % 360 - 180
        px = int(cx + rel * pixels_per_deg)
        if 30 < px < w - 30:
            tick_h = 12 if deg % 90 == 0 else 8 if deg % 45 == 0 else 4
            cv2.line(frame, (px, tape_y + tape_h - tick_h),
                     (px, tape_y + tape_h), (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, name, (px - 12, tape_y + tape_h - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

    hdg_text = f"{int(heading_deg) % 360:03d}"
    cv2.putText(frame, hdg_text, (cx - 22, tape_y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)


def draw_artificial_horizon(frame, cx, cy, roll_deg, pitch_deg):
    hw = HORIZON_WIDTH // 2
    hh = HORIZON_HEIGHT // 2
    x1, y1 = cx - hw, cy - hh
    x2, y2 = cx + hw, cy + hh

    cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (20, 20, 20), -1)

    pitch_offset = int(np.clip(pitch_deg / HORIZON_MAX_PITCH_DEG * hh, -hh, hh))
    horizon_y = cy + pitch_offset
    angle_rad = np.radians(roll_deg)

    half_line = int(hw * 1.5)
    line_dx = int(half_line * np.cos(angle_rad))
    line_dy = int(half_line * np.sin(angle_rad))
    hx1, hy1 = cx - line_dx, horizon_y - line_dy
    hx2, hy2 = cx + line_dx, horizon_y + line_dy

    mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    overlay = frame.copy()
    sky_pts = np.array([[x1, y1], [x2, y1], [hx2, hy2], [hx1, hy1]], np.int32)
    cv2.fillPoly(overlay, [sky_pts], (80, 120, 180))
    ground_pts = np.array([[hx1, hy1], [hx2, hy2], [x2, y2], [x1, y2]], np.int32)
    cv2.fillPoly(overlay, [ground_pts], (60, 80, 40))
    frame[:] = np.where(mask[:, :, None] == 255, overlay, frame)

    cv2.line(frame, (hx1, hy1), (hx2, hy2), (255, 255, 255), 2, cv2.LINE_AA)

    # Tick marks on horizon line
    tick_spacing = hw // 4
    for i in range(-4, 5):
        if i == 0:
            continue
        tx = cx + int(i * tick_spacing * np.cos(angle_rad))
        ty = horizon_y + int(i * tick_spacing * np.sin(angle_rad))
        if x1 <= tx <= x2 and y1 <= ty <= y2:
            tick_len = 5 if i % 2 == 0 else 3
            cv2.line(frame,
                     (tx - int(tick_len * np.sin(angle_rad)),
                      ty + int(tick_len * np.cos(angle_rad))),
                     (tx + int(tick_len * np.sin(angle_rad)),
                      ty - int(tick_len * np.cos(angle_rad))),
                     (255, 255, 255), 1, cv2.LINE_AA)

    cv2.drawMarker(frame, (cx, cy), (0, 255, 0),
                   cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1),
                  (100, 100, 100), 1, cv2.LINE_AA)

    cv2.putText(frame, f"R:{roll_deg:+.0f}", (x1, y2 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"P:{pitch_deg:+.0f}", (cx - 16, y2 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)


# =============================================================================
# 8. HOVER MICRO-ADJUSTMENTS (simulated wind + PD stabilizer)
# =============================================================================

def init_wind_state():
    return {
        "target_roll": 0.0,
        "target_pitch": 0.0,
        "wind_roll": 0.0,
        "wind_pitch": 0.0,
        "prev_err_roll": 0.0,
        "prev_err_pitch": 0.0,
        "change_counter": 0,
    }


def update_wind_stabilizer(ws):
    ws["change_counter"] += 1
    if ws["change_counter"] >= WIND_CHANGE_INTERVAL:
        ws["change_counter"] = 0
        ws["target_roll"] = np.random.uniform(-WIND_MAX_FORCE, WIND_MAX_FORCE)
        ws["target_pitch"] = np.random.uniform(-WIND_MAX_FORCE * 0.5,
                                                WIND_MAX_FORCE * 0.5)
    ws["wind_roll"] += (ws["target_roll"] - ws["wind_roll"]) * WIND_SMOOTH_FACTOR
    ws["wind_pitch"] += (ws["target_pitch"] - ws["wind_pitch"]) * WIND_SMOOTH_FACTOR


# =============================================================================
# 9. MAIN LOOP
# =============================================================================

def main():
    yolo_model, depth_pipe = load_models()

    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open webcam index {WEBCAM_INDEX}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps = 0.0
    prev_time = cv2.getTickCount()

    depth_map = None
    sw = sh = dh = dw = 0
    frame_count = 0
    tracked_objects = []

    # FSM state (persists across frames).
    fsm_state = "CRUISE"
    fsm_danger_counter = 0
    fsm_clear_counter = 0
    fsm_reason = "Initialising"

    # Wind/hover micro-adjustment state.
    wind_state = init_wind_state()

    print("[INFO] Starting video loop. Press 'q' to exit.")

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            print("[WARN] Frame capture failed. Retrying...")
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]

        # =====================================
        # ASYNC DEPTH (background thread, non-blocking after first frame)
        # =====================================
        if not hasattr(main, '_depth_job'):
            main._depth_job = {
                "frame": None, "result": None,
                "lock": threading.Lock(), "pending": False,
            }

        depth_state = main._depth_job

        def _run_depth_once(img):
            return np.array(depth_pipe(Image.fromarray(img))["depth"])

        small_w = int(w * DEPTH_SCALE)
        small_h = int(h * DEPTH_SCALE)
        sw, sh = small_w, small_h
        frame_small = cv2.resize(frame_rgb, (small_w, small_h),
                                 interpolation=cv2.INTER_AREA)

        with depth_state["lock"]:
            if not depth_state["pending"]:
                depth_state["pending"] = True
                depth_state["frame"] = frame_small.copy()
                t = threading.Thread(
                    target=lambda: depth_state.update(
                        {"result": _run_depth_once(depth_state["frame"]),
                         "pending": False}
                    ), daemon=True)
                t.start()

        if depth_state["result"] is not None:
            depth_map = depth_state["result"]
            dh, dw = depth_map.shape[:2]

        if depth_map is None:
            frame_count += 1
            cv2.imshow("Obstacle Detection & Avoidance", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        # =====================================
        # YOLO DETECTION (every frame)
        # =====================================
        results = yolo_model(frame_rgb, verbose=False, conf=YOLO_CONFIDENCE)
        result = results[0]

        detections = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)

            for box, cls_idx in zip(boxes, classes):
                x1, y1, x2, y2 = box
                cx_frame = (x1 + x2) / 2.0
                cy_frame = (y1 + y2) / 2.0

                cx_depth = int((cx_frame / w) * dw)
                cy_depth = int((cy_frame / h) * dh)
                cx_depth = np.clip(cx_depth, 0, dw - 1)
                cy_depth = np.clip(cy_depth, 0, dh - 1)

                depth_value = sample_depth_region(
                    depth_map, cx_depth, cy_depth, DEPTH_SAMPLE_RADIUS)

                detections.append({
                    "box": (float(x1), float(y1), float(x2), float(y2)),
                    "centroid_x": cx_frame,
                    "centroid_y": cy_frame,
                    "depth": depth_value,
                    "class_name": result.names.get(cls_idx, "object"),
                })

        # =====================================
        # TRACKER → THREAT SCORER → FSM → POTENTIAL FIELD → PATH
        # =====================================
        tracked_objects = update_tracks(tracked_objects, detections, frame_count)

        # Build dicts for the potential field (backward-compatible keys).
        tracked_dets = [
            {k: v for k, v in t.items()
             if k in ("centroid_x", "centroid_y", "depth", "class_name")}
            for t in tracked_objects
        ]

        # ---- Threat Scorer ----
        scored_threats = score_threats(
            tracked_objects, w, h, frame_count)
        primary_threat = scored_threats[0] if scored_threats else None

        # ---- FSM Update ----
        fsm_state, fsm_danger_counter, fsm_clear_counter, fsm_reason = \
            fsm_update(fsm_state, fsm_danger_counter, fsm_clear_counter,
                       primary_threat, w, h)

        # ---- Potential Field (from tracked objects) ----
        avoidance_x, avoidance_y, forces = compute_avoidance_vector(
            tracked_dets, w, h)

        # ---- FSM Steering Bias ----
        biased_x, biased_y = fsm_steering_bias(
            fsm_state, avoidance_x, avoidance_y)

        # ---- Steering Command (uses biased vector) ----
        is_avoiding = (fsm_state != "CRUISE" and
                       fsm_state != "EMERGENCY_STOP")

        # Command label for display.
        if fsm_state == "EMERGENCY_STOP":
            command = "EMERGENCY STOP"
        elif fsm_state == "CRUISE":
            command = "FLY STRAIGHT"
        else:
            # Use the biased vector for command text.
            cmd_parts = []
            if abs(biased_y) > STEER_THRESHOLD:
                cmd_parts.append("FLY UP" if biased_y > 0 else "FLY DOWN")
            if abs(biased_x) > STEER_THRESHOLD:
                cmd_parts.append("TURN RIGHT" if biased_x > 0 else "TURN LEFT")
            command = " + ".join(cmd_parts) if cmd_parts else "FLY STRAIGHT"

        # =====================================
        # DRAWING
        # =====================================

        # ---- Tracked Objects (boxes + labels + threat scores) ----
        for t in scored_threats:
            x1, y1, x2, y2 = t["box"]
            cx_frame = t["centroid_x"]
            cy_frame = t["centroid_y"]
            depth_value = t["depth"]
            class_name = t["class_name"]
            threat = t.get("threat_score", 0.0)

            coasting = (frame_count - t["last_seen"]) > 0

            # Box colour: red if primary threat, orange if coasting, green otherwise.
            is_primary = (
                primary_threat is not None and
                t["box"] == primary_threat["box"]
            )
            if is_primary and threat >= THREAT_DANGER_THRESHOLD:
                box_color = (0, 0, 255)       # red = primary danger
            elif coasting:
                box_color = (0, 165, 255)     # orange = coasting
            else:
                box_color = (0, 255, 0)       # green = active, not dangerous

            thickness = 3 if is_primary else 2

            cv2.rectangle(
                frame_bgr,
                (int(x1), int(y1)), (int(x2), int(y2)),
                color=box_color, thickness=thickness,
            )
            cv2.circle(
                frame_bgr, (int(cx_frame), int(cy_frame)),
                radius=5 if is_primary else 4,
                color=(0, 0, 255), thickness=-1,
            )

            closeness_pct = int((depth_value / 255.0) * 100)
            label = "{} T:{:.2f} D:{:.0f}".format(
                class_name, threat, depth_value)
            if coasting:
                label += " [C]"
            if is_primary and threat >= THREAT_DANGER_THRESHOLD:
                label += " !"
            cv2.putText(
                frame_bgr, label,
                org=(int(x1), int(y1) - 10),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.45, color=(255, 255, 255), thickness=2,
            )

        # ---- Avoidance Vectors ----
        for force in forces:
            cv2.arrowedLine(
                frame_bgr,
                (force["start_x"], force["start_y"]),
                (force["end_x"], force["end_y"]),
                color=(0, 0, 255), thickness=2, tipLength=0.3,
            )

        # ---- Flight Path (bezier from biased avoidance vector) ----
        waypoints = trace_avoidance_path(w, h, biased_x, biased_y)
        if len(waypoints) >= 2:
            for i in range(len(waypoints) - 1):
                if is_avoiding:
                    t_val = i / max(len(waypoints) - 2, 1)
                    b_val = int(255 * (1.0 - t_val))
                    g_val = int(255 * (1.0 - t_val * 0.5))
                    r_val = int(255 * t_val)
                    colour = (b_val, g_val, r_val)
                    thickness = 3
                else:
                    colour = (0, 180, 0)
                    thickness = 2

                cv2.line(
                    frame_bgr,
                    waypoints[i], waypoints[i + 1],
                    color=colour, thickness=thickness, lineType=cv2.LINE_AA,
                )

            cv2.circle(frame_bgr, waypoints[0], 6, (255, 150, 0), -1)

            if is_avoiding:
                for i in range(5, len(waypoints), 5):
                    cv2.circle(frame_bgr, waypoints[i], 2, (0, 255, 255), -1)
                fx, fy = waypoints[-1]
                cv2.drawMarker(
                    frame_bgr, (fx, fy),
                    color=(0, 255, 255),
                    markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2,
                )

        # ---- Crosshair & Deadzone ----
        center_x, center_y = int(w / 2), int(h / 2)
        cv2.line(frame_bgr, (center_x, 0), (center_x, h),
                 color=(255, 255, 255), thickness=1)
        cv2.line(frame_bgr, (0, center_y), (w, center_y),
                 color=(255, 255, 255), thickness=1)
        cv2.line(frame_bgr, (center_x - CENTER_DEADZONE_X, 0),
                 (center_x - CENTER_DEADZONE_X, h),
                 color=(128, 128, 128), thickness=1)
        cv2.line(frame_bgr, (center_x + CENTER_DEADZONE_X, 0),
                 (center_x + CENTER_DEADZONE_X, h),
                 color=(128, 128, 128), thickness=1)
        cv2.line(frame_bgr, (0, center_y - CENTER_DEADZONE_Y),
                 (w, center_y - CENTER_DEADZONE_Y),
                 color=(128, 128, 128), thickness=1)
        cv2.line(frame_bgr, (0, center_y + CENTER_DEADZONE_Y),
                 (w, center_y + CENTER_DEADZONE_Y),
                 color=(128, 128, 128), thickness=1)

        # ---- Command Bar ----
        bar_top = h - 90
        cv2.rectangle(frame_bgr, (0, bar_top), (w, h),
                      color=(0, 0, 0), thickness=-1)

        # FSM state colour.
        state_colours = {
            "CRUISE": (0, 255, 0),
            "AVOID_LEFT": (0, 165, 255),
            "AVOID_RIGHT": (0, 165, 255),
            "CLIMB": (255, 165, 0),
            "DESCEND": (255, 165, 0),
            "EMERGENCY_STOP": (0, 0, 255),
        }
        state_colour = state_colours.get(fsm_state, (255, 255, 255))

        line1 = "{} | CMD: {}".format(fsm_state, command)
        cv2.putText(
            frame_bgr, line1,
            org=(20, h - 55),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.55, color=state_colour, thickness=2,
        )

        threat_label = "Threat: {}".format(
            "{:.2f} ({})".format(
                primary_threat["threat_score"],
                primary_threat["class_name"],
            ) if primary_threat else "none"
        )
        line2 = "{} | Bias: X:{:+.3f} Y:{:+.3f} | {}".format(
            threat_label, biased_x, biased_y, fsm_reason)
        cv2.putText(
            frame_bgr, line2,
            org=(20, h - 25),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.45, color=(200, 200, 200), thickness=1,
        )

        # ---- FPS ----
        if SHOW_FPS:
            curr_time = cv2.getTickCount()
            time_diff = (curr_time - prev_time) / cv2.getTickFrequency()
            if time_diff > 0:
                fps = 1.0 / time_diff
            prev_time = curr_time
            cv2.putText(
                frame_bgr, "FPS: {:.1f}".format(fps),
                org=(20, 30),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.6, color=(0, 255, 255), thickness=2,
            )

        # ---- Threat Sidebar ----
        sidebar_x = w - 180
        cv2.rectangle(frame_bgr, (sidebar_x - 5, 5), (w - 5, 15 + 18 * min(len(scored_threats), 6)),
                      color=(0, 0, 0), thickness=-1)
        cv2.putText(
            frame_bgr, "THREATS:", org=(sidebar_x, 18),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.4, color=(0, 255, 255), thickness=1,
        )
        for rank, t in enumerate(scored_threats[:5]):
            tx = sidebar_x + 5
            ty = 38 + rank * 18
            bar_len = int(t["threat_score"] * 120)
            bar_color = (
                (0, 0, 255) if t["threat_score"] >= THREAT_DANGER_THRESHOLD
                else (0, 200, 200)
            )
            cv2.rectangle(frame_bgr, (tx, ty - 10), (tx + bar_len, ty),
                          color=bar_color, thickness=-1)
            cv2.putText(
                frame_bgr,
                "{} T:{:.2f}".format(
                    t["class_name"][:8], t["threat_score"]),
                org=(tx + bar_len + 3, ty),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.35, color=(200, 200, 200), thickness=1,
            )

        # ---- OSD: Artificial Horizon ----
        # Horizon shows the drone's current attitude (tilted by wind/avoidance)
        # with a strong PD stabilizer always pulling it back to level.
        if is_avoiding:
            # During avoidance, the avoidance vector overrides wind as the "disturbance"
            disturbance_roll = biased_x * HORIZON_MAX_ROLL_DEG
            disturbance_pitch = biased_y * HORIZON_MAX_PITCH_DEG
            # Wind still contributes slightly during avoidance
            wind_state["wind_roll"] += (disturbance_roll - wind_state["wind_roll"]) * 0.15
            wind_state["wind_pitch"] += (disturbance_pitch - wind_state["wind_pitch"]) * 0.15
        else:
            update_wind_stabilizer(wind_state)

        # PD stabilizer always runs — corrects toward level (0, 0)
        err_roll = -wind_state["wind_roll"]
        err_pitch = -wind_state["wind_pitch"]
        d_roll = err_roll - wind_state["prev_err_roll"]
        d_pitch = err_pitch - wind_state["prev_err_pitch"]
        wind_state["prev_err_roll"] = err_roll
        wind_state["prev_err_pitch"] = err_pitch
        stab_roll = STAB_P_GAIN * err_roll + STAB_D_GAIN * d_roll
        stab_pitch = STAB_P_GAIN * err_pitch + STAB_D_GAIN * d_pitch
        net_roll_deg = wind_state["wind_roll"] + stab_roll
        net_pitch_deg = wind_state["wind_pitch"] + stab_pitch

        draw_artificial_horizon(frame_bgr, w // 2, 60,
                                wind_state["wind_roll"], net_pitch_deg)

        # ---- OSD: Stick Overlays ----
        # Right stick directly reflects the avoidance vector when avoiding,
        # otherwise shows the PD correction effort.
        if is_avoiding:
            stick_roll = np.clip(biased_x, -1.0, 1.0)
            stick_pitch = np.clip(biased_y, -1.0, 1.0)
        else:
            stick_roll = np.clip(stab_roll / HORIZON_MAX_ROLL_DEG, -1.0, 1.0)
            stick_pitch = np.clip(stab_pitch / HORIZON_MAX_PITCH_DEG, -1.0, 1.0)

        stick_throttle = abs(stick_pitch)
        ls_yaw = 0.0
        if fsm_state == "AVOID_LEFT":
            ls_yaw = -1.0
        elif fsm_state == "AVOID_RIGHT":
            ls_yaw = 1.0
        if not is_avoiding and abs(wind_state["wind_roll"]) > 2.0:
            ls_yaw = np.clip(wind_state["wind_roll"] / WIND_MAX_FORCE * 0.3, -0.3, 0.3)

        margin = OSD_STICK_MARGIN
        draw_stick_overlay(frame_bgr, margin, h - margin,
                           ls_yaw, stick_throttle, "L")
        draw_stick_overlay(frame_bgr, w - margin, h - margin,
                           stick_roll, stick_pitch, "R")

        # ---- OSD: Compass ----
        if is_avoiding:
            heading_deg = np.degrees(np.arctan2(biased_x, 1.0)) % 360.0
        else:
            heading_deg = (ls_yaw * 15.0) % 360.0
        draw_compass(frame_bgr, heading_deg)

        cv2.imshow("Obstacle Detection & Avoidance", frame_bgr)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()
