"""
Webots Mavic 2 Pro — Obstacle Avoidance Controller
=====================================================
Wraps the full obstacle_avoidance pipeline into a Webots controller loop.

Changes from the standalone webcam version:
  - Webots Camera replaces cv2.VideoCapture
  - Real IMU roll/pitch replaces the simulated wind stabiliser
  - Avoidance vector drives actual rotor speed commands
  - Altitude hold PID uses GPS Z for throttle correction
  - cv2.imshow window preserved for local visualisation

Webots world setup
------------------
1. Add a Mavic2Pro node to your world.
2. Copy this file to  <world>/controllers/obstacle_avoidance/webots_controller.py
3. Set the robot's 'controller' field to "obstacle_avoidance".
4. Set camera resolution to 640x480 (or any size; DEPTH_SCALE auto-adjusts).
5. Run. A cv2 window opens alongside the Webots 3D view.

Motor sign convention (Mavic 2 Pro)
------------------------------------
  front-left  (FL) → CCW → setVelocity(+v)
  front-right (FR) → CW  → setVelocity(-v)
  rear-left   (RL) → CW  → setVelocity(-v)
  rear-right  (RR) → CCW → setVelocity(+v)

Mixing (all signs are relative to the above convention):
  roll right  (+roll) : FL↑  RL↑  |  FR↓  RR↓   (left side more thrust)
  pitch fwd   (+pitch): FL↓  FR↓  |  RL↑  RR↑   (rear more thrust)
  yaw CW      (+yaw)  : FL↓  RR↓  |  FR↑  RL↑   (CCW pair slows)
  throttle up (+thr)  : all four increase

Avoidance vector semantics (inherited from obstacle_avoidance.py)
------------------------------------------------------------------
  biased_x > 0  →  obstacle left  →  go right  →  positive roll_cmd
  biased_y > 0  →  obstacle below →  go up     →  positive throttle_cmd
"""

import sys
import os
import queue
import threading

import cv2
import numpy as np
import torch
from PIL import Image

# Allow the parent directory to be imported (obstacle_avoidance.py lives there)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from obstacle_avoidance import (
    load_models,
    sample_depth_region,
    update_tracks,
    score_threats,
    fsm_update,
    fsm_steering_bias,
    compute_avoidance_vector,
    trace_avoidance_path,
    draw_stick_overlay,
    draw_compass,
    draw_artificial_horizon,
    # Constants shared with the pipeline
    DEPTH_SCALE,
    DEPTH_SAMPLE_RADIUS,
    YOLO_CONFIDENCE,
    THREAT_DANGER_THRESHOLD,
    STEER_THRESHOLD,
    CENTER_DEADZONE_X,
    CENTER_DEADZONE_Y,
    OSD_STICK_MARGIN,
    HORIZON_MAX_ROLL_DEG,
    HORIZON_MAX_PITCH_DEG,
    SHOW_FPS,
)

from controller import Robot, Camera, GPS, Gyro, InertialUnit  # Webots Python API

# =============================================================================
# CONFIGURATION
# =============================================================================

TIME_STEP = 32          # ms; must be a multiple of the world's basicTimeStep

# Mavic 2 Pro hover baseline and mixing gains (tune in simulation)
BASE_HOVER_SPEED    = 68.5   # rad/s for stable hover
K_ROLL              = 3.0    # avoidance lateral bias  → differential roll
K_AVOIDANCE_THR     = 3.0    # avoidance vertical bias → throttle delta
# pitch_cmd and yaw_cmd reserved for future cruise / heading-hold PID

# Altitude hold PID
TARGET_ALTITUDE     = 1.5    # metres
ALT_KP              = 10.0
ALT_KD              = 5.0
ALT_MAX_CORRECTION  = 20.0   # clamp to avoid runaway throttle

# =============================================================================
# WEBOTS DEVICE INIT
# =============================================================================

robot    = Robot()

camera   = robot.getDevice("camera")
camera.enable(TIME_STEP)

gps      = robot.getDevice("gps")
gps.enable(TIME_STEP)

imu      = robot.getDevice("inertial unit")
imu.enable(TIME_STEP)

gyro     = robot.getDevice("gyro")
gyro.enable(TIME_STEP)

fl_motor = robot.getDevice("front left propeller")
fr_motor = robot.getDevice("front right propeller")
rl_motor = robot.getDevice("rear left propeller")
rr_motor = robot.getDevice("rear right propeller")

for m in (fl_motor, fr_motor, rl_motor, rr_motor):
    m.setPosition(float("inf"))
    m.setVelocity(1.0)          # initial spin-up; overwritten every step

# =============================================================================
# MODEL LOADING
# =============================================================================

yolo_model, depth_pipe = load_models()

# =============================================================================
# ASYNC DEPTH THREAD
# =============================================================================
# Queue size 1: the worker always processes the latest frame; older frames are
# dropped when the worker is busy, just like the original webcam version.

_depth_in_q  = queue.Queue(maxsize=1)   # controller → worker
_depth_out_q = queue.Queue(maxsize=1)   # worker     → controller


def _depth_worker() -> None:
    """Process depth frames until sentinel None is received."""
    while True:
        frame_rgb = _depth_in_q.get()
        if frame_rgb is None:
            break
        pil_img   = Image.fromarray(frame_rgb)
        raw_depth = depth_pipe(pil_img)["depth"]   # PIL Image, uint8 0-255
        depth_arr = np.array(raw_depth)
        if not _depth_out_q.full():
            _depth_out_q.put(depth_arr)


_depth_thread = threading.Thread(target=_depth_worker, daemon=True)
_depth_thread.start()

# =============================================================================
# CONTROLLER STATE
# =============================================================================

tracked_objects = []
fsm_state       = "CRUISE"
fsm_danger_cnt  = 0
fsm_clear_cnt   = 0
frame_count     = 0
depth_map       = None
dh = dw         = 0
prev_alt_error  = 0.0
prev_time       = cv2.getTickCount()
fps             = 0.0

# =============================================================================
# MAIN STEP LOOP
# =============================================================================

while robot.step(TIME_STEP) != -1:
    frame_count += 1

    # ------------------------------------------------------------------
    # 1. Camera: BGRA bytes (Webots) → BGR numpy (OpenCV)
    # ------------------------------------------------------------------
    raw      = camera.getImage()
    cam_w    = camera.getWidth()
    cam_h    = camera.getHeight()
    frame_bgra = np.frombuffer(raw, dtype=np.uint8).reshape((cam_h, cam_w, 4))
    frame_bgr  = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
    frame_rgb  = cv2.cvtColor(frame_bgr,  cv2.COLOR_BGR2RGB)
    h, w       = cam_h, cam_w

    # ------------------------------------------------------------------
    # 2. Sensor readings
    # ------------------------------------------------------------------
    altitude    = gps.getValues()[2]            # metres above world origin
    roll_rad, pitch_rad, yaw_rad = imu.getRollPitchYaw()
    roll_deg    = np.degrees(roll_rad)
    pitch_deg   = np.degrees(pitch_rad)
    heading_deg = np.degrees(yaw_rad) % 360.0

    # ------------------------------------------------------------------
    # 3. Async depth estimation (non-blocking)
    # ------------------------------------------------------------------
    if not _depth_in_q.full():
        small_w  = int(w * DEPTH_SCALE)
        small_h  = int(h * DEPTH_SCALE)
        frame_sm = cv2.resize(frame_rgb, (small_w, small_h),
                              interpolation=cv2.INTER_AREA)
        _depth_in_q.put(frame_sm)

    if not _depth_out_q.empty():
        depth_map = _depth_out_q.get()
        dh, dw    = depth_map.shape[:2]

    if depth_map is None:       # wait until first depth result arrives
        continue

    # ------------------------------------------------------------------
    # 4. YOLO detection
    # ------------------------------------------------------------------
    # No device= here: yolo_model is pinned to CPU by load_models() so the
    # depth model has the GPU to itself. Overriding device per-call would
    # silently move the YOLO weights and re-OOM the card.
    results    = yolo_model(frame_rgb, verbose=False, conf=YOLO_CONFIDENCE)
    result     = results[0]

    detections = []
    if result.boxes is not None:
        boxes   = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for box, cls_idx in zip(boxes, classes):
            x1, y1, x2, y2 = box
            cx_frame = (x1 + x2) / 2.0
            cy_frame = (y1 + y2) / 2.0
            cx_d = int(np.clip((cx_frame / w) * dw, 0, dw - 1))
            cy_d = int(np.clip((cy_frame / h) * dh, 0, dh - 1))
            depth_val = sample_depth_region(depth_map, cx_d, cy_d, DEPTH_SAMPLE_RADIUS)
            detections.append({
                "box":        (float(x1), float(y1), float(x2), float(y2)),
                "centroid_x": cx_frame,
                "centroid_y": cy_frame,
                "depth":      depth_val,
                "class_name": result.names.get(cls_idx, "object"),
            })

    # ------------------------------------------------------------------
    # 5. Tracker → Threat scorer → FSM → Potential field → Steer bias
    # ------------------------------------------------------------------
    tracked_objects = update_tracks(tracked_objects, detections, frame_count)

    tracked_dets = [
        {k: v for k, v in t.items()
         if k in ("centroid_x", "centroid_y", "depth", "class_name")}
        for t in tracked_objects
    ]

    scored_threats = score_threats(tracked_objects, w, h, frame_count)
    primary_threat = scored_threats[0] if scored_threats else None

    fsm_state, fsm_danger_cnt, fsm_clear_cnt, fsm_reason = fsm_update(
        fsm_state, fsm_danger_cnt, fsm_clear_cnt, primary_threat, w, h)

    avoidance_x, avoidance_y, forces = compute_avoidance_vector(tracked_dets, w, h)
    biased_x, biased_y = fsm_steering_bias(fsm_state, avoidance_x, avoidance_y)

    # ------------------------------------------------------------------
    # 6. Rotor commands — Mavic 2 Pro
    # ------------------------------------------------------------------
    alt_error      = TARGET_ALTITUDE - altitude
    alt_correction = ALT_KP * alt_error + ALT_KD * (alt_error - prev_alt_error)
    alt_correction = float(np.clip(alt_correction, -ALT_MAX_CORRECTION, ALT_MAX_CORRECTION))
    prev_alt_error = alt_error

    roll_cmd  = biased_x * K_ROLL
    thr_cmd   = alt_correction + biased_y * K_AVOIDANCE_THR

    if fsm_state == "EMERGENCY_STOP":
        roll_cmd = 0.0      # altitude hold only; no lateral movement

    pitch_cmd = 0.0         # reserved for forward cruise speed tuning
    yaw_cmd   = 0.0         # reserved for heading-hold PID

    v_fl = BASE_HOVER_SPEED + thr_cmd + roll_cmd - pitch_cmd - yaw_cmd
    v_fr = BASE_HOVER_SPEED + thr_cmd - roll_cmd - pitch_cmd + yaw_cmd
    v_rl = BASE_HOVER_SPEED + thr_cmd + roll_cmd + pitch_cmd + yaw_cmd
    v_rr = BASE_HOVER_SPEED + thr_cmd - roll_cmd + pitch_cmd - yaw_cmd

    v_fl = float(np.clip(v_fl, 0.0, 200.0))
    v_fr = float(np.clip(v_fr, 0.0, 200.0))
    v_rl = float(np.clip(v_rl, 0.0, 200.0))
    v_rr = float(np.clip(v_rr, 0.0, 200.0))

    fl_motor.setVelocity(+v_fl)   # CCW
    fr_motor.setVelocity(-v_fr)   # CW
    rl_motor.setVelocity(-v_rl)   # CW
    rr_motor.setVelocity(+v_rr)   # CCW

    # ------------------------------------------------------------------
    # 7. Visualisation (mirrors main() in obstacle_avoidance.py)
    # ------------------------------------------------------------------
    is_avoiding = fsm_state not in ("CRUISE", "EMERGENCY_STOP")

    if fsm_state == "EMERGENCY_STOP":
        command = "EMERGENCY STOP"
    elif fsm_state == "CRUISE":
        command = "FLY STRAIGHT"
    else:
        parts = []
        if abs(biased_y) > STEER_THRESHOLD:
            parts.append("FLY UP" if biased_y > 0 else "FLY DOWN")
        if abs(biased_x) > STEER_THRESHOLD:
            parts.append("TURN RIGHT" if biased_x > 0 else "TURN LEFT")
        command = " + ".join(parts) if parts else "FLY STRAIGHT"

    # Bounding boxes
    for t in scored_threats:
        x1, y1, x2, y2 = t["box"]
        threat    = t.get("threat_score", 0.0)
        coasting  = (frame_count - t["last_seen"]) > 0
        is_prim   = primary_threat is not None and t["box"] == primary_threat["box"]
        if is_prim and threat >= THREAT_DANGER_THRESHOLD:
            box_col = (0, 0, 255)
        elif coasting:
            box_col = (0, 165, 255)
        else:
            box_col = (0, 255, 0)
        cv2.rectangle(frame_bgr,
                      (int(x1), int(y1)), (int(x2), int(y2)),
                      color=box_col, thickness=3 if is_prim else 2)
        cv2.circle(frame_bgr,
                   (int(t["centroid_x"]), int(t["centroid_y"])),
                   radius=5 if is_prim else 4,
                   color=(0, 0, 255), thickness=-1)
        lbl = "{} T:{:.2f} D:{:.0f}{}{}".format(
            t["class_name"], threat, t["depth"],
            " [C]" if coasting else "",
            " !" if is_prim and threat >= THREAT_DANGER_THRESHOLD else "")
        cv2.putText(frame_bgr, lbl,
                    org=(int(x1), int(y1) - 10),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.45, color=(255, 255, 255), thickness=2)

    # Repulsion vectors
    for force in forces:
        cv2.arrowedLine(frame_bgr,
                        (force["start_x"], force["start_y"]),
                        (force["end_x"],   force["end_y"]),
                        color=(0, 0, 255), thickness=2, tipLength=0.3)

    # Bezier path
    waypoints = trace_avoidance_path(w, h, biased_x, biased_y)
    if len(waypoints) >= 2:
        for i in range(len(waypoints) - 1):
            if is_avoiding:
                tv     = i / max(len(waypoints) - 2, 1)
                colour = (int(255 * (1 - tv)), int(255 * (1 - tv * 0.5)), int(255 * tv))
                thick  = 3
            else:
                colour, thick = (0, 180, 0), 2
            cv2.line(frame_bgr, waypoints[i], waypoints[i + 1],
                     color=colour, thickness=thick, lineType=cv2.LINE_AA)
        cv2.circle(frame_bgr, waypoints[0], 6, (255, 150, 0), -1)
        if is_avoiding:
            for i in range(5, len(waypoints), 5):
                cv2.circle(frame_bgr, waypoints[i], 2, (0, 255, 255), -1)
            cv2.drawMarker(frame_bgr, waypoints[-1], color=(0, 255, 255),
                           markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2)

    # Crosshair + deadzone
    cx_c, cy_c = w // 2, h // 2
    cv2.line(frame_bgr, (cx_c, 0), (cx_c, h), (255, 255, 255), 1)
    cv2.line(frame_bgr, (0, cy_c), (w, cy_c), (255, 255, 255), 1)
    for dx in (-CENTER_DEADZONE_X, CENTER_DEADZONE_X):
        cv2.line(frame_bgr, (cx_c + dx, 0), (cx_c + dx, h), (128, 128, 128), 1)
    for dy in (-CENTER_DEADZONE_Y, CENTER_DEADZONE_Y):
        cv2.line(frame_bgr, (0, cy_c + dy), (w, cy_c + dy), (128, 128, 128), 1)

    # Command bar (bottom strip)
    cv2.rectangle(frame_bgr, (0, h - 90), (w, h), (0, 0, 0), -1)
    state_col = {
        "CRUISE": (0, 255, 0), "AVOID_LEFT": (0, 165, 255),
        "AVOID_RIGHT": (0, 165, 255), "CLIMB": (255, 165, 0),
        "DESCEND": (255, 165, 0), "EMERGENCY_STOP": (0, 0, 255),
    }.get(fsm_state, (255, 255, 255))

    cv2.putText(frame_bgr, "{} | CMD: {}".format(fsm_state, command),
                org=(20, h - 55), fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.55, color=state_col, thickness=2)
    threat_lbl = ("Threat: {:.2f} ({})".format(
                      primary_threat["threat_score"], primary_threat["class_name"])
                  if primary_threat else "Threat: none")
    cv2.putText(frame_bgr,
                "{} | Bias X:{:+.2f} Y:{:+.2f} | {} | Alt:{:.2f}m".format(
                    threat_lbl, biased_x, biased_y, fsm_reason, altitude),
                org=(20, h - 25), fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.45, color=(200, 200, 200), thickness=1)

    # FPS + telemetry (top-left)
    if SHOW_FPS:
        curr_time = cv2.getTickCount()
        td        = (curr_time - prev_time) / cv2.getTickFrequency()
        fps       = 1.0 / td if td > 0 else fps
        prev_time = curr_time
        cv2.putText(frame_bgr,
                    "FPS:{:.1f} | Alt:{:.2f}m | Hdg:{:.0f}deg | R:{:.1f} P:{:.1f}".format(
                        fps, altitude, heading_deg, roll_deg, pitch_deg),
                    org=(20, 30), fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.55, color=(0, 255, 255), thickness=2)

    # Threat sidebar
    sx = w - 180
    cv2.rectangle(frame_bgr, (sx - 5, 5),
                  (w - 5, 15 + 18 * min(len(scored_threats), 6)), (0, 0, 0), -1)
    cv2.putText(frame_bgr, "THREATS:", org=(sx, 18),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.4, color=(0, 255, 255), thickness=1)
    for rank, t in enumerate(scored_threats[:5]):
        tx, ty   = sx + 5, 38 + rank * 18
        bl       = int(t["threat_score"] * 120)
        bc       = (0, 0, 255) if t["threat_score"] >= THREAT_DANGER_THRESHOLD else (0, 200, 200)
        cv2.rectangle(frame_bgr, (tx, ty - 10), (tx + bl, ty), bc, -1)
        cv2.putText(frame_bgr, "{} {:.2f}".format(t["class_name"][:8], t["threat_score"]),
                    org=(tx + bl + 3, ty),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.35, color=(200, 200, 200), thickness=1)

    # Artificial horizon using real IMU data (replaces wind simulation)
    draw_artificial_horizon(frame_bgr, w // 2, 60, roll_deg, pitch_deg)

    # Stick overlays
    if is_avoiding:
        stick_roll  = float(np.clip(biased_x, -1.0, 1.0))
        stick_pitch = float(np.clip(biased_y, -1.0, 1.0))
    else:
        stick_roll  = float(np.clip(roll_deg  / HORIZON_MAX_ROLL_DEG,  -1.0, 1.0))
        stick_pitch = float(np.clip(pitch_deg / HORIZON_MAX_PITCH_DEG, -1.0, 1.0))

    ls_yaw = (-1.0 if fsm_state == "AVOID_LEFT"
              else 1.0 if fsm_state == "AVOID_RIGHT"
              else 0.0)
    m = OSD_STICK_MARGIN
    draw_stick_overlay(frame_bgr, m,     h - m, ls_yaw,     abs(stick_pitch), "L")
    draw_stick_overlay(frame_bgr, w - m, h - m, stick_roll, stick_pitch,       "R")

    # Compass (uses real heading from IMU yaw)
    draw_compass(frame_bgr, heading_deg)

    cv2.imshow("Obstacle Avoidance — Webots Mavic 2 Pro", frame_bgr)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Shutdown
_depth_in_q.put(None)   # signal worker thread to exit
cv2.destroyAllWindows()
