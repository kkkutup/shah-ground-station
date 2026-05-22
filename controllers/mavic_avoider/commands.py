"""
Hypervisor + command system for the Mavic Avoider.

A small command queue with executors for primitive verbs. Commands arrive
from two sources, both feeding the same FIFO queue:

  1. mission.txt  — loaded eagerly at startup. One JSON object per line.
                    Lines starting with `#` are comments.
  2. /tmp/mavic_commands.jsonl  — appended live by the viewer (and later
                                  by the LLM planner). A daemon thread
                                  tails the file and enqueues new lines.

Each step the Hypervisor produces a ControlIntent which the main loop
merges with the depth-based avoidance pipeline. Avoidance has veto power
over forward speed / yaw / altitude unless the intent has is_force=True
or has explicitly opted out (`accept_*=False`) — used by verbs that own
that axis (takeoff/land own altitude; turn owns yaw).

Phase 1 verbs:  takeoff, hold, forward, turn, climb, land, abort
Phase 3 will add NL → command via SmolVLM2 on LM Studio, but the
executor side stays the same.
"""

import json
import math
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data shapes shared with the main controller
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """One YOLO-World hit. Coordinates are in the camera-frame of dimensions
    (frame_w, frame_h). Filled by the controller's detection worker."""
    label: str          # the class name we asked for (lowercase)
    confidence: float
    x_center: float
    y_center: float
    width: float
    height: float
    frame_w: int
    frame_h: int


@dataclass
class DroneState:
    x: float          # GPS X (world)
    y: float          # GPS Y (world)
    z: float          # GPS Z (altitude, m)
    yaw: float        # IMU yaw (radians, CCW positive)
    yaw_rate: float   # gyro Z (rad/s)
    t: float          # robot.getTime() (seconds)
    detections: list = field(default_factory=list)   # list[Detection]; latest YOLO-World hits
    # Continuous visual tracker — bridges the 2-3 s gap between Kimi calls
    # with a per-frame pixel lock. The controller updates the tracker once
    # per tick BEFORE calling hypervisor.step(), so:
    #   - tracker:      always present (the TargetTracker instance)
    #   - tracked_box:  the current frame's bbox IF locked, else None
    #   - frame_bgr:    raw camera image, for executors that want to
    #                   re-seed the tracker mid-flight
    # `tracker` and `frame_bgr` use Any in the type hint to avoid a cv2
    # import here (commands.py is imported on the ground side too where
    # cv2 might not be available).
    tracker: Optional[object] = None
    tracked_box: Optional[tuple] = None     # (x, y, w, h) in pixels, or None
    frame_bgr: Optional[object] = None      # numpy ndarray when present


@dataclass
class ControlIntent:
    forward_speed: float = 0.0           # [-1, 1]; multiplied by MISSION_FORWARD_PITCH
    yaw_rate: float = 0.0                # [-1, 1]; multiplied by INTENT_YAW_GAIN
    target_altitude: float = 2.0         # absolute meters
    accept_brake: bool = True            # avoidance may reduce forward_speed
    accept_yaw_avoid: bool = True        # avoidance may add a yaw correction
    accept_climb_avoid: bool = True      # avoidance may bias altitude up
    is_force: bool = False               # bypass ALL avoidance (hard override)
    status: str = ""                     # one-liner for HUD/log


@dataclass
class Command:
    verb: str
    args: dict = field(default_factory=dict)
    priority: str = "normal"             # "normal" or "force"
    raw_text: str = ""
    state: dict = field(default_factory=dict)   # per-command scratch


# ---------------------------------------------------------------------------
# Verb executors:  (cmd, drone_state) -> (ControlIntent, complete: bool)
# ---------------------------------------------------------------------------

def _wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _exec_takeoff(cmd, ds):
    target = float(cmd.args.get("altitude", 2.0))
    intent = ControlIntent(
        target_altitude=target,
        accept_brake=False, accept_yaw_avoid=False, accept_climb_avoid=False,
        status=f"takeoff -> {target:.1f}m  (alt={ds.z:.2f})",
    )
    return intent, abs(ds.z - target) < 0.2


def _exec_hold(cmd, ds):
    if "altitude" not in cmd.state:
        cmd.state["altitude"] = ds.z
        cmd.state["start_t"] = ds.t
    seconds = cmd.args.get("seconds")
    held = ds.t - cmd.state["start_t"]
    intent = ControlIntent(
        target_altitude=cmd.state["altitude"],
        accept_brake=False, accept_yaw_avoid=False, accept_climb_avoid=False,
        status=f"hold  alt={cmd.state['altitude']:.2f}m  t={held:.1f}s"
              + (f"/{seconds}s" if seconds is not None else ""),
    )
    complete = (seconds is not None and held >= float(seconds))
    return intent, complete


def _exec_forward(cmd, ds):
    if "start_t" not in cmd.state:
        cmd.state["start_t"] = ds.t
        cmd.state["altitude"] = ds.z
    seconds = float(cmd.args.get("seconds", 5.0))
    speed = float(cmd.args.get("speed", 1.0))
    elapsed = ds.t - cmd.state["start_t"]
    intent = ControlIntent(
        forward_speed=speed,
        target_altitude=cmd.state["altitude"],
        status=f"forward  spd={speed:.2f}  {elapsed:.1f}/{seconds:.1f}s",
    )
    return intent, elapsed >= seconds


def _exec_turn(cmd, ds):
    if "target_yaw" not in cmd.state:
        deg = float(cmd.args.get("degrees", 0.0))
        cmd.state["target_yaw"] = _wrap_pi(ds.yaw + math.radians(deg))
        cmd.state["altitude"] = ds.z
    err = _wrap_pi(cmd.state["target_yaw"] - ds.yaw)
    rate = float(cmd.args.get("rate", 1.0))
    yaw_cmd = max(-rate, min(rate, err * 2.0))   # P controller, capped
    intent = ControlIntent(
        yaw_rate=yaw_cmd,
        target_altitude=cmd.state["altitude"],
        accept_brake=False, accept_yaw_avoid=False,
        status=f"turn  err={math.degrees(err):+.1f} deg  cmd={yaw_cmd:+.2f}",
    )
    return intent, abs(err) < math.radians(5.0)


def _exec_climb(cmd, ds):
    if "target" not in cmd.state:
        delta = float(cmd.args.get("delta", 0.0))
        cmd.state["target"] = max(0.5, ds.z + delta)
    target = cmd.state["target"]
    intent = ControlIntent(
        target_altitude=target,
        accept_climb_avoid=False,
        status=f"climb -> {target:.1f}m  (alt={ds.z:.2f})",
    )
    return intent, abs(ds.z - target) < 0.2


def _exec_altitude(cmd, ds):
    """Go to an absolute altitude (m). Complement of climb, which is relative.
    `altitude 8`  → fly to 8 m AGL regardless of current height.
    """
    if "target" not in cmd.state:
        meters = float(cmd.args.get("meters", ds.z))
        cmd.state["target"] = max(0.1, meters)
    target = cmd.state["target"]
    intent = ControlIntent(
        target_altitude=target,
        accept_climb_avoid=False,
        status=f"altitude -> {target:.1f}m  (alt={ds.z:.2f})",
    )
    return intent, abs(ds.z - target) < 0.2


def _exec_land(cmd, ds):
    intent = ControlIntent(
        target_altitude=0.1,
        accept_brake=False, accept_yaw_avoid=False, accept_climb_avoid=False,
        status=f"land  alt={ds.z:.2f}m",
    )
    return intent, ds.z < 0.3


def _exec_abort(cmd, ds):
    if "altitude" not in cmd.state:
        cmd.state["altitude"] = ds.z
    intent = ControlIntent(
        target_altitude=cmd.state["altitude"],
        is_force=True,
        accept_brake=False, accept_yaw_avoid=False, accept_climb_avoid=False,
        status="ABORT - hover (force)",
    )
    return intent, False    # never auto-completes; replaced by next command


# ---- look_for: visually-grounded approach ----------------------------------
#
# Activates YOLO-World on the controller side. While the command is active
# the hypervisor exposes the requested class via `requested_classes()` so
# the controller knows to feed the detector. Each step:
#   - if no matching detection: slow yaw scan (0.3 rad/s) to look around
#   - if matching detection:    yaw to centre it, drive forward (speed
#                               scales down as |lateral| grows)
# Completion: bbox area > LOOK_CLOSE_FRAC of frame, OR timeout.
#
# Sign note (Webots Mavic): positive yaw_rate = CCW = LEFT.
# A target on the RIGHT (lateral > 0) needs a RIGHT (negative) yaw to face it,
# i.e. yaw_rate = -lateral. (The avoidance pipeline uses the OPPOSITE sign
# because it dodges away from threats.)

LOOK_SCAN_RATE   = 0.3    # rad/s yaw while searching
LOOK_YAW_GAIN    = 1.2    # how aggressively to centre the target
LOOK_FORWARD_MAX = 0.6    # peak forward speed when target is dead-centre
LOOK_CLOSE_FRAC  = 0.25   # bbox area / frame area at which we're "close enough"


def _best_match(detections, description):
    """Return the highest-confidence detection whose label matches the
    requested description (case-insensitive substring on either side)."""
    desc = description.lower()
    best = None
    for det in detections or []:
        lab = det.label.lower()
        if desc in lab or lab in desc:
            if best is None or det.confidence > best.confidence:
                best = det
    return best


def _exec_look_for(cmd, ds):
    description = cmd.args.get("description", "").strip()
    if not description:
        # no description -> nothing to do; complete immediately
        return ControlIntent(
            target_altitude=ds.z,
            accept_brake=False, accept_yaw_avoid=False, accept_climb_avoid=False,
            status="look_for: no description, skipping",
        ), True

    if "start_t" not in cmd.state:
        cmd.state["start_t"]  = ds.t
        cmd.state["altitude"] = ds.z
    timeout = float(cmd.args.get("timeout", 60.0))
    elapsed = ds.t - cmd.state["start_t"]

    target = _best_match(ds.detections, description)

    if target is None:
        # nothing found this frame -> keep looking. Slow yaw + zero forward.
        intent = ControlIntent(
            yaw_rate=LOOK_SCAN_RATE,
            target_altitude=cmd.state["altitude"],
            accept_brake=False, accept_yaw_avoid=False,
            status=f"look_for {description!r}: scanning ({elapsed:.0f}/{timeout:.0f}s)",
        )
        return intent, elapsed >= timeout

    # Target visible -> approach.
    lateral   = (target.x_center - target.frame_w / 2.0) / (target.frame_w / 2.0)
    size_frac = (target.width * target.height) / max(1, target.frame_w * target.frame_h)
    centred   = max(0.0, 1.0 - abs(lateral))      # 1 when centred, 0 at edge
    yaw_cmd   = max(-1.0, min(1.0, -lateral * LOOK_YAW_GAIN))
    fwd_cmd   = LOOK_FORWARD_MAX * centred * (1.0 - min(size_frac / LOOK_CLOSE_FRAC, 1.0))

    intent = ControlIntent(
        forward_speed=fwd_cmd,
        yaw_rate=yaw_cmd,
        target_altitude=cmd.state["altitude"],
        accept_brake=True,            # avoidance can still brake if we're rushing
        accept_yaw_avoid=False,       # we own yaw while tracking
        accept_climb_avoid=False,
        status=(f"look_for {description!r}: lat={lateral:+.2f} "
                f"size={size_frac*100:.0f}% conf={target.confidence:.2f}"),
    )
    complete = (size_frac >= LOOK_CLOSE_FRAC) or (elapsed >= timeout)
    return intent, complete


# ---- approach: semantic version of look_for with VLM-bearing fallback ------
#
# Key difference from look_for: when YOLO doesn't see the target, we don't
# blindly scan — we use `rough_bearing` from the VLM as a steering hint so
# the drone moves *toward where the VLM said the target is* instead of
# spinning. This is the verb the VLM pilot emits for "go to X".
#
# Args (all optional except description):
#   description     str         e.g. "two-story house"
#   rough_bearing   str         left | center | right | behind | none
#                               VLM's qualitative direction; used only when
#                               YOLO has no match this frame.
#   stop_when       str         close | centered | passed | lost_sight
#                               default: close
#   timeout         float       seconds, default 6.0 (short so VLM can refresh)
#
# Approach completes in ~2-6s; the VLM pilot re-emits each tick with a
# fresh bearing, so any stale hint is harmless.

APPROACH_TIMEOUT_DEFAULT   = 6.0
APPROACH_BEARING_YAW_RATE  = 0.35     # rad/s used as the steering hint
APPROACH_BLIND_FORWARD     = 0.25     # forward speed when only VLM bearing
APPROACH_LOST_GRACE        = 1.5      # seconds without a match before we
                                      # accept "lost_sight" as completion


def _bearing_to_yaw(rough_bearing):
    """Translate the VLM's categorical bearing into a yaw_rate hint.
    Sign matches the existing look_for convention (yaw_rate positive = LEFT)."""
    b = (rough_bearing or "").strip().lower()
    if b in ("left", "l", "port"):
        return  APPROACH_BEARING_YAW_RATE
    if b in ("right", "r", "starboard"):
        return -APPROACH_BEARING_YAW_RATE
    if b == "behind":
        # 180° flip is too aggressive in one frame; spin steadily LEFT until
        # the VLM emits a new bearing (which usually happens within 2-3s).
        return APPROACH_BEARING_YAW_RATE * 1.8
    if b in ("center", "centre", "ahead", "front"):
        return 0.0
    return 0.0


def _seed_tracker_from_detection(ds, det):
    """If the tracker is available and currently lost, seed it from a
    fresh YOLO detection. Returns True on success."""
    if ds.tracker is None or ds.frame_bgr is None:
        return False
    if not getattr(ds.tracker, "is_lost", True):
        return True   # already locked, nothing to do
    x = int(det.x_center - det.width / 2.0)
    y = int(det.y_center - det.height / 2.0)
    w = int(det.width)
    h = int(det.height)
    return bool(ds.tracker.acquire(ds.frame_bgr, (x, y, w, h)))


def _track_to_normalized(box, frame_w, frame_h):
    """Tracker bbox → the same (lateral, size_frac) signals as a YOLO box."""
    x, y, w, h = box
    cx = x + w / 2.0
    lateral   = (cx - frame_w / 2.0) / (frame_w / 2.0)
    size_frac = (w * h) / max(1, frame_w * frame_h)
    return lateral, size_frac


def _exec_approach(cmd, ds):
    description = (cmd.args.get("description") or "").strip()
    if not description:
        return ControlIntent(
            target_altitude=ds.z,
            accept_brake=False, accept_yaw_avoid=False, accept_climb_avoid=False,
            status="approach: no description",
        ), True

    if "start_t" not in cmd.state:
        cmd.state["start_t"]   = ds.t
        cmd.state["altitude"]  = ds.z
        cmd.state["last_seen"] = -1.0
        cmd.state["last_lateral"] = 0.0      # remember which side target was on

    timeout       = float(cmd.args.get("timeout", APPROACH_TIMEOUT_DEFAULT))
    stop_when     = (cmd.args.get("stop_when") or "close").strip().lower()
    rough_bearing = cmd.args.get("rough_bearing") or "none"
    elapsed       = ds.t - cmd.state["start_t"]

    # Pull frame dimensions from any available source. Tracker and YOLO use
    # the same camera, so this is consistent across sources.
    if ds.frame_bgr is not None:
        frame_h, frame_w = ds.frame_bgr.shape[:2]
    elif ds.detections:
        frame_w = ds.detections[0].frame_w
        frame_h = ds.detections[0].frame_h
    else:
        frame_w, frame_h = 640, 480   # fallback (only used for math)

    # ------ source-of-truth selection -------------------------------------
    # Priority: tracker lock > YOLO detection > VLM rough_bearing hint > scan.
    # If YOLO has a fresh detection AND the tracker is lost, seed it so the
    # next frame is on the closed loop too.

    yolo_det = _best_match(ds.detections, description)

    if yolo_det is not None and ds.tracker is not None and getattr(ds.tracker, "is_lost", True):
        _seed_tracker_from_detection(ds, yolo_det)

    tracker_box = ds.tracked_box
    source = None
    lateral = size_frac = 0.0

    if tracker_box is not None:
        lateral, size_frac = _track_to_normalized(tracker_box, frame_w, frame_h)
        cmd.state["last_seen"]    = ds.t
        cmd.state["last_lateral"] = lateral
        source = "TRK"
    elif yolo_det is not None:
        # Tracker hadn't locked yet (or just acquired this frame); use YOLO
        # for the steering signal this single frame.
        lateral   = (yolo_det.x_center - frame_w / 2.0) / (frame_w / 2.0)
        size_frac = (yolo_det.width * yolo_det.height) / max(1, frame_w * frame_h)
        cmd.state["last_seen"]    = ds.t
        cmd.state["last_lateral"] = lateral
        source = "YOLO"

    # ------ Closed-loop tracking (we have a signal) -----------------------
    if source is not None:
        centred = max(0.0, 1.0 - abs(lateral))
        yaw_cmd = max(-1.0, min(1.0, -lateral * LOOK_YAW_GAIN))
        fwd_cmd = LOOK_FORWARD_MAX * centred * (1.0 - min(size_frac / LOOK_CLOSE_FRAC, 1.0))

        intent = ControlIntent(
            forward_speed=fwd_cmd,
            yaw_rate=yaw_cmd,
            target_altitude=cmd.state["altitude"],
            accept_brake=True, accept_yaw_avoid=False, accept_climb_avoid=False,
            status=(f"approach {description!r} [{source}]: lat={lateral:+.2f} "
                    f"size={size_frac*100:.0f}%"),
        )

        if stop_when == "close":
            complete = size_frac >= LOOK_CLOSE_FRAC
        elif stop_when == "centered":
            complete = abs(lateral) < 0.10
        elif stop_when in ("passed", "lost_sight"):
            complete = False
        else:
            complete = size_frac >= LOOK_CLOSE_FRAC
        return intent, (complete or elapsed >= timeout)

    # ------ No live signal — auto-search or VLM-hint fallback -------------
    since_seen = (ds.t - cmd.state["last_seen"]) if cmd.state["last_seen"] > 0 else None

    if stop_when in ("passed", "lost_sight") and since_seen is not None \
            and since_seen >= APPROACH_LOST_GRACE:
        return ControlIntent(
            target_altitude=cmd.state["altitude"],
            accept_brake=False, accept_yaw_avoid=False, accept_climb_avoid=False,
            status=f"approach {description!r}: {stop_when} ({since_seen:.1f}s)",
        ), True

    # If we had a lock recently, auto-search in the direction it disappeared.
    # last_lateral > 0 means target was on the RIGHT — drone yaws right
    # (negative yaw) to bring it back into view.
    if cmd.state["last_lateral"] != 0.0:
        auto_yaw = -APPROACH_BEARING_YAW_RATE if cmd.state["last_lateral"] > 0 else APPROACH_BEARING_YAW_RATE
        status_extra = f"auto-search lat={cmd.state['last_lateral']:+.2f}"
    else:
        # No prior lock; use the VLM's bearing hint.
        auto_yaw = _bearing_to_yaw(rough_bearing)
        status_extra = f"VLM-hint={rough_bearing}"

    fwd_hint = APPROACH_BLIND_FORWARD if rough_bearing in ("center", "centre",
                                                          "ahead", "front") \
               else 0.0

    intent = ControlIntent(
        forward_speed=fwd_hint,
        yaw_rate=auto_yaw,
        target_altitude=cmd.state["altitude"],
        accept_brake=True, accept_yaw_avoid=False, accept_climb_avoid=False,
        status=(f"approach {description!r} [LOST/{status_extra}]: "
                f"{elapsed:.1f}/{timeout:.0f}s"),
    )
    return intent, elapsed >= timeout


# ---- orbit: circle a target ------------------------------------------------
#
# Args:
#   description    str   e.g. "house"  (used to keep target framed when YOLO sees it)
#   direction      str   left | right   left = CCW from above
#   radius_class   str   near | mid | far   (sets the strafe-tightness)
#   timeout        float seconds, default 4.0 — burst length; VLM re-emits
#
# How it works (single-axis fixed-wing-style):
#   Forward + yaw at constant rate traces a circle. yaw direction sets the
#   orbit sense. When YOLO sees the target, we add a centering bias so the
#   target stays roughly framed instead of drifting away.

ORBIT_TIMEOUT_DEFAULT     = 4.0
ORBIT_FORWARD_BY_RADIUS   = {"near": 0.25, "mid": 0.40, "far": 0.60}
ORBIT_YAW_BY_RADIUS       = {"near": 0.55, "mid": 0.40, "far": 0.30}
ORBIT_CENTERING_GAIN      = 0.4   # how much YOLO lateral nudges the base yaw


def _exec_orbit(cmd, ds):
    if "start_t" not in cmd.state:
        cmd.state["start_t"]  = ds.t
        cmd.state["altitude"] = ds.z

    description  = (cmd.args.get("description") or "").strip()
    direction    = (cmd.args.get("direction") or "left").strip().lower()
    radius_class = (cmd.args.get("radius_class") or "mid").strip().lower()
    timeout      = float(cmd.args.get("timeout", ORBIT_TIMEOUT_DEFAULT))
    elapsed      = ds.t - cmd.state["start_t"]

    base_fwd = ORBIT_FORWARD_BY_RADIUS.get(radius_class, ORBIT_FORWARD_BY_RADIUS["mid"])
    base_yaw = ORBIT_YAW_BY_RADIUS.get(radius_class, ORBIT_YAW_BY_RADIUS["mid"])
    if direction in ("right", "cw", "clockwise"):
        base_yaw = -base_yaw

    # Centering bias: prefer the tracker's per-frame lock (always current);
    # fall back to YOLO (latest detection, may be 1-2 ticks stale).
    yaw = base_yaw
    tag = ""

    if description:
        if ds.frame_bgr is not None:
            frame_h, frame_w = ds.frame_bgr.shape[:2]
        elif ds.detections:
            frame_w = ds.detections[0].frame_w
            frame_h = ds.detections[0].frame_h
        else:
            frame_w, frame_h = 640, 480

        # Try the tracker first.
        lateral = None
        if ds.tracked_box is not None:
            lateral, _ = _track_to_normalized(ds.tracked_box, frame_w, frame_h)
            tag = f" [TRK lat={lateral:+.2f}]"
        else:
            yolo_target = _best_match(ds.detections, description)
            if yolo_target is not None:
                lateral = (yolo_target.x_center - frame_w / 2.0) / (frame_w / 2.0)
                # Seed the tracker so subsequent frames stay on the closed loop.
                if ds.tracker is not None:
                    _seed_tracker_from_detection(ds, yolo_target)
                tag = f" [YOLO lat={lateral:+.2f}]"

        if lateral is not None:
            yaw = base_yaw + (-lateral * ORBIT_CENTERING_GAIN)
            yaw = max(-1.0, min(1.0, yaw))

    intent = ControlIntent(
        forward_speed=base_fwd,
        yaw_rate=yaw,
        target_altitude=cmd.state["altitude"],
        accept_brake=True, accept_yaw_avoid=False, accept_climb_avoid=False,
        status=(f"orbit {description or '<no target>'!r} dir={direction} "
                f"r={radius_class}{tag} {elapsed:.1f}/{timeout:.1f}s"),
    )
    return intent, elapsed >= timeout


VERBS = {
    "takeoff":  _exec_takeoff,
    "hold":     _exec_hold,
    "forward":  _exec_forward,
    "turn":     _exec_turn,
    "climb":    _exec_climb,
    "altitude": _exec_altitude,
    "land":     _exec_land,
    "abort":    _exec_abort,
    "look_for": _exec_look_for,
    "approach": _exec_approach,
    "orbit":    _exec_orbit,
}


# ---------------------------------------------------------------------------
# Hypervisor
# ---------------------------------------------------------------------------

class Hypervisor:
    """
    Owns the command queue and the currently-active command. step() is
    called every controller tick and returns the ControlIntent to apply.
    Idle (no queued commands) -> hover at current altitude.
    """

    def __init__(self, mission_path=None, live_jsonl_path=None):
        self._queue: "queue.Queue[Command]" = queue.Queue()
        self._active: Optional[Command] = None
        self._lock = threading.Lock()
        self._live_path = live_jsonl_path
        # Operator-managed class list that the YOLO detector always scans for,
        # independent of any flight verb. Set via the `_classes` config verb
        # (from viewer `classes set ...`). Active commands add their own
        # description on top — see requested_classes().
        self._persistent_classes: set = set()

        if mission_path and os.path.exists(mission_path):
            self._load_mission(mission_path)

        if live_jsonl_path:
            try:
                open(live_jsonl_path, "w").close()   # truncate prior session
            except OSError as e:
                print(f"[hypervisor] couldn't truncate {live_jsonl_path}: {e}")
            threading.Thread(
                target=self._tail_loop, args=(live_jsonl_path,), daemon=True
            ).start()

    # ---- ingestion -------------------------------------------------------

    def _load_mission(self, path):
        with open(path, "r") as f:
            for raw in f:
                cmd = self._parse_line(raw)
                if cmd is None:
                    continue
                self._queue.put(cmd)
                print(f"[hypervisor] queued from mission: {cmd.verb} {cmd.args}")

    # Config verbs (leading underscore) bypass the flight queue and mutate
    # Hypervisor state in place. _parse_line lets them through; the tail
    # loop dispatches them via _handle_config.
    _CONFIG_VERBS = {"_classes"}

    def _parse_line(self, raw):
        s = raw.strip()
        if not s or s.startswith("#"):
            return None
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            print(f"[hypervisor] bad JSON: {s!r} ({e})")
            return None
        verb = obj.get("verb")
        if verb not in VERBS and verb not in self._CONFIG_VERBS:
            print(f"[hypervisor] unknown verb: {verb!r}  (valid: {list(VERBS)})")
            return None
        return Command(
            verb=verb,
            args=obj.get("args", {}) or {},
            priority=obj.get("priority", "normal"),
            raw_text=s,
        )

    def _handle_config(self, cmd) -> None:
        if cmd.verb == "_classes":
            args = cmd.args or {}
            if "set" in args:
                items = {str(s).strip().lower() for s in args["set"] if str(s).strip()}
                with self._lock:
                    self._persistent_classes = items
                print(f"[hypervisor] persistent YOLO classes: {sorted(items)}")
            elif args.get("clear"):
                with self._lock:
                    self._persistent_classes = set()
                print("[hypervisor] persistent YOLO classes cleared")
            elif args.get("list"):
                with self._lock:
                    cl = sorted(self._persistent_classes)
                print(f"[hypervisor] persistent YOLO classes: {cl}")

    def _tail_loop(self, path):
        """Daemon thread: poll the live JSONL file for new lines."""
        last_size = 0
        while True:
            try:
                size = os.path.getsize(path)
            except OSError:
                size = 0
            if size < last_size:    # truncated externally
                last_size = 0
            if size > last_size:
                try:
                    with open(path, "r") as f:
                        f.seek(last_size)
                        chunk = f.read()
                        last_size = f.tell()
                except OSError:
                    chunk = ""
                for raw in chunk.splitlines():
                    cmd = self._parse_line(raw)
                    if cmd is None:
                        continue
                    if cmd.verb in self._CONFIG_VERBS:
                        self._handle_config(cmd)
                    elif cmd.verb == "abort":
                        self._drain_and_set(cmd)
                        print("[hypervisor] ABORT - queue cleared")
                    else:
                        self._queue.put(cmd)
                        print(f"[hypervisor] queued live: {cmd.verb} {cmd.args}")
            time.sleep(0.1)

    def _drain_and_set(self, cmd):
        with self._lock:
            try:
                while True:
                    self._queue.get_nowait()
            except queue.Empty:
                pass
            self._active = cmd

    # ---- step --------------------------------------------------------------

    def step(self, ds: DroneState) -> ControlIntent:
        with self._lock:
            if self._active is None:
                try:
                    self._active = self._queue.get_nowait()
                    print(f"[hypervisor] activate: {self._active.verb} {self._active.args}")
                except queue.Empty:
                    return ControlIntent(
                        target_altitude=ds.z,
                        accept_brake=False,
                        accept_yaw_avoid=False,
                        accept_climb_avoid=False,
                        status="idle (queue empty)",
                    )

            cmd = self._active
            executor = VERBS[cmd.verb]
            intent, complete = executor(cmd, ds)
            if cmd.priority == "force":
                intent.is_force = True

            if complete:
                print(f"[hypervisor] complete: {cmd.verb} {cmd.args}")
                self._active = None

            return intent

    def requested_classes(self):
        """Class names the detector should scan for this tick. Union of:
          - the operator's persistent class set (from `classes set ...`)
          - the active command's `description` if it's a YOLO-using verb.
        Empty list = YOLO can idle this tick."""
        with self._lock:
            cmd = self._active
            classes = set(self._persistent_classes)
        if cmd is not None and cmd.verb in ("look_for", "approach", "orbit"):
            desc = (cmd.args.get("description") or "").strip().lower()
            if desc:
                classes.add(desc)
        return sorted(classes)
