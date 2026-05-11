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


VERBS = {
    "takeoff":  _exec_takeoff,
    "hold":     _exec_hold,
    "forward":  _exec_forward,
    "turn":     _exec_turn,
    "climb":    _exec_climb,
    "land":     _exec_land,
    "abort":    _exec_abort,
    "look_for": _exec_look_for,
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
        if verb not in VERBS:
            print(f"[hypervisor] unknown verb: {verb!r}  (valid: {list(VERBS)})")
            return None
        return Command(
            verb=verb,
            args=obj.get("args", {}) or {},
            priority=obj.get("priority", "normal"),
            raw_text=s,
        )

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
                    if cmd.verb == "abort":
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
        """Class names the active command needs the detector to look for.
        Empty list = no detection needed (controller can skip YOLO-World)."""
        with self._lock:
            cmd = self._active
        if cmd is None or cmd.verb != "look_for":
            return []
        desc = (cmd.args.get("description") or "").strip().lower()
        return [desc] if desc else []
