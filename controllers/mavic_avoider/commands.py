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
    roll_rate: float = 0.0               # [-1, 1]; sideways STRAFE, + = left.
                                         # Multiplied by INTENT_ROLL_GAIN. Lets a
                                         # verb command lateral motion (e.g. orbit
                                         # strafes around a target) — avoidance
                                         # roll is added on top of this.
    target_altitude: float = 2.0         # absolute meters
    accept_brake: bool = True            # avoidance may reduce forward_speed
    accept_yaw_avoid: bool = True        # avoidance may add a yaw correction
    accept_climb_avoid: bool = True      # avoidance may bias altitude up
    avoid_authority: float = 1.0         # scales avoidance roll/yaw strength in
                                         # [0,1]. 1.0 = full. Used to CAP the bank
                                         # angle in maneuvers where the avoider
                                         # would otherwise over-roll (e.g. the
                                         # high-altitude sweep, where the ground
                                         # in view made it slam roll and flip).
                                         # Avoidance stays ON — just can't bank
                                         # hard enough to tip the airframe.
    is_force: bool = False               # bypass ALL avoidance (hard override)
    preemptible: bool = False            # a holding/idle-ish state that should
                                         # YIELD to any queued command so the
                                         # operator can take over without ABORT
                                         # (see Hypervisor.step cooperative
                                         # preemption). Default False = run to
                                         # completion like every other verb.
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
        preemptible=True,   # hover until the operator's NEXT command arrives,
                            # which preempts it (see Hypervisor.step). Without
                            # this, abort stayed active forever and blocked the
                            # queue — no command after an ABORT would ever run.
        status="ABORT - hover (force)",
    )
    return intent, False    # never auto-completes; preempted by next command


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

LOOK_SCAN_RATE   = 0.3    # rad/s yaw while searching (legacy; see SEARCH_* below)
LOOK_YAW_GAIN    = 1.2    # how aggressively to centre the target
LOOK_FORWARD_MAX = 0.6    # peak forward speed when target is dead-centre
LOOK_CLOSE_FRAC  = 0.25   # bbox area / frame area at which we're "close enough"

# ---- look_for acquire/lock state machine ------------------------------------
# look_for runs: SEARCH (volume sweep) -> CONFIRM (a glimpse interrupts the
# sweep; centre & verify the target stays matched before committing, so a
# 1-frame edge detection during a fast yaw isn't lost) -> LOCK (HALT in place
# and just yaw to keep the target centred — a stationary lock, not an
# approach). LOCK is preemptible: it yields to any queued command, so issuing
# the next op (Orbit/Approach/Hold) takes over without ABORT. If the target is
# lost in LOCK past a grace window, it drops back to SEARCH to re-acquire.
CONFIRM_TIME       = 0.4   # s a candidate must stay matched to commit to LOCK
CONFIRM_CENTER_TOL = 0.5   # |lateral| must be within this to confirm-lock
HOLD_LOST_GRACE    = 2.0   # s to hover waiting for re-acquire before re-searching
# Lock-on yaw control. The effective P gain is LOCK_YAW_GAIN × INTENT_YAW_GAIN
# (1.5); the old 1.2 made it 1.8 vs only 1.0 yaw-rate damping → underdamped, so
# centering a far/tiny target built yaw momentum, overshot, and flung it off the
# frame. Keep it GENTLE: just hold the target in frame, don't snap to centre.
LOCK_CENTER_DEADBAND = 0.15  # within this fraction of centre => good enough, yaw 0
LOCK_YAW_GAIN        = 0.5   # P gain on lateral (× INTENT_YAW_GAIN downstream)
LOCK_YAW_MAX         = 0.30  # clamp on the lock yaw command — caps momentum

# High-altitude orbit sweep — escalation when the low volume sweep fails to find
# the target at all (never locked, search timed out). Climb to a vantage point
# and fly a banked circle (steady yaw + forward) scanning a wide area from above;
# give up to idle if still nothing after HIGH_SWEEP_TIMEOUT.
HIGH_SWEEP_ALT     = 8.0   # m to climb to (operator can override via `sweep_alt`)
HIGH_SWEEP_YAW     = 0.45  # rad/s orbit yaw (< blur threshold so detection works)
HIGH_SWEEP_FWD     = 0.35  # forward speed -> circular orbit path
HIGH_SWEEP_TIMEOUT = 45.0  # s of high orbit before giving up to idle
HIGH_SWEEP_AVOID_AUTH = 0.4  # cap avoidance bank authority up high (avoidance
                             # stays on; just can't over-roll into a flip)
# Robust target selection — the sim's YOLO-World fires spurious low-confidence
# "car" hits at frame edges that were teleporting the lock around. Reject them:
LOCK_MIN_CONF      = 0.40  # ignore matches below this confidence
LOCK_MAX_JUMP      = 0.45  # once locked, reject a match farther than this
                           # (normalised centre distance) from the current lock
LOCK_LAT_EMA       = 0.5   # smoothing on the steering lateral (0=raw, →1=sticky)


def _match_near(detections, description, ref_xy, frame_w, frame_h,
                max_jump, min_conf):
    """Pick the matching detection to steer to.

    Filters by label (substring either way) and a confidence floor. If `ref_xy`
    (the current lock's normalised centre, components in [-1,1]) is given, picks
    the candidate NEAREST it within `max_jump` — continuity gating that ignores
    edge false-positives. With ref_xy=None (not yet locked) picks highest conf.
    """
    desc = description.lower()
    best = None
    best_key = None
    for det in detections or []:
        lab = det.label.lower()
        if not (desc in lab or lab in desc):
            continue
        if det.confidence < min_conf:
            continue
        if ref_xy is not None:
            cxn = (det.x_center - frame_w / 2.0) / (frame_w / 2.0)
            cyn = (det.y_center - frame_h / 2.0) / (frame_h / 2.0)
            dist = ((cxn - ref_xy[0]) ** 2 + (cyn - ref_xy[1]) ** 2) ** 0.5
            if dist > max_jump:
                continue
            key = -dist              # nearest to the lock wins
        else:
            key = det.confidence     # no lock yet -> most confident wins
        if best is None or key > best_key:
            best, best_key = det, key
    return best


def _target_geom(target):
    """(lateral, size_frac, centred) for a detection/track in its own frame.
    lateral ∈ [-1,1] (+ = right of centre); size_frac = bbox area / frame area;
    centred ∈ [0,1] (1 = dead centre)."""
    lateral   = (target.x_center - target.frame_w / 2.0) / (target.frame_w / 2.0)
    size_frac = (target.width * target.height) / max(1, target.frame_w * target.frame_h)
    centred   = max(0.0, 1.0 - abs(lateral))
    return lateral, size_frac, centred


# ---- Search sweep pattern (look_for when the target isn't visible) ----------
# A static yaw-spin only ever sees the ring visible from ONE point — a target
# that's occluded (behind a tree/building) or beyond detection range at that
# spot never enters frame, so the drone can spin forever beside it. With no
# GPS/position-hold here, we can't fly a surveyed lawnmower; instead we run an
# open-loop, time-sequenced 3-phase state machine that sweeps a VOLUME:
#
#   SCAN   — hover, yaw one full revolution to check every bearing (where most
#            acquisitions happen). Yaw stays under BLUR_YAW_THRESHOLD (1.0) so
#            the detector isn't blur-skipped mid-look.
#   TURN   — re-aim to a fresh heading so the next leg fans out, not retraces.
#   CRUISE — translate forward to a new vantage point (avoidance fully on).
#
# Each completed leg steps the search altitude through a band so the vertical
# viewpoint also varies (see over/under occluders). The cycle repeats, fanning
# outward, until YOLO acquires the target or the verb times out.
SEARCH_SCAN_RATE   = 0.6              # rad/s yaw in SCAN/TURN (< 1.0 blur skip)
SEARCH_SCAN_REVS   = 1.0             # full look-arounds per SCAN phase
SEARCH_TURN_RAD    = math.radians(120)  # heading advance between legs
SEARCH_CRUISE_TIME = 3.0             # s of forward translation per leg
SEARCH_CRUISE_SPD  = 0.5             # forward speed during CRUISE
SEARCH_ALT_BANDS   = (0.0, 2.0, -1.0)   # m offsets from base alt, cycled per leg
SEARCH_MIN_ALT     = 1.0             # floor for the search altitude (never descend
                                     # into the ground on a low band / pre-takeoff)

SEARCH_SCAN_TIME   = (2.0 * math.pi * SEARCH_SCAN_REVS) / SEARCH_SCAN_RATE
SEARCH_TURN_TIME   = SEARCH_TURN_RAD / SEARCH_SCAN_RATE


def _search_pattern(cmd, ds, base_alt, label, elapsed, timeout):
    """3-phase volume sweep used while a look_for has no visible target.

    Drives the drone through SCAN -> TURN -> CRUISE legs (see the SEARCH_*
    block above), advancing through altitude bands each leg. Returns a
    ControlIntent. Phase/leg state lives in cmd.state under the `srch_` prefix
    so a re-acquisition can reset it cleanly (see _exec_look_for)."""
    st = cmd.state
    if "srch_phase" not in st:
        st["srch_phase"] = "scan"
        st["srch_phase_t"] = ds.t
        st["srch_leg"] = 0

    phase_elapsed = ds.t - st["srch_phase_t"]
    leg = st["srch_leg"]
    # Floor at SEARCH_MIN_ALT so a low band (or a look_for issued before takeoff,
    # base_alt≈0.1) never commands a descent into the ground.
    alt = max(SEARCH_MIN_ALT, base_alt + SEARCH_ALT_BANDS[leg % len(SEARCH_ALT_BANDS)])

    def _advance(next_phase, bump_leg=False):
        st["srch_phase"] = next_phase
        st["srch_phase_t"] = ds.t
        if bump_leg:
            st["srch_leg"] = leg + 1

    phase = st["srch_phase"]
    tag = f"look_for {label!r} [search]"
    common = dict(target_altitude=alt,
                  accept_brake=True, accept_climb_avoid=True)

    if phase == "scan":
        if phase_elapsed >= SEARCH_SCAN_TIME:
            _advance("turn")
        return ControlIntent(
            yaw_rate=SEARCH_SCAN_RATE,
            accept_yaw_avoid=False,        # own yaw for a clean revolution
            status=f"{tag} SCAN leg{leg} alt={alt:.1f} ({elapsed:.0f}/{timeout:.0f}s)",
            **common,
        )

    if phase == "turn":
        if phase_elapsed >= SEARCH_TURN_TIME:
            _advance("cruise")
        return ControlIntent(
            yaw_rate=SEARCH_SCAN_RATE,
            accept_yaw_avoid=False,
            status=f"{tag} TURN leg{leg} alt={alt:.1f}",
            **common,
        )

    # cruise — translate to a new vantage, let avoidance steer us clear
    if phase_elapsed >= SEARCH_CRUISE_TIME:
        _advance("scan", bump_leg=True)
    return ControlIntent(
        forward_speed=SEARCH_CRUISE_SPD,
        accept_yaw_avoid=True,
        status=f"{tag} CRUISE leg{leg} alt={alt:.1f}",
        **common,
    )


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
        cmd.state["lf_state"] = "search"
    timeout = float(cmd.args.get("timeout", 60.0))
    elapsed = ds.t - cmd.state["start_t"]
    base_alt = cmd.state["altitude"]
    high_alt = float(cmd.args.get("sweep_alt", HIGH_SWEEP_ALT))

    state = cmd.state["lf_state"]

    # Frame dims (the NCC tracker and YOLO share the camera).
    if ds.frame_bgr is not None:
        frame_h, frame_w = ds.frame_bgr.shape[:2]
    elif ds.detections:
        frame_w, frame_h = ds.detections[0].frame_w, ds.detections[0].frame_h
    else:
        frame_w, frame_h = 400, 240

    # Per-frame signal: NCC PIXEL tracker first (seeded from a YOLO hit), YOLO
    # as fallback/seed. The tracker yields a fresh bbox EVERY frame, bridging
    # the gaps between slow CPU-YOLO detections. The YOLO pick is continuity-
    # gated against the current lock so spurious edge detections can't teleport
    # it; once we have a lock we only accept a hit NEAR it.
    ref_xy   = cmd.state.get("lock_xy")
    yolo_det = _match_near(ds.detections, description, ref_xy,
                           frame_w, frame_h, LOCK_MAX_JUMP, LOCK_MIN_CONF)
    if (yolo_det is not None and ds.tracker is not None
            and getattr(ds.tracker, "is_lost", True)):
        _seed_tracker_from_detection(ds, yolo_det)

    # Vet the NCC tracker box: on a tiny low-texture target it can drift onto a
    # background patch at the edge and hijack the lock. If it jumps beyond
    # LOCK_MAX_JUMP from the current lock, distrust it and reset the tracker.
    trk = None
    if ds.tracked_box is not None:
        x, y, w, h = ds.tracked_box
        tcx = ((x + w / 2.0) - frame_w / 2.0) / (frame_w / 2.0)
        tcy = ((y + h / 2.0) - frame_h / 2.0) / (frame_h / 2.0)
        if ref_xy is None or (((tcx - ref_xy[0]) ** 2
                               + (tcy - ref_xy[1]) ** 2) ** 0.5) <= LOCK_MAX_JUMP:
            trk = (tcx, tcy, (w * h) / max(1, frame_w * frame_h))
        elif ds.tracker is not None:
            ds.tracker.reset()        # drifted off the lock — drop it

    if trk is not None:
        cx_n, cy_n, size_frac = trk
        conf, source = 1.0, "TRK"
    elif yolo_det is not None:
        cx_n = (yolo_det.x_center - frame_w / 2.0) / (frame_w / 2.0)
        cy_n = (yolo_det.y_center - frame_h / 2.0) / (frame_h / 2.0)
        size_frac = (yolo_det.width * yolo_det.height) / max(1, frame_w * frame_h)
        conf, source = yolo_det.confidence, "YOLO"
    else:
        cx_n = cy_n = size_frac = conf = 0.0
        source = None
    has_signal = source is not None

    if has_signal:
        cmd.state["lock_xy"] = (cx_n, cy_n)        # remember for continuity gate
        # EMA-smooth the steering signal so one jumpy frame doesn't whip the yaw.
        lateral = (LOCK_LAT_EMA * cmd.state.get("lat_ema", cx_n)
                   + (1.0 - LOCK_LAT_EMA) * cx_n)
        cmd.state["lat_ema"] = lateral
    else:
        lateral = 0.0

    def _sweep():
        return _search_pattern(cmd, ds, base_alt, description, elapsed, timeout)

    def _clear_sweep():
        for k in ("srch_phase", "srch_phase_t", "srch_leg"):
            cmd.state.pop(k, None)

    def _drop_lock():
        # Release the NCC tracker AND the continuity memory so a stale background
        # patch / position isn't carried into the next acquisition. Also reset
        # the search escalation so a re-search starts fresh at LOW altitude.
        if ds.tracker is not None:
            ds.tracker.reset()
        cmd.state.pop("lock_xy", None)
        cmd.state.pop("lat_ema", None)
        cmd.state["search_mode"] = "low"
        cmd.state.pop("high_t", None)

    def _continue_search():
        # No-signal searching behaviour, escalating:
        #   LOW volume sweep -> (timeout, never locked) HIGH orbit sweep -> give up.
        # Once we've ever locked we stay LOW (target is known to be nearby), so a
        # lost lock re-searches the area instead of climbing away.
        mode = cmd.state.get("search_mode", "low")
        if mode == "low":
            if (not cmd.state.get("ever_locked")) and elapsed >= timeout:
                cmd.state["search_mode"] = "high"   # escalate: find failed
                cmd.state["high_t"] = ds.t
                _clear_sweep()
                mode = "high"
            else:
                return _sweep(), False
        # HIGH orbit sweep. Avoidance stays fully ON (it must — there can be real
        # obstacles up here), but its bank authority is CAPPED (avoid_authority):
        # at altitude the ground in view made the avoider slam roll to ±3-4 and
        # oscillate into a flip. The cap lets it steer/brake but never bank hard
        # enough to tip over. We also ASCEND STRAIGHT UP first (no forward), so
        # we don't drive into anything while climbing; only at altitude do we add
        # the orbital forward motion.
        high_elapsed = ds.t - cmd.state.get("high_t", ds.t)
        if high_elapsed >= HIGH_SWEEP_TIMEOUT:
            return ControlIntent(
                target_altitude=high_alt, avoid_authority=HIGH_SWEEP_AVOID_AUTH,
                status=f"look_for {description!r} [HIGH-SWEEP] not found — giving up",
            ), True
        if ds.z < high_alt - 1.0:
            # Ascending — go straight up while yaw-scanning, no forward motion.
            return ControlIntent(
                forward_speed=0.0, yaw_rate=HIGH_SWEEP_YAW,
                target_altitude=high_alt, avoid_authority=HIGH_SWEEP_AVOID_AUTH,
                accept_climb_avoid=False,   # own the climb to high_alt
                status=(f"look_for {description!r} [HIGH-SWEEP] ascending "
                        f"{ds.z:.1f}->{high_alt:.0f}m"),
            ), False
        return ControlIntent(
            forward_speed=HIGH_SWEEP_FWD, yaw_rate=HIGH_SWEEP_YAW,
            target_altitude=high_alt, avoid_authority=HIGH_SWEEP_AVOID_AUTH,
            accept_climb_avoid=False,       # hold orbit altitude
            status=(f"look_for {description!r} [HIGH-SWEEP] orbit alt={high_alt:.0f}m "
                    f"({high_elapsed:.0f}/{HIGH_SWEEP_TIMEOUT:.0f}s)"),
        ), False

    def _centering_yaw(lat):
        # Gentle, rate-limited P term. Wide deadband (keep-in-frame, don't snap),
        # low gain and a hard clamp so the drone can't build the yaw momentum that
        # was overshooting and sweeping a far/tiny target off the edge. The main
        # loop's AVOID_YAW_DAMPING (×yaw_rate) supplies the derivative damping.
        if abs(lat) < LOCK_CENTER_DEADBAND:
            return 0.0
        return max(-LOCK_YAW_MAX, min(LOCK_YAW_MAX, -lat * LOCK_YAW_GAIN))

    # ---- SEARCH: volume sweep, escalating to a high orbit sweep on failure ---
    if state == "search":
        if not has_signal:
            return _continue_search()
        # Glimpse -> stop sweeping and verify before committing. Hold whatever
        # altitude we're currently at (low search ground level OR high-sweep
        # vantage) so confirming up high doesn't snap the drone back down.
        _clear_sweep()
        cmd.state["lf_state"] = "confirm"
        cmd.state["confirm_t"] = ds.t
        cmd.state["confirm_alt"] = ds.z
        state = "confirm"

    # ---- CONFIRM: centre the glimpse, require it to persist ------------------
    if state == "confirm":
        if not has_signal:
            cmd.state["lf_state"] = "search"      # false glimpse -> resume sweep
            _drop_lock()
            return _continue_search()
        confirm_alt = cmd.state.get("confirm_alt", base_alt)
        held = ds.t - cmd.state["confirm_t"]
        if held >= CONFIRM_TIME and abs(lateral) <= CONFIRM_CENTER_TOL:
            cmd.state["lf_state"] = "hold"
            cmd.state["ever_locked"] = True
            cmd.state["lock_alt"] = ds.z   # freeze at the altitude we locked at
        return ControlIntent(
            yaw_rate=_centering_yaw(lateral), target_altitude=confirm_alt,
            accept_brake=True, accept_yaw_avoid=False, accept_climb_avoid=False,
            status=(f"look_for {description!r} [confirm/{source}] lat={lateral:+.2f} "
                    f"{held:.1f}/{CONFIRM_TIME:.1f}s"),
        ), False

    # ---- LOCK: stop translating, hover and keep the target centred ----------
    # On finding the target the drone HALTS whatever it was doing (no forward
    # motion) and just yaws to hold it centred — a stationary lock, not an
    # approach. It stays locked indefinitely and yields to the next command.
    lock_alt = cmd.state.get("lock_alt", base_alt)
    if not has_signal:
        # Lost while locked: hover in place for a grace window, then re-search.
        cmd.state.setdefault("lost_t", ds.t)
        lost_for = ds.t - cmd.state["lost_t"]
        if lost_for >= HOLD_LOST_GRACE:
            cmd.state["lf_state"] = "search"
            cmd.state.pop("lost_t", None)
            _drop_lock()
            return _continue_search()
        return ControlIntent(
            target_altitude=lock_alt, preemptible=True,
            accept_brake=True, accept_yaw_avoid=False, accept_climb_avoid=False,
            status=(f"look_for {description!r} [LOCKED] reacquiring "
                    f"{lost_for:.1f}/{HOLD_LOST_GRACE:.1f}s"),
        ), False

    cmd.state.pop("lost_t", None)
    return ControlIntent(
        forward_speed=0.0,            # halted — locked in place, not approaching
        yaw_rate=_centering_yaw(lateral),   # keep the target centred (the "lock")
        target_altitude=lock_alt,
        preemptible=True,             # yield to the operator's next command
        accept_brake=True, accept_yaw_avoid=False, accept_climb_avoid=False,
        status=(f"look_for {description!r} [LOCKED/{source}] lat={lateral:+.2f} "
                f"size={size_frac*100:.0f}% conf={conf:.2f}"),
    ), False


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


# ---- orbit: circle a target along its perimeter ----------------------------
#
# Args:
#   description    str   e.g. "house"  — the target to circle and keep in view
#   direction      str   left | right   strafe sense (left = strafe to drone's left)
#   radius_class   str   near | mid | far  — distance to hold (via target size)
#   timeout        float seconds, default 12.0 — burst length; re-emit to continue
#
# How it works (true quadcopter orbit, target-watching):
#   The drone STRAFES sideways (roll) — that lateral motion is what carries it
#   around the perimeter — while YAWING to keep the target centred in frame, and
#   nudging FORWARD/BACK to hold the target's on-screen size (== distance) steady.
#   Strafe = tangential velocity; the centring yaw automatically supplies the
#   matching turn rate, so the geometry traces a circle around the target with
#   the camera locked on it the whole way. (The old version did forward+yaw,
#   which just pivoted in place when forward was braked and never faced the
#   target.) With no live target it falls back to a blind strafe+drift sweep.

ORBIT_TIMEOUT_DEFAULT   = 12.0
ORBIT_STRAFE_BY_RADIUS  = {"near": 0.45, "mid": 0.60, "far": 0.75}  # roll_rate
ORBIT_SIZE_SETPOINT     = {"near": 0.20, "mid": 0.10, "far": 0.05}  # target frac
ORBIT_YAW_GAIN          = 1.3    # how hard to yaw to keep the target centred
ORBIT_RADIUS_GAIN       = 3.0    # fwd/back per unit of size error (radius hold)
ORBIT_FWD_CLAMP         = 0.4    # cap the radius-hold forward/back command


def _exec_orbit(cmd, ds):
    if "start_t" not in cmd.state:
        cmd.state["start_t"]      = ds.t
        cmd.state["altitude"]     = ds.z
        cmd.state["last_lateral"] = 0.0

    description  = (cmd.args.get("description") or "").strip()
    direction    = (cmd.args.get("direction") or "left").strip().lower()
    radius_class = (cmd.args.get("radius_class") or "mid").strip().lower()
    timeout      = float(cmd.args.get("timeout", ORBIT_TIMEOUT_DEFAULT))
    elapsed      = ds.t - cmd.state["start_t"]

    strafe_mag = ORBIT_STRAFE_BY_RADIUS.get(radius_class, ORBIT_STRAFE_BY_RADIUS["mid"])
    size_set   = ORBIT_SIZE_SETPOINT.get(radius_class, ORBIT_SIZE_SETPOINT["mid"])
    # direction "left" strafes to the drone's LEFT (roll_rate positive). "right"
    # strafes right. Either traces the perimeter; the sense is just which way.
    strafe = strafe_mag if direction not in ("right", "cw", "clockwise") else -strafe_mag

    if ds.frame_bgr is not None:
        frame_h, frame_w = ds.frame_bgr.shape[:2]
    elif ds.detections:
        frame_w, frame_h = ds.detections[0].frame_w, ds.detections[0].frame_h
    else:
        frame_w, frame_h = 640, 480

    # Acquire the target signal: tracker lock first (per-frame fresh), else YOLO.
    lateral = size_frac = None
    tag = ""
    if description:
        if ds.tracked_box is not None:
            lateral, size_frac = _track_to_normalized(ds.tracked_box, frame_w, frame_h)
            tag = f" [TRK lat={lateral:+.2f} sz={size_frac*100:.0f}%]"
        else:
            yolo_target = _best_match(ds.detections, description)
            if yolo_target is not None:
                lateral   = (yolo_target.x_center - frame_w / 2.0) / (frame_w / 2.0)
                size_frac = (yolo_target.width * yolo_target.height) / max(1, frame_w * frame_h)
                if ds.tracker is not None:
                    _seed_tracker_from_detection(ds, yolo_target)
                tag = f" [YOLO lat={lateral:+.2f} sz={size_frac*100:.0f}%]"

    if lateral is not None:
        # Locked on: yaw to centre the target, hold radius via its size.
        cmd.state["last_lateral"] = lateral
        yaw = max(-1.0, min(1.0, -lateral * ORBIT_YAW_GAIN))
        size_err = size_frac - size_set            # +ve => too close => back off
        fwd = max(-ORBIT_FWD_CLAMP, min(ORBIT_FWD_CLAMP, -size_err * ORBIT_RADIUS_GAIN))
        status = (f"orbit {description!r} dir={direction} r={radius_class}{tag} "
                  f"{elapsed:.1f}/{timeout:.1f}s")
    else:
        # No live target — keep strafing (so it still sweeps) and yaw gently back
        # toward where the target last was, to re-acquire it.
        last = cmd.state["last_lateral"]
        yaw = max(-1.0, min(1.0, -last * ORBIT_YAW_GAIN * 0.6)) if last else 0.0
        fwd = 0.0
        status = (f"orbit {description or '<no target>'!r} [SEARCH] dir={direction} "
                  f"r={radius_class} {elapsed:.1f}/{timeout:.1f}s")

    intent = ControlIntent(
        forward_speed=fwd,
        yaw_rate=yaw,
        roll_rate=strafe,
        target_altitude=cmd.state["altitude"],
        # Orbit owns all axes — avoidance roll/brake would fight the strafe and
        # radius-hold, so they're disabled for the duration of the burst.
        accept_brake=False, accept_yaw_avoid=False, accept_climb_avoid=False,
        status=status,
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
                    # Idle hover STILL avoids obstacles. compute_avoidance() is
                    # proximity-gated — it returns all-zeros until an obstacle
                    # occupies enough of the view (severity > 0), so leaving these
                    # on doesn't make a calm hover drift on detector noise; it only
                    # kicks in when something actually gets close. accept_brake is a
                    # no-op at zero forward speed but kept on for symmetry; the
                    # meaningful ones at hover are the roll/yaw strafe and climb,
                    # which back the drone away from / over a near obstacle.
                    return ControlIntent(
                        target_altitude=ds.z,
                        accept_brake=True,
                        accept_yaw_avoid=True,
                        accept_climb_avoid=True,
                        status="idle (hover + avoid)",
                    )

            cmd = self._active
            executor = VERBS[cmd.verb]
            intent, complete = executor(cmd, ds)
            if cmd.priority == "force":
                intent.is_force = True

            # Cooperative preemption: a command in an interruptible holding
            # state (e.g. look_for's HOLD) yields to any queued command so the
            # operator can take over (Orbit/Approach/Hold) without an ABORT.
            if intent.preemptible and not complete and not self._queue.empty():
                print(f"[hypervisor] preempt {cmd.verb}: queued command waiting")
                complete = True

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
