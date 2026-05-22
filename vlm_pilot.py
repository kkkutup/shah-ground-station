"""
VLM Pilot — VLM-driven autonomous navigation.
============================================

A worker thread that ticks every TICK_INTERVAL_S seconds:

  1. Reads the latest raw camera frame (PNG file written by the controller).
  2. Calls Kimi K2.6 via llm_backend.call_pilot() with:
       - the frame
       - the mission goal
       - the last N memory entries (continuity across turns)
  3. Receives back {scene, plan_step, verb, args, memory_note, done}.
  4. Writes the verb to /tmp/mavic_commands.jsonl — the Hypervisor's tail
     loop picks it up exactly as if a human had typed it. The existing
     veto+nudge avoidance still wraps every action.
  5. Appends memory_note (with timestamp + verb) to the memory file.
  6. If done=true → exit the loop. Caller can read final status.

Why this design:
  - The pilot is a pure command SOURCE. mavic_avoider doesn't know it exists.
    Zero coupling with the controller code; one process, one file contract.
  - The model gets a fresh frame every tick so its plan can react to reality.
  - Memory is append-only JSONL — easy to tail, diff, replay.
  - Stop() is thread-safe (Event). Status() returns the latest decision so
    the UI can show what the pilot is currently planning.

Memory format (one JSON object per line):
  {"t": <unix seconds>, "verb": "turn", "args": {...},
   "scene": "...", "plan_step": "...", "note": "..."}

Usage:
    pilot = VlmPilot(
        goal="circle the house",
        frame_path="/tmp/mavic_raw.png",
        command_path="/tmp/mavic_commands.jsonl",
        memory_path="/tmp/mavic_pilot_memory.jsonl",
        tick_interval_s=2.5,
    )
    pilot.start()              # spawns daemon thread
    ...
    status = pilot.status()    # returns dict snapshot of last tick
    pilot.stop()               # signals graceful exit
"""

from __future__ import annotations

import collections
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from dotenv_loader import load_dotenv
load_dotenv()

import llm_backend


# Pilot tick rate. 2-3s is the sweet spot for Kimi K2.6 latency: long enough
# that the previous short verb has finished executing, short enough that the
# drone stays reactive. Tune via env or constructor.
DEFAULT_TICK_INTERVAL_S = float(os.environ.get("PILOT_TICK_INTERVAL_S", "2.5"))

# How many prior memory entries to feed back to the model each turn. Larger =
# more context for long missions; smaller = cheaper + less chance the model
# gets distracted by stale observations. 10 is a reasonable default.
DEFAULT_MEMORY_WINDOW = int(os.environ.get("PILOT_MEMORY_WINDOW", "10"))

# Frame-buffer cadence + depth. 5 Hz × 10 frames = ~2 s of history per call.
# At higher cadence the deque just stays current; at lower depth the model
# sees less motion context. Both tunable via env.
DEFAULT_BUFFER_HZ    = float(os.environ.get("PILOT_FRAME_BUFFER_HZ",    "5.0"))
DEFAULT_BUFFER_DEPTH = int(  os.environ.get("PILOT_FRAME_BUFFER_DEPTH", "10"))

# Verbs the model is allowed to emit. Anything outside this set is dropped
# with a warning (keeps Kimi from inventing verbs that don't exist).
# `approach` and `orbit` are the semantic verbs the pilot prompt prefers;
# the others are kept available for explicit micro-moves or legacy paths.
ALLOWED_VERBS = {
    "approach", "orbit",
    "forward", "turn", "climb", "hold", "land", "abort",
}

# When the pilot emits `climb` with a categorical "direction" arg (the new
# prompt's contract), translate to the numeric "delta" the executor expects.
_CLIMB_DELTA_BY_DIRECTION = {"up": 1.0, "down": -1.0}


class FrameBuffer:
    """Background poller that maintains a rolling buffer of recent camera
    frames. The pilot reads `snapshot()` each tick and sends the whole list
    to the VLM as multi-image input, so the model can reason about motion
    instead of a single frozen frame.

    Polls a single PNG file (atomic-written by the Webots controller). Uses
    mtime to skip duplicates so a slow producer doesn't fill the buffer with
    copies of the same frame.
    """

    def __init__(self,
                 frame_path: str = "/tmp/mavic_raw.png",
                 poll_hz: float = DEFAULT_BUFFER_HZ,
                 depth: int = DEFAULT_BUFFER_DEPTH):
        self._frame_path = frame_path
        self._interval = 1.0 / max(0.1, poll_hz)
        self._frames: "collections.deque[bytes]" = collections.deque(
            maxlen=max(1, depth))
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_mtime: float = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._run, name="FrameBuffer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def snapshot(self) -> list:
        """Return the current contents oldest-first. Cheap copy under lock."""
        with self._lock:
            return list(self._frames)

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                mtime = os.path.getmtime(self._frame_path)
                if mtime != self._last_mtime:
                    with open(self._frame_path, "rb") as f:
                        data = f.read()
                    if data:
                        with self._lock:
                            self._frames.append(data)
                        self._last_mtime = mtime
            except OSError:
                # Frame file not yet present (controller still booting), or a
                # mid-write race. Either way: back off and retry.
                pass
            self._stop_evt.wait(self._interval)


@dataclass
class PilotStatus:
    """Snapshot of the pilot's most recent decision."""
    tick: int = 0
    last_verb: Optional[str] = None
    last_args: dict = field(default_factory=dict)
    last_scene: str = ""
    last_plan_step: str = ""
    last_note: str = ""
    last_error: Optional[str] = None
    done: bool = False
    started_at: float = 0.0
    last_tick_at: float = 0.0


class VlmPilot:
    def __init__(self,
                 goal: str,
                 frame_path: str = "/tmp/mavic_raw.png",
                 command_path: str = "/tmp/mavic_commands.jsonl",
                 memory_path: str = "/tmp/mavic_pilot_memory.jsonl",
                 tick_interval_s: float = DEFAULT_TICK_INTERVAL_S,
                 memory_window: int = DEFAULT_MEMORY_WINDOW,
                 buffer_hz: float = DEFAULT_BUFFER_HZ,
                 buffer_depth: int = DEFAULT_BUFFER_DEPTH,
                 inherit_memory: bool = False):
        if not goal.strip():
            raise ValueError("VlmPilot needs a non-empty goal.")
        self.goal = goal.strip()
        self.frame_path = frame_path
        self.command_path = command_path
        self.memory_path = memory_path
        self.tick_interval_s = tick_interval_s
        self.memory_window = memory_window

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status_lock = threading.Lock()
        self._status = PilotStatus()

        # Rolling frame buffer: gives the model a ~2 s clip of motion each
        # tick instead of a single stale snapshot.
        self._buffer = FrameBuffer(
            frame_path=frame_path,
            poll_hz=buffer_hz,
            depth=buffer_depth,
        )

        # Memory file: truncate by default (fresh mission). Inherit mode
        # keeps the existing file so prior knowledge carries over.
        if not inherit_memory:
            try:
                with open(self.memory_path, "w"):
                    pass
            except OSError as e:
                print(f"[vlm_pilot] couldn't truncate {self.memory_path}: {e}")

    # ------------------------------------------------------------------ public

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        with self._status_lock:
            self._status = PilotStatus(started_at=time.time())
        # Buffer starts FIRST so by the time the first tick fires (~2.5 s
        # later) we already have a full deque of frames.
        self._buffer.start()
        self._thread = threading.Thread(
            target=self._run, name="VlmPilot", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._buffer.stop()

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def status(self) -> PilotStatus:
        with self._status_lock:
            # Return a shallow copy so callers can't mutate our state.
            return PilotStatus(**self._status.__dict__)

    # ------------------------------------------------------------------ inner

    def _run(self) -> None:
        print(f"[vlm_pilot] starting. goal={self.goal!r} "
              f"tick={self.tick_interval_s}s memory_window={self.memory_window} "
              f"buffer={self._buffer._frames.maxlen} frames @ "
              f"{1.0 / self._buffer._interval:.1f} Hz")
        tick = 0
        while not self._stop_evt.is_set():
            tick += 1
            try:
                decision = self._one_tick(tick)
            except Exception as e:
                # One bad tick should not kill the pilot — surface the error
                # in status and try again next interval. Repeated failures
                # become visible to the operator via the UI.
                print(f"[vlm_pilot] tick {tick} error: {e}")
                with self._status_lock:
                    self._status.tick = tick
                    self._status.last_error = str(e)
                    self._status.last_tick_at = time.time()
            else:
                if decision and decision.get("done"):
                    print(f"[vlm_pilot] goal complete after {tick} ticks.")
                    with self._status_lock:
                        self._status.done = True
                    break
            # Sleep in small slices so stop() takes effect promptly.
            self._sleep_interruptible(self.tick_interval_s)

        print("[vlm_pilot] stopped.")

    def _one_tick(self, tick: int) -> Optional[dict]:
        # 1) snapshot the rolling frame buffer (oldest → newest)
        frames = self._buffer.snapshot()
        if not frames:
            # Buffer hasn't caught a frame yet — controller is probably still
            # booting. Skip this tick rather than error out; next interval the
            # buffer should be populated.
            raise RuntimeError(
                f"frame buffer empty — no frames yet at {self.frame_path}")

        # 2) load last N memory lines
        memory_lines = self._read_memory_tail(self.memory_window)

        # 3) call the pilot with the whole clip
        decision = llm_backend.call_pilot(frames, self.goal, memory_lines)

        verb = (decision.get("verb") or "").strip()
        args = decision.get("args") or {}
        scene = decision.get("scene", "")
        plan = decision.get("plan_step", "")
        note = decision.get("memory_note", "")

        if verb not in ALLOWED_VERBS:
            raise RuntimeError(
                f"pilot returned unknown verb {verb!r}; "
                f"allowed: {sorted(ALLOWED_VERBS)}")

        # Normalize categorical args the prompt may emit but the executors
        # don't yet accept. Currently: climb {"direction": "up"|"down"} →
        # climb {"delta": ±1.0}. This is a one-way translation; we keep the
        # original args in the memory note for the model's continuity.
        if verb == "climb" and "delta" not in args:
            direction = (args.get("direction") or "").strip().lower()
            if direction in _CLIMB_DELTA_BY_DIRECTION:
                args = {"delta": _CLIMB_DELTA_BY_DIRECTION[direction]}

        # 4) write verb to the command file (the controller's tail loop sees it)
        cmd = {"verb": verb, "args": args, "priority": "normal"}
        try:
            with open(self.command_path, "a") as f:
                f.write(json.dumps(cmd) + "\n")
        except OSError as e:
            raise RuntimeError(f"can't write command to {self.command_path}: {e}")

        # 5) append memory note
        mem_entry = {
            "t": round(time.time(), 2),
            "tick": tick,
            "verb": verb,
            "args": args,
            "scene": scene,
            "plan_step": plan,
            "note": note,
        }
        try:
            with open(self.memory_path, "a") as f:
                f.write(json.dumps(mem_entry) + "\n")
        except OSError as e:
            print(f"[vlm_pilot] memory write failed: {e}")  # not fatal

        # 6) update status snapshot
        with self._status_lock:
            self._status.tick = tick
            self._status.last_verb = verb
            self._status.last_args = args
            self._status.last_scene = scene
            self._status.last_plan_step = plan
            self._status.last_note = note
            self._status.last_error = None
            self._status.last_tick_at = time.time()

        print(f"[vlm_pilot] t{tick} ({len(frames)} frames) verb={verb} args={args} "
              f"scene={scene[:80]!r} plan={plan[:60]!r}")

        return decision

    def _read_memory_tail(self, n: int) -> list:
        """Return the last n memory entries, formatted as short strings the
        prompt can fit comfortably. Older entries are summarized into 'note'
        so the model isn't drowning in JSON."""
        if n <= 0:
            return []
        try:
            with open(self.memory_path, "r") as f:
                lines = f.readlines()
        except OSError:
            return []
        tail = lines[-n:]
        formatted = []
        for raw in tail:
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            t = entry.get("tick", "?")
            verb = entry.get("verb", "?")
            args = entry.get("args", {})
            note = entry.get("note", "")
            formatted.append(f"t{t} {verb} {args} — {note}")
        return formatted

    def _sleep_interruptible(self, seconds: float) -> None:
        slice_s = 0.1
        elapsed = 0.0
        while elapsed < seconds and not self._stop_evt.is_set():
            time.sleep(min(slice_s, seconds - elapsed))
            elapsed += slice_s
