#!/usr/bin/env python3
"""
Live PNG viewer + command console for the Mavic Avoider controller.
====================================================================
Reads /tmp/mavic_view.png ~30 FPS and shows it in a tkinter window.
A small entry at the bottom lets you type commands that the controller
picks up via /tmp/mavic_commands.jsonl.

Replacement for feh and cv2.imshow on systems where opencv's bundled Qt is
broken. tkinter is in the Python stdlib, so there are no extra installs and
no Qt/Wayland font issues.

Usage:
    python viewer.py

Keys (only when the canvas has focus, NOT while typing in the entry):
    q / Esc  - quit
    f        - toggle fullscreen
    +/-      - zoom in / out
    1        - reset to 1:1 zoom

Command entry — JSON, shorthand, plain English, OR visual-query (`/` prefix).
Press Enter to send. The viewer tries them in this order:

  /<question>     → multimodal call to SmolVLM2 with the current camera
                    frame (/tmp/mavic_raw.png). Returns a description, NOT
                    a command. Use this to ask the drone "what do you see?".
  {...}           → raw JSON, sent straight to the controller.
  <verb [args]>   → shorthand grammar (see below).
  <anything else> → SmolVLM2 NL planner → JSON → controller.

LM Studio config via env: LM_STUDIO_URL, LM_STUDIO_MODEL, LM_STUDIO_TIMEOUT.

    Shorthand examples:
        takeoff 3
        forward 5
        forward 5 0.7
        turn 90              # +CCW (left)
        turn -45             # CW (right)
        climb 1
        hold 3
        land
        abort
        force land           ← bypass avoidance veto
        look red car         ← YOLO-World approach
        find tree
    Raw JSON:
        {"verb": "forward", "args": {"seconds": 5, "speed": 0.7}}
    Natural language (anything else):
        fly forward for 8 seconds
        rotate 90 degrees to the left
        EMERGENCY land now
    Visual queries (`/` prefix — does NOT issue a command):
        /
        /what do you see?
        /is there a car in front of me?
        /describe the obstacle ahead
"""

import io
import json
import os
import threading
import tkinter as tk
from tkinter import ttk
from typing import Optional

from PIL import Image, ImageTk

import llm_backend
from vlm_pilot import VlmPilot

VIEW_PATH      = "/tmp/mavic_view.png"
RAW_VIEW_PATH  = "/tmp/mavic_raw.png"        # clean camera frame for the VLM
COMMANDS_PATH  = "/tmp/mavic_commands.jsonl"
STATUS_PATH    = "/tmp/mavic_status.json"    # telemetry + live detections bus
REFRESH_MS     = 33                  # ~30 FPS
INITIAL_ZOOM   = 2.0                 # camera is 400x240; 2x = 800x480 default
STALE_AFTER_S  = 2.0                 # status bar turns red after this with no new frame


# ---------------------------------------------------------------------------
# Shorthand → JSON
# ---------------------------------------------------------------------------

# verb → ordered list of arg names (all optional unless required by the verb)
SHORTHAND = {
    "takeoff":  ["altitude"],
    "hold":     ["seconds"],
    "forward":  ["seconds", "speed"],
    "turn":     ["degrees", "rate"],
    "climb":    ["delta"],
    "altitude": ["meters"],
    "land":     [],
    "abort":    [],
}


def parse_shorthand(text):
    """`forward 5 0.7` → {'verb': 'forward', 'args': {'seconds': 5, 'speed': 0.7}}.
    Returns None if it doesn't look like a known verb.

    Special cases:
        `look <words>`  / `find <words>`  → look_for with description=<words>
        `force <verb> ...`                → priority='force', remainder re-parsed
    """
    parts = text.strip().split()
    if not parts:
        return None
    priority = "normal"
    if parts[0].lower() == "force":
        priority = "force"
        parts = parts[1:]
        if not parts:
            return None
    verb = parts[0].lower()

    # `look <words>` / `find <words>` → look_for with the rest as description.
    if verb in ("look", "find"):
        description = " ".join(parts[1:]).strip()
        if not description:
            return None
        return {"verb": "look_for",
                "args": {"description": description},
                "priority": priority}

    if verb not in SHORTHAND:
        return None
    arg_names = SHORTHAND[verb]
    args = {}
    for i, val in enumerate(parts[1:]):
        if i >= len(arg_names):
            break
        try:
            args[arg_names[i]] = float(val)
        except ValueError:
            return None
    return {"verb": verb, "args": args, "priority": priority}


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
# Backend selection (nano-gpt cloud vs LM Studio local) lives in llm_backend.py
# and is controlled by the LLM_BACKEND env var. We only re-export the calls
# the viewer threads use.

call_planner = llm_backend.call_planner
call_vlm     = llm_backend.call_vlm


_LEFT_KEYS  = ("left",  "counter-clockwise", "counterclockwise", "ccw", "port",  "anti-clockwise", "anticlockwise")
_RIGHT_KEYS = ("right", "clockwise",         "cw",                "starboard")


def fix_directional_sign(obj, text):
    """Override the planner's sign when the original text names a direction.

    Originally a SmolVLM2 workaround — that 2.2B model mis-signed turns roughly
    half the time. Bigger frontier models (Claude Sonnet 4.6) get it right, but
    we keep the override on: it's cheap, deterministic, and the cost of a
    wrong-direction turn during real flight is much higher than the cost of
    one extra string check."""
    if not isinstance(obj, dict):
        return obj
    verb = obj.get("verb")
    args = obj.get("args") or {}
    t = text.lower()
    # "counter-clockwise" / "anti-clockwise" contain the substring "clockwise"
    # which would falsely trigger has_right. Strip those phrases first so the
    # right-check sees only true "clockwise" mentions.
    t_for_right = (t.replace("counter-clockwise", " ")
                    .replace("counterclockwise",  " ")
                    .replace("anti-clockwise",    " ")
                    .replace("anticlockwise",     " "))
    has_left  = any(k in t          for k in _LEFT_KEYS)
    has_right = any(k in t_for_right for k in _RIGHT_KEYS)

    if verb == "turn" and "degrees" in args:
        try:
            mag = abs(float(args["degrees"]))
        except (TypeError, ValueError):
            return obj
        if has_left and not has_right:
            args["degrees"] = mag
        elif has_right and not has_left:
            args["degrees"] = -mag
        obj["args"] = args

    if verb == "climb" and "delta" in args:
        try:
            mag = abs(float(args["delta"]))
        except (TypeError, ValueError):
            return obj
        has_up   = any(k in t for k in ("up", "ascend", "rise", "climb up", "higher"))
        has_down = any(k in t for k in ("down", "descend", "lower", "drop"))
        if has_up and not has_down:
            args["delta"] = mag
        elif has_down and not has_up:
            args["delta"] = -mag
        obj["args"] = args

    return obj


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------

class Viewer:
    def __init__(self):
        self.root = tk.Tk()
        # Window title carries the active LLM backend so the operator can see
        # at a glance whether the planner is using the cloud or the local box.
        # Resolved lazily (and tolerated to fail) so the viewer still launches
        # if NANO_GPT_API_KEY is missing — they can still send shorthand and
        # JSON commands, just not natural language or VLM queries.
        try:
            backend = llm_backend.active_backend()
            backend_label = f"{backend.name} · {backend.planner_model}"
        except Exception as e:
            backend_label = f"LLM backend unavailable ({e})"
        self.root.title(f"Mavic Avoider — Live View + Console  [{backend_label}]")
        self.root.configure(bg="#111")
        self.root.geometry("820x600")

        # Main row: live video on the left, GCS control panel on the right.
        main_row = tk.Frame(self.root, bg="#111")
        main_row.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(main_row, bg="#111", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_gcs_panel(main_row)

        # View status (frame counter, zoom, source size)
        self.status = ttk.Label(self.root, text="waiting for frame...",
                                background="#111", foreground="#888")
        self.status.pack(fill=tk.X)

        # Command entry row
        cmd_row = tk.Frame(self.root, bg="#111")
        cmd_row.pack(fill=tk.X)
        tk.Label(cmd_row, text=" > ", bg="#111", fg="#0f0",
                 font=("Monospace", 11, "bold")).pack(side=tk.LEFT)
        self.entry = tk.Entry(cmd_row, bg="#222", fg="#fff",
                              insertbackground="#fff", relief=tk.FLAT,
                              font=("Monospace", 11))
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4, pady=2)
        self.entry.bind("<Return>", self.on_command)
        self.entry.focus_set()

        # Command-status feedback. wraplength lets multi-line text show in
        # full instead of being clipped at the right edge.
        self.cmd_status = tk.Label(
            self.root,
            text=("commands: shorthand / JSON / natural language. "
                  "`/<q>` asks the VLM. `pilot <goal>` engages autonomous mode "
                  "(stop with `pilot stop`, inspect with `pilot status`). "
                  "e.g.  takeoff 3  |  pilot circle the house  |  /what do you see?"),
            bg="#111", fg="#666",
            wraplength=800, justify="left", anchor="w")
        self.cmd_status.pack(fill=tk.X)

        # Dedicated VLM Q&A panel — separate from cmd_status so visual
        # answers can never be missed and never get truncated. Always visible.
        vlm_frame = tk.Frame(self.root, bg="#111")
        vlm_frame.pack(fill=tk.X)
        tk.Label(vlm_frame, text=" VLM ", bg="#0a4", fg="#fff",
                 font=("Monospace", 9, "bold")
                 ).pack(side=tk.LEFT, padx=(4, 0), pady=2)
        self.vlm_text = tk.Text(
            vlm_frame, height=6, bg="#181818", fg="#0ff",
            insertbackground="#fff", relief=tk.FLAT,
            font=("Monospace", 10), wrap=tk.WORD, state=tk.DISABLED,
            padx=6, pady=4)
        self.vlm_text.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4, pady=2)
        self._vlm_log("(no visual queries yet — type `/what do you see?` to ask)\n")

        # VLM pilot — None when not engaged, populated while flying autonomous.
        # Lifecycle is owned here so the viewer can stop it on window close.
        self.pilot: Optional[VlmPilot] = None
        self._pilot_last_tick_shown = -1

        self.zoom = INITIAL_ZOOM
        self.fullscreen = False
        self.last_mtime = 0
        self.last_update_wall = 0.0
        self.tk_img = None
        self.frame_count = 0

        # Key bindings — gated so they don't fire while typing in the entry
        self.root.bind("q",        self._gated(lambda e: self.root.destroy()))
        self.root.bind("<Escape>", self._gated(lambda e: self.root.destroy()))
        self.root.bind("f",        self._gated(lambda e: self.toggle_fullscreen()))
        self.root.bind("<plus>",   self._gated(lambda e: self.set_zoom(self.zoom * 1.25)))
        self.root.bind("<equal>",  self._gated(lambda e: self.set_zoom(self.zoom * 1.25)))
        self.root.bind("<minus>",  self._gated(lambda e: self.set_zoom(self.zoom / 1.25)))
        self.root.bind("1",        self._gated(lambda e: self.set_zoom(1.0)))
        self.root.bind("<Configure>", self.on_resize)

        self.refresh()

    # ---- GCS control panel ------------------------------------------------

    def _build_gcs_panel(self, parent):
        """Right-hand ground-control panel: telemetry, live detections, and
        one-click buttons. Every button just writes the same command verbs you
        can type in the console (via _emit), so the controller needs no special
        knowledge of the GUI — same file-bus contract as everything else."""
        panel = tk.Frame(parent, bg="#161616", width=250)
        panel.pack(side=tk.RIGHT, fill=tk.Y)
        panel.pack_propagate(False)   # keep its fixed width regardless of content

        def header(text):
            tk.Label(panel, text=text, bg="#161616", fg="#0af",
                     font=("Monospace", 9, "bold"), anchor="w"
                     ).pack(fill=tk.X, padx=6, pady=(8, 2))

        def btn(par, text, cmd, bg="#2a2a2a"):
            return tk.Button(par, text=text, command=cmd, bg=bg, fg="#fff",
                             relief=tk.FLAT, font=("Monospace", 9),
                             activebackground="#444", activeforeground="#fff")

        header("TELEMETRY")
        self.tlm = tk.Label(panel, text="(waiting for controller…)",
                            bg="#161616", fg="#0f0", justify="left", anchor="w",
                            font=("Monospace", 9))
        self.tlm.pack(fill=tk.X, padx=6)

        header("DETECTIONS")
        self.det_text = tk.Text(panel, height=6, bg="#101010", fg="#fd0",
                                relief=tk.FLAT, font=("Monospace", 9),
                                state=tk.DISABLED)
        self.det_text.pack(fill=tk.X, padx=6)

        header("FLIGHT")
        row = tk.Frame(panel, bg="#161616"); row.pack(fill=tk.X, padx=6)
        tk.Label(row, text="alt", bg="#161616", fg="#888",
                 font=("Monospace", 9)).pack(side=tk.LEFT)
        self.alt_entry = tk.Entry(row, width=4, bg="#222", fg="#fff",
                                  relief=tk.FLAT, font=("Monospace", 9))
        self.alt_entry.insert(0, "2.0")
        self.alt_entry.pack(side=tk.LEFT, padx=(2, 6))
        btn(row, "Takeoff", self._btn_takeoff, bg="#1d5e1d").pack(
            side=tk.LEFT, expand=True, fill=tk.X)
        row2 = tk.Frame(panel, bg="#161616"); row2.pack(fill=tk.X, padx=6, pady=2)
        btn(row2, "Hold", self._btn_hold).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        btn(row2, "Land", self._btn_land, bg="#5e5a1d").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        btn(row2, "ABORT", self._btn_abort, bg="#7a1d1d").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        header("TARGET")
        self.target_entry = tk.Entry(panel, bg="#222", fg="#fff",
                                     relief=tk.FLAT, font=("Monospace", 10))
        self.target_entry.insert(0, "car")
        self.target_entry.pack(fill=tk.X, padx=6, pady=(0, 2))
        trow = tk.Frame(panel, bg="#161616"); trow.pack(fill=tk.X, padx=6)
        btn(trow, "Approach", self._btn_approach, bg="#1d3a5e").pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        btn(trow, "Orbit L", lambda: self._btn_orbit("left"), bg="#1d3a5e").pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        btn(trow, "Orbit R", lambda: self._btn_orbit("right"), bg="#1d3a5e").pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        btn(panel, "Find & Orbit", self._btn_find_orbit, bg="#244a6e").pack(
            fill=tk.X, padx=6, pady=2)

    # ---- GCS handlers -----------------------------------------------------

    def _emit(self, obj, source="gcs"):
        """Append a command verb to the bus (like _send_command, but doesn't
        touch the text-console entry, so buttons don't clobber what you type)."""
        try:
            with open(COMMANDS_PATH, "a") as f:
                f.write(json.dumps(obj) + "\n")
        except OSError as e:
            self.set_cmd_status(f"write error: {e}", "#f55")
            return
        self.set_cmd_status(
            f"[{source}] {obj.get('verb')} {obj.get('args', {})}", "#0f0")

    def _target(self):
        t = self.target_entry.get().strip()
        if not t:
            self.set_cmd_status("enter a target name first (e.g. car)", "#fa0")
        return t

    def _btn_takeoff(self):
        try:
            alt = float(self.alt_entry.get())
        except ValueError:
            alt = 2.0
        self._emit({"verb": "takeoff", "args": {"altitude": alt}})

    def _btn_hold(self):
        self._emit({"verb": "hold", "args": {"seconds": 5}})

    def _btn_land(self):
        self._emit({"verb": "land", "args": {}})

    def _btn_abort(self):
        self._emit({"verb": "abort", "args": {}})

    def _btn_approach(self):
        t = self._target()
        if t:
            self._emit({"verb": "approach",
                        "args": {"description": t, "stop_when": "close"}})

    def _btn_orbit(self, direction):
        t = self._target()
        if t:
            self._emit({"verb": "orbit",
                        "args": {"description": t, "direction": direction,
                                 "radius_class": "mid", "timeout": 30}})

    def _btn_find_orbit(self):
        # Deterministic chain via the hypervisor's command queue: approach runs
        # to completion (target close), then orbit takes over. No LLM needed.
        t = self._target()
        if not t:
            return
        self._emit({"verb": "approach",
                    "args": {"description": t, "stop_when": "close",
                             "timeout": 12}}, source="find")
        self._emit({"verb": "orbit",
                    "args": {"description": t, "direction": "left",
                             "radius_class": "mid", "timeout": 30}}, source="find")

    def _poll_status(self):
        """Pull telemetry + detections from the controller's status bus and
        repaint the GCS panel. Tolerates the file being mid-write or absent."""
        try:
            with open(STATUS_PATH, "r") as f:
                s = json.load(f)
        except (OSError, ValueError):
            return
        self.tlm.configure(text=(
            f"alt {s.get('alt', 0):.1f}m  tgt {s.get('target_alt', 0):.1f}m\n"
            f"hdg {s.get('heading', 0):.0f}°  yaw {s.get('yaw_rate', 0):+.2f}\n"
            f"sev {s.get('sev', 0):.2f}  brk {s.get('brake', 0):.2f}"
            + ("  !FORCE!" if s.get("force") else "")))
        dets = s.get("detections", [])
        self.det_text.configure(state=tk.NORMAL)
        self.det_text.delete("1.0", tk.END)
        if dets:
            for d in dets:
                lat = d.get("lat", 0.0)
                side = "L" if lat < -0.2 else ("R" if lat > 0.2 else "C")
                tid = f"#{d['tid']}" if d.get("tid") is not None else ""
                self.det_text.insert(
                    tk.END, f"{d['label']}{tid} {d['conf']:.2f} "
                            f"{side} {int(d['size'] * 100)}%\n")
        else:
            self.det_text.insert(tk.END, "(none — issue a target op)\n")
        self.det_text.configure(state=tk.DISABLED)

    # ---- helpers ----------------------------------------------------------

    def _gated(self, fn):
        """Wrap a key-binding so it ignores presses while the entry has focus."""
        def wrapped(event):
            if self.root.focus_get() is self.entry:
                return
            fn(event)
        return wrapped

    def set_zoom(self, z):
        self.zoom = max(0.25, min(8.0, z))
        self.last_mtime = 0   # force redraw

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)

    def on_resize(self, _event):
        self.last_mtime = 0   # repaint at new size on next tick
        # Reflow the wrapping VLM-answer label to the new window width.
        try:
            self.cmd_status.configure(wraplength=max(200, self.root.winfo_width() - 20))
        except (tk.TclError, AttributeError):
            pass

    def set_cmd_status(self, msg, color="#888"):
        self.cmd_status.configure(text=msg, foreground=color)

    def _vlm_log(self, msg):
        """Append text to the VLM panel; auto-scroll to the end."""
        self.vlm_text.configure(state=tk.NORMAL)
        self.vlm_text.insert(tk.END, msg)
        self.vlm_text.see(tk.END)
        self.vlm_text.configure(state=tk.DISABLED)

    # ---- command pipeline -------------------------------------------------
    #   Layer 0: '/' prefix         → visual query to the VLM (no command issued)
    #   Layer 0b: 'pilot ...'       → start/stop/status of the VLM pilot loop
    #   Layer 1: raw JSON           (starts with '{')
    #   Layer 2: shorthand          (`forward 5`, `turn 90`, ...)
    #   Layer 3: LLM planner        (anything else → backend → JSON)
    # The first layer that succeeds short-circuits.

    def on_command(self, _event):
        raw = self.entry.get().strip()
        if not raw:
            return

        # Layer 0: visual query — does NOT produce a command, just shows answer
        if raw.startswith("/"):
            question = raw[1:].strip() or "what do you see in front of the drone?"
            self.set_cmd_status(f"asking VLM about the view: {question[:60]}", "#fa0")
            self.entry.config(state=tk.DISABLED)
            threading.Thread(
                target=self._vlm_worker, args=(question,), daemon=True,
            ).start()
            return

        # Layer 0b: VLM pilot — owns the autonomous-navigation toggle.
        #   pilot <goal>      → start the loop with that mission
        #   pilot stop        → halt the loop
        #   pilot status      → dump latest tick into the VLM panel
        # The pilot writes verbs to COMMANDS_PATH (the same file this UI uses),
        # so once it's running you can still type verbs to override.
        if raw.lower().startswith("pilot"):
            self._handle_pilot_command(raw)
            self.entry.delete(0, tk.END)
            return

        # Layer 0c: persistent class set for the YOLO-World detector.
        #   classes set car person dog → keep these classes detected always
        #   classes clear              → drop all persistent classes
        #   classes list               → ask the controller to print current set
        # Sent through COMMANDS_PATH as the `_classes` config verb. The
        # hypervisor handles it directly (not enqueued) — these never tie up
        # the flight queue or block the active command.
        if raw.lower().startswith("classes"):
            tokens = raw.split()[1:]
            if not tokens:
                self.set_cmd_status(
                    "classes: usage: classes set <name...> | clear | list", "#f55")
                return
            sub = tokens[0].lower()
            if sub == "set":
                names = [t.strip().lower() for t in tokens[1:] if t.strip()]
                if not names:
                    self.set_cmd_status("classes set: need at least one name",
                                        "#f55")
                    return
                obj = {"verb": "_classes", "args": {"set": names}}
            elif sub == "clear":
                obj = {"verb": "_classes", "args": {"clear": True}}
            elif sub == "list":
                obj = {"verb": "_classes", "args": {"list": True}}
            else:
                self.set_cmd_status(
                    f"classes: unknown subcommand '{sub}' — use set/clear/list",
                    "#f55")
                return
            self._send_command(obj, source="classes")
            return

        # Layer 1: raw JSON
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as e:
                self.set_cmd_status(f"bad JSON: {e}", "#f55")
                return
            self._send_command(obj, source="json")
            return

        # Layer 2: shorthand
        obj = parse_shorthand(raw)
        if obj is not None:
            self._send_command(obj, source="shorthand")
            return

        # Layer 3: hand off to the LLM in a worker thread
        self.set_cmd_status(f"thinking… ({raw[:60]})", "#fa0")
        self.entry.config(state=tk.DISABLED)
        threading.Thread(
            target=self._llm_worker, args=(raw,), daemon=True,
        ).start()

    def _llm_worker(self, text):
        """Off the tk thread. Posts result back via root.after."""
        try:
            obj = call_planner(text)
        except Exception as e:
            self.root.after(0, self._on_llm_error, text, str(e))
            return
        self.root.after(0, self._on_llm_result, text, obj)

    def _on_llm_error(self, text, msg):
        self.entry.config(state=tk.NORMAL)
        self.entry.focus_set()
        self.set_cmd_status(f"LLM error for {text!r}: {msg}", "#f55")

    def _on_llm_result(self, text, obj):
        self.entry.config(state=tk.NORMAL)
        if not isinstance(obj, dict) or "verb" not in obj:
            self.set_cmd_status(
                f"LLM returned no usable command for {text!r}: {obj!r}", "#f55")
            self.entry.focus_set()
            return
        obj = fix_directional_sign(obj, text)   # override sign if user said left/right/up/down
        self._send_command(obj, source=f"LLM<{text[:30]}>")
        self.entry.focus_set()

    # ---- visual query worker (no command emitted) -------------------------

    def _vlm_worker(self, question):
        """Off the tk thread. Reads the latest raw camera frame, asks SmolVLM2,
        posts the answer back via root.after."""
        # Prefer the clean camera frame; fall back to the overlaid view if the
        # controller is on an older version that doesn't write the raw file.
        path = RAW_VIEW_PATH if os.path.exists(RAW_VIEW_PATH) else VIEW_PATH
        try:
            with open(path, "rb") as f:
                img = f.read()
        except OSError as e:
            self.root.after(0, self._on_vlm_error,
                            f"can't read {path}: {e}")
            return
        try:
            answer = call_vlm(question, img)
        except Exception as e:
            self.root.after(0, self._on_vlm_error, str(e))
            return
        self.root.after(0, self._on_vlm_result, question, answer, path)

    def _on_vlm_error(self, msg):
        self.entry.config(state=tk.NORMAL)
        self.entry.focus_set()
        self.set_cmd_status(f"VLM error: {msg}", "#f55")

    def _on_vlm_result(self, question, answer, src_path):
        self.entry.config(state=tk.NORMAL)
        print(f"\n[VLM]   src={src_path}", flush=True)
        print(f"[VLM] Q: {question}", flush=True)
        print(f"[VLM] A: {answer}\n", flush=True)
        self._vlm_log(f"\nQ: {question}\nA: {answer}\n")
        self.set_cmd_status(f"VLM answered ({len(answer)} chars) — see panel below",
                            "#0ff")
        self.entry.delete(0, tk.END)
        self.entry.focus_set()

    # ---- VLM pilot lifecycle ---------------------------------------------

    def _handle_pilot_command(self, raw: str) -> None:
        """Parse `pilot <goal>` / `pilot stop` / `pilot status` and act."""
        parts = raw.split(None, 1)
        rest = parts[1].strip() if len(parts) > 1 else ""

        if rest.lower() == "stop":
            if self.pilot and self.pilot.is_running():
                self.pilot.stop()
                self.set_cmd_status("pilot stopping…", "#fa0")
                self._vlm_log("\n[pilot] stop requested\n")
            else:
                self.set_cmd_status("pilot is not running", "#888")
            return

        if rest.lower() == "status":
            self._dump_pilot_status_to_panel()
            return

        # Anything else: treat as a goal and start a fresh pilot.
        if not rest:
            self.set_cmd_status(
                "pilot needs a goal — e.g.  pilot circle the house",
                "#f55")
            return

        if self.pilot and self.pilot.is_running():
            self.set_cmd_status(
                "pilot already running — send `pilot stop` first", "#fa0")
            return

        try:
            self.pilot = VlmPilot(goal=rest)
            self.pilot.start()
        except Exception as e:
            self.set_cmd_status(f"pilot failed to start: {e}", "#f55")
            return

        self.set_cmd_status(f"[pilot] ENGAGED — goal: {rest[:80]}", "#0f0")
        self._vlm_log(f"\n[pilot] ENGAGED — goal: {rest}\n")
        self._pilot_last_tick_shown = -1   # force first tick display

    def _dump_pilot_status_to_panel(self) -> None:
        if not self.pilot:
            self.set_cmd_status("no pilot session yet", "#888")
            return
        s = self.pilot.status()
        running = "RUNNING" if self.pilot.is_running() else "STOPPED"
        if s.done:
            running = "DONE"
        lines = [
            f"\n[pilot status] {running}  tick {s.tick}",
            f"  verb       : {s.last_verb} {s.last_args}",
            f"  scene      : {s.last_scene}",
            f"  plan_step  : {s.last_plan_step}",
            f"  memory_note: {s.last_note}",
        ]
        if s.last_error:
            lines.append(f"  LAST ERROR : {s.last_error}")
        self._vlm_log("\n".join(lines) + "\n")
        self.set_cmd_status(f"[pilot] {running} — see panel", "#0ff")

    def _poll_pilot_status(self) -> None:
        """Called from refresh(). If the pilot has produced a new tick since
        we last showed one, append its decision to the VLM panel so the
        operator sees pilot activity live."""
        if not self.pilot:
            return
        s = self.pilot.status()
        if s.tick == self._pilot_last_tick_shown:
            return
        self._pilot_last_tick_shown = s.tick
        if s.tick == 0:
            return  # not yet ticked
        if s.last_error:
            self._vlm_log(f"\n[pilot t{s.tick}] ERROR: {s.last_error}\n")
            return
        self._vlm_log(
            f"\n[pilot t{s.tick}] {s.last_verb} {s.last_args}\n"
            f"   scene: {s.last_scene}\n"
            f"   plan : {s.last_plan_step}\n"
        )
        if s.done:
            self._vlm_log(f"[pilot] mission COMPLETE\n")
            self.set_cmd_status(f"[pilot] mission complete (tick {s.tick})",
                                "#0f0")

    def _send_command(self, obj, source="user"):
        try:
            with open(COMMANDS_PATH, "a") as f:
                f.write(json.dumps(obj) + "\n")
        except OSError as e:
            self.set_cmd_status(f"write error: {e}", "#f55")
            return
        self.set_cmd_status(
            f"[{source}] sent: {obj.get('priority', 'normal')} "
            f"{obj.get('verb')} {obj.get('args', {})}", "#0f0")
        self.entry.delete(0, tk.END)

    # ---- render loop ------------------------------------------------------

    def refresh(self):
        import time as _time
        now = _time.time()
        try:
            mtime = os.path.getmtime(VIEW_PATH)
            if mtime != self.last_mtime:
                self.last_mtime = mtime
                self.last_update_wall = now
                self.frame_count += 1

                # Read the whole file into memory before handing it to PIL —
                # PIL.Image.open is lazy and keeps the file handle live until
                # the pixel data is touched. On Windows that handle blocks the
                # controller's os.replace (WinError 5); on Linux POSIX rename
                # tolerates the open handle, hence why this only burns Windows.
                with open(VIEW_PATH, "rb") as _f:
                    _img_bytes = _f.read()
                img = Image.open(io.BytesIO(_img_bytes))
                iw, ih = img.size

                cw = max(1, self.canvas.winfo_width())
                ch = max(1, self.canvas.winfo_height())

                target_w = int(iw * self.zoom)
                target_h = int(ih * self.zoom)

                fit_scale = min(cw / target_w, ch / target_h, 1.0) if target_w and target_h else 1.0
                draw_w = max(1, int(target_w * fit_scale))
                draw_h = max(1, int(target_h * fit_scale))

                if (draw_w, draw_h) != (iw, ih):
                    img = img.resize((draw_w, draw_h), Image.NEAREST)

                self.tk_img = ImageTk.PhotoImage(img)
                self.canvas.delete("all")
                self.canvas.create_image(cw // 2, ch // 2,
                                         anchor=tk.CENTER, image=self.tk_img)
        except (FileNotFoundError, OSError):
            pass

        # Always refresh the status line so the user sees staleness immediately.
        age = now - getattr(self, "last_update_wall", 0.0)
        if self.last_update_wall == 0.0:
            self.status.configure(
                text="waiting for first frame...",
                foreground="#888")
        elif age > STALE_AFTER_S:
            self.status.configure(
                text=f"!! STALE !!  no new frame for {age:.1f}s  — controller may have crashed.  "
                     f"last frame #{self.frame_count}",
                foreground="#f55")
        else:
            iw = self.tk_img.width()  if self.tk_img else 0
            ih = self.tk_img.height() if self.tk_img else 0
            pilot_tag = ""
            if self.pilot and self.pilot.is_running():
                pilot_tag = f"  [PILOT t{self.pilot.status().tick}]"
            self.status.configure(
                text=f"frame #{self.frame_count}  "
                     f"shown={iw}x{ih}  zoom={self.zoom:.2f}x  age={age:.2f}s  "
                     f"[q]uit  [f]ull  [+/-]zoom  [1]reset{pilot_tag}",
                foreground="#0f0" if pilot_tag else "#888")

        # Stream pilot ticks into the VLM panel when they fire.
        self._poll_pilot_status()
        # Refresh GCS telemetry + detections from the status bus.
        self._poll_status()

        self.root.after(REFRESH_MS, self.refresh)

    def run(self):
        # Stop the pilot cleanly on window close so we don't leak verbs into
        # the command file after the operator has walked away.
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self) -> None:
        if self.pilot and self.pilot.is_running():
            self.pilot.stop()
        self.root.destroy()


if __name__ == "__main__":
    if not os.path.exists(VIEW_PATH):
        print(f"[viewer] {VIEW_PATH} doesn't exist yet — start the controller first")
        print("[viewer] Opening anyway; will display once the controller writes a frame.")
    Viewer().run()
