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

import base64
import json
import os
import threading
import tkinter as tk
from tkinter import ttk
from urllib import request, error as urlerror

from PIL import Image, ImageTk

VIEW_PATH      = "/tmp/mavic_view.png"
RAW_VIEW_PATH  = "/tmp/mavic_raw.png"        # clean camera frame for the VLM
COMMANDS_PATH  = "/tmp/mavic_commands.jsonl"
REFRESH_MS     = 33                  # ~30 FPS
INITIAL_ZOOM   = 2.0                 # camera is 400x240; 2x = 800x480 default
STALE_AFTER_S  = 2.0                 # status bar turns red after this with no new frame

# ---- LM Studio planner (override via env vars) ----
LM_STUDIO_URL   = os.environ.get("LM_STUDIO_URL",   "http://127.0.0.1:1234/v1/chat/completions")
LM_STUDIO_MODEL = os.environ.get("LM_STUDIO_MODEL", "smolvlm2-2.2b-instruct")
LLM_TIMEOUT_S   = float(os.environ.get("LM_STUDIO_TIMEOUT", "15"))


# ---------------------------------------------------------------------------
# Shorthand → JSON
# ---------------------------------------------------------------------------

# verb → ordered list of arg names (all optional unless required by the verb)
SHORTHAND = {
    "takeoff": ["altitude"],
    "hold":    ["seconds"],
    "forward": ["seconds", "speed"],
    "turn":    ["degrees", "rate"],
    "climb":   ["delta"],
    "land":    [],
    "abort":   [],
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
# LM Studio planner — natural language → command JSON
# ---------------------------------------------------------------------------

PLANNER_SYSTEM_PROMPT = """\
You are the planning module of a Mavic 2 Pro drone autopilot.
Convert one natural-language operator command into ONE JSON action object.

Available verbs (output exactly one):
  {"verb": "takeoff", "args": {"altitude": <meters, default 2.0>}}
  {"verb": "hold",    "args": {"seconds": <optional float>}}
  {"verb": "forward", "args": {"seconds": <float>, "speed": <0..1, default 1.0>}}
  {"verb": "turn",    "args": {"degrees": <float>}}
       SIGN CONVENTION FOR turn:
         LEFT / counter-clockwise / port  =>  POSITIVE degrees
         RIGHT / clockwise / starboard    =>  NEGATIVE degrees
       This is non-negotiable. "turn left 90" MUST output degrees: 90 (positive).
       "turn right 90" MUST output degrees: -90 (negative).
  {"verb": "climb",   "args": {"delta": <float meters; positive = up>}}
  {"verb": "land",    "args": {}}
  {"verb": "abort",   "args": {}}
  {"verb": "look_for","args": {"description": "<short noun phrase>", "timeout": <float seconds, default 60>}}
       Drone visually searches for the described object using YOLO-World,
       then approaches it. Use for "find / look for / approach / fly to" requests.
       Description should be 1-3 words: "red car", "tree", "person", "windmill".

Add "priority": "force" ONLY if the operator uses words like FORCE, EMERGENCY,
NOW, URGENT, IMMEDIATELY — they want to override safety. Default is "normal".

Output ONLY a single JSON object. No prose, no markdown, no code fences.

Examples:
  Input: take off to 5 meters
  Output: {"verb": "takeoff", "args": {"altitude": 5.0}}

  Input: fly forward for ten seconds
  Output: {"verb": "forward", "args": {"seconds": 10.0}}

  Input: go forward slowly for 8 seconds
  Output: {"verb": "forward", "args": {"seconds": 8.0, "speed": 0.4}}

  Input: turn left 90
  Output: {"verb": "turn", "args": {"degrees": 90.0}}

  Input: turn right 90
  Output: {"verb": "turn", "args": {"degrees": -90.0}}

  Input: rotate 30 degrees to the left
  Output: {"verb": "turn", "args": {"degrees": 30.0}}

  Input: spin right 45
  Output: {"verb": "turn", "args": {"degrees": -45.0}}

  Input: yaw counter-clockwise 180
  Output: {"verb": "turn", "args": {"degrees": 180.0}}

  Input: yaw clockwise 60
  Output: {"verb": "turn", "args": {"degrees": -60.0}}

  Input: climb up 2 meters
  Output: {"verb": "climb", "args": {"delta": 2.0}}

  Input: descend 1 meter
  Output: {"verb": "climb", "args": {"delta": -1.0}}

  Input: hover for 3 seconds
  Output: {"verb": "hold", "args": {"seconds": 3.0}}

  Input: hold position
  Output: {"verb": "hold", "args": {}}

  Input: stop everything
  Output: {"verb": "abort", "args": {}}

  Input: land
  Output: {"verb": "land", "args": {}}

  Input: EMERGENCY land now
  Output: {"verb": "land", "args": {}, "priority": "force"}

  Input: find a red car
  Output: {"verb": "look_for", "args": {"description": "red car"}}

  Input: fly toward the windmill
  Output: {"verb": "look_for", "args": {"description": "windmill"}}

  Input: approach the nearest tree
  Output: {"verb": "look_for", "args": {"description": "tree"}}

  Input: look for a person, give up after 30 seconds
  Output: {"verb": "look_for", "args": {"description": "person", "timeout": 30}}
"""


def _extract_json(s):
    """LLMs love wrapping JSON in code fences or prose. Find the first
    balanced {...} substring and return the parsed dict."""
    s = s.strip()
    if s.startswith("```"):
        # strip first fence line and any trailing ``` lines
        lines = s.split("\n")
        body = [ln for ln in lines[1:] if not ln.strip().startswith("```")]
        s = "\n".join(body).strip()
    start = s.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in response: {s[:120]!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[start:i + 1])
    raise ValueError(f"unterminated JSON in response: {s[:120]!r}")


_LEFT_KEYS  = ("left",  "counter-clockwise", "counterclockwise", "ccw", "port",  "anti-clockwise", "anticlockwise")
_RIGHT_KEYS = ("right", "clockwise",         "cw",                "starboard")


def fix_directional_sign(obj, text):
    """Post-process the LLM's command: if the original text names a direction,
    override the LLM's sign deterministically. SmolVLM2-2.2B mis-signs ~half
    the time even with explicit examples, so we trust it for verb + magnitude
    and impose the sign ourselves whenever direction words are present."""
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
# VLM visual queries — "/" prefix in the entry box
# ---------------------------------------------------------------------------

VLM_VISUAL_PROMPT = """\
You are looking through the front camera of a Mavic 2 Pro drone in flight.
Answer the user's question about what you see in 1-3 short sentences.
If asked about specific objects (e.g. "is there a car?"), answer yes/no
and describe rough location in the image: LEFT, CENTER, or RIGHT, and
NEAR / MID / FAR based on apparent size. Be factual; do not invent things
that are not visible.
"""


def call_vlm(text, image_bytes):
    """Send a multimodal (text + image) message to SmolVLM2 on LM Studio.
    Returns the raw text response (NOT JSON-parsed)."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": LM_STUDIO_MODEL,
        "messages": [
            {"role": "system", "content": VLM_VISUAL_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]},
        ],
        "temperature": 0.2,
        "max_tokens": 300,
    }
    body = json.dumps(payload).encode()
    req = request.Request(
        LM_STUDIO_URL, data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=LLM_TIMEOUT_S * 2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urlerror.URLError as e:
        raise RuntimeError(f"LM Studio unreachable at {LM_STUDIO_URL}: {e.reason}")
    return data["choices"][0]["message"]["content"].strip()


def call_planner(text):
    """Synchronous call to LM Studio. Returns a Command-shaped dict or raises."""
    payload = {
        "model": LM_STUDIO_MODEL,
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user",   "content": text},
        ],
        "temperature": 0.1,
        "max_tokens": 200,
    }
    body = json.dumps(payload).encode()
    req = request.Request(
        LM_STUDIO_URL, data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=LLM_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urlerror.URLError as e:
        raise RuntimeError(f"LM Studio unreachable at {LM_STUDIO_URL}: {e.reason}")
    raw = data["choices"][0]["message"]["content"]
    return _extract_json(raw)


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------

class Viewer:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Mavic Avoider — Live View + Console")
        self.root.configure(bg="#111")
        self.root.geometry("820x600")

        self.canvas = tk.Canvas(self.root, bg="#111", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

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
            text=("type a command — JSON / shorthand / natural language. "
                  "Prefix with `/` to ASK the VLM about the camera view. "
                  "e.g.  takeoff 3  |  fly forward 8s  |  /what do you see?"),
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
    #   Layer 1: raw JSON           (starts with '{')
    #   Layer 2: shorthand          (`forward 5`, `turn 90`, ...)
    #   Layer 3: LLM planner        (anything else → SmolVLM2 → JSON)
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

                img = Image.open(VIEW_PATH)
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
            self.status.configure(
                text=f"frame #{self.frame_count}  "
                     f"shown={iw}x{ih}  zoom={self.zoom:.2f}x  age={age:.2f}s  "
                     f"[q]uit  [f]ull  [+/-]zoom  [1]reset",
                foreground="#888")

        self.root.after(REFRESH_MS, self.refresh)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    if not os.path.exists(VIEW_PATH):
        print(f"[viewer] {VIEW_PATH} doesn't exist yet — start the controller first")
        print("[viewer] Opening anyway; will display once the controller writes a frame.")
    Viewer().run()
