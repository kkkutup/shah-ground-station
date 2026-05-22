"""
LLM backend abstraction for the ground station.
================================================

Two consumers in viewer.py:
  - call_planner(text) -> dict  (natural language → drone command JSON)
  - call_vlm(question, image_bytes) -> str  (vision Q&A about the camera view)

Two backends, picked by the LLM_BACKEND env var:
  - "nano-gpt"  (default): cloud, OpenAI-compatible, vision-capable, needs
    NANO_GPT_API_KEY. Defaults to anthropic/claude-sonnet-4.6.
  - "lm-studio": local server (SmolVLM2 or anything else OpenAI-compatible).
    Offline fallback; what the project shipped with originally.

Both endpoints accept the same payload shape (system+user messages, optional
multimodal `image_url` blocks with base64 data URIs), so the two backends
share an `OpenAiCompatibleBackend` implementation and differ only in URL,
auth header, and default model identifiers.

The key never gets logged: error messages omit it, and `.env` is gitignored.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Optional
from urllib import error as urlerror
from urllib import request

# Auto-load .env so callers (viewer.py, ad-hoc scripts) don't have to source
# it manually. Idempotent and a no-op when .env is absent.
from dotenv_loader import load_dotenv
load_dotenv()


# =============================================================================
# Prompts (single source of truth, used by all backends)
# =============================================================================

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

  Input: turn left 90
  Output: {"verb": "turn", "args": {"degrees": 90.0}}

  Input: turn right 90
  Output: {"verb": "turn", "args": {"degrees": -90.0}}

  Input: descend 1 meter
  Output: {"verb": "climb", "args": {"delta": -1.0}}

  Input: hover for 3 seconds
  Output: {"verb": "hold", "args": {"seconds": 3.0}}

  Input: EMERGENCY land now
  Output: {"verb": "land", "args": {}, "priority": "force"}

  Input: find a red car
  Output: {"verb": "look_for", "args": {"description": "red car"}}

  Input: fly toward the windmill
  Output: {"verb": "look_for", "args": {"description": "windmill"}}
"""


VLM_VISUAL_PROMPT = """\
You are looking through the front camera of a Mavic 2 Pro drone in flight.
Answer the user's question about what you see in 1-3 short sentences.
If asked about specific objects (e.g. "is there a car?"), answer yes/no
and describe rough location in the image: LEFT, CENTER, or RIGHT, and
NEAR / MID / FAR based on apparent size. Be factual; do not invent things
that are not visible.
"""


PILOT_SYSTEM_PROMPT = """\
You are the strategic pilot of a Mavic 2 Pro drone in GPS-denied flight.
You receive (1) a SHORT SEQUENCE of recent camera frames, (2) the mission
GOAL, and (3) a short MEMORY of your recent decisions. Each turn you emit
ONE high-level intent. A deterministic flight executive on the drone owns
the actual geometry — exact yaw angles, exact forward durations, frame-by-
frame tracking. YOUR JOB is semantic, not numeric.

# INPUT FORMAT (READ THIS CAREFULLY)
Each turn you receive a SEQUENCE of frames (typically 8-12) covering the
last ~2 seconds, ordered OLDEST-FIRST → NEWEST-LAST. Treat the final frame
as "now". Use the differences between frames to reason about motion:
  - Targets GROWING across frames  = you are closing range.
  - Targets SHRINKING across frames = you are pulling away or rotating off.
  - Targets DRIFTING LEFT across frames  = your yaw is bringing them right.
  - Targets DRIFTING RIGHT across frames = your yaw is bringing them left.
  - Targets disappearing off an edge = you've turned past them.
A single frozen frame is the wrong default — always check whether motion
in the sequence confirms or contradicts the memory.

# YOU DO NOT PICK NUMBERS
The executive owns precision. You describe the world, name the next intent,
and use CATEGORICAL fields. Do not output exact degrees, exact seconds, or
exact meters. If you do, the executive ignores them anyway.

The executive will run your intent in a closed loop using YOLO+depth+IMU
for the next 2-4 seconds, then you get another turn with a fresh frame.
Below the executive is a separate obstacle-avoidance layer that brakes,
nudges, and may even substitute a safer micro-action if your intent would
hit something. Trust both layers; describe what you see, name what to do.

# AVAILABLE INTENTS

The two primary intents — use these for almost everything navigation:

  {"verb": "approach",
   "args": {"description":   "<short noun phrase, 1-3 words>",
            "rough_bearing": "left" | "center" | "right" | "behind",
            "stop_when":     "close" | "centered" | "passed" | "lost_sight"}}
        Move toward the described target. If the on-drone YOLO sees it, the
        executive tracks the box directly. If YOLO can't, the executive uses
        your rough_bearing as a steering hint. stop_when picks the
        completion condition. Use this whenever the goal is "go to X".

  {"verb": "orbit",
   "args": {"description":   "<short noun phrase>",
            "direction":     "left" | "right",
            "radius_class":  "near" | "mid" | "far"}}
        Fly a circle around the described target. direction "left" = CCW
        from above (the drone curves leftward), "right" = CW. radius_class
        sets how tight the circle is. The executive runs ~3 s of orbit per
        emit; you emit again the next turn to continue circling. After
        roughly 4 emits you've made a full circle — track that in memory.

The lower-level intents — use these only when approach/orbit don't fit:

  {"verb": "hold",    "args": {}}           hover in place; observe scene
  {"verb": "climb",   "args": {"direction": "up" | "down"}}   one altitude
                                                              notch (~1 m)
  {"verb": "land",    "args": {}}           ONLY when goal is complete
  {"verb": "abort",   "args": {}}           emergency hover (force)

# OUTPUT FORMAT
Return EXACTLY ONE JSON object. No prose, no markdown, no code fences.

{
  "scene":       "<1-2 short sentences: what you actually see in the NEWEST
                 frame (with motion noted from the sequence when relevant).
                 Name objects you can identify. Use LEFT / CENTER / RIGHT
                 and NEAR / MID / FAR. Do NOT invent objects. If unsure,
                 say so.>",
  "plan_step":   "<1 short sentence: where you are in the multi-step plan.
                 e.g. 'orbit step 2 of ~4, side of house visible' or
                 'searching for the car, swept right side, trying left'>",
  "verb":        "<approach | orbit | hold | climb | land | abort>",
  "args":        { ... categorical fields per the intent ... },
  "memory_note": "<1 short sentence. Save what FUTURE-YOU needs to know:
                 mission progress (e.g. 'orbit 1/4 done, back wall now
                 visible'), confirmed landmarks, ruled-out directions. DO
                 NOT restate what's already in memory.>",
  "done":        false
}

Set "done": true ONLY when the goal is genuinely achieved (target reached
and you're within sight, or the requested orbit is complete, etc).
When done=true, set verb="hold".

# SPATIAL VOCABULARY (categorical only)
- Frame split: LEFT third, CENTER third, RIGHT third. "Centered" = center third.
- Distance: NEAR (target dominates the frame), MID (clearly visible,
  fills 10-40% of frame), FAR (small, under ~10% of frame).
- Behind = you can't see it but your memory says you passed it.

# HOW TO USE MEMORY
Memory is your only persistent state. Every turn, you'll receive the last
~10 entries you wrote. Treat them as the truth — they're what past-you
actually committed. Use memory to:
- Track multi-step progress: "orbit 2/4 done", "approached house, now circling"
- Anchor missing observations: "house was here 2 turns ago at right" → still
  emit approach with rough_bearing=right; the executive will hunt.
- Avoid repeating yourself: if 3 of your last 5 notes are identical, you're
  stuck; change the intent (climb to gain a vantage, orbit a quarter turn).

# RULES
- NEVER claim to see something that isn't in the frame sequence. Memory of
  a landmark you saw earlier is fine; pretending it's visible right now is
  fatal. The newest frame is the ground truth for "right now".
- If the executive vetoes your "approach" (next frame's scene barely
  changed for 2+ turns), an obstacle is in the way. Emit climb up + approach
  again, or orbit a quarter turn to find a different angle.
- approach + orbit are how you actually move. forward/turn are deprecated
  for navigation — use them only if you really need a raw-axis move.
- "done": true ends the mission. Be sure before you set it.
"""


# =============================================================================
# JSON extraction — LLMs sometimes wrap output in prose/code fences
# =============================================================================

def _extract_json(s: str) -> dict:
    """Find the first balanced {...} substring and parse it."""
    s = s.strip()
    if s.startswith("```"):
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


# =============================================================================
# Backend interface
# =============================================================================

class LlmBackend:
    name: str = "abstract"

    def call_planner(self, text: str) -> dict:
        raise NotImplementedError

    def call_vlm(self, question: str, image_bytes: bytes) -> str:
        raise NotImplementedError

    def call_pilot(self, images: list, goal: str,
                   memory_lines: list) -> dict:
        raise NotImplementedError


# =============================================================================
# Shared OpenAI-compatible implementation (nano-gpt and LM Studio both speak it)
# =============================================================================

class OpenAiCompatibleBackend(LlmBackend):
    def __init__(self,
                 name: str,
                 url: str,
                 planner_model: str,
                 vlm_model: str,
                 auth_header: Optional[dict] = None,
                 timeout_s: float = 15.0):
        self.name = name
        self.url = url
        self.planner_model = planner_model
        self.vlm_model = vlm_model
        self.timeout_s = timeout_s
        self.headers = {"Content-Type": "application/json"}
        if auth_header:
            self.headers.update(auth_header)

    # ---- HTTP ----------------------------------------------------------------

    def _post(self, payload: dict, timeout_s: Optional[float] = None) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(self.url, data=body, headers=self.headers)
        try:
            with request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as e:
            # Include the response body for visibility (400/401 errors carry
            # the actual reason here) but NEVER include request headers (which
            # contain the API key).
            try:
                detail = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                detail = ""
            raise RuntimeError(
                f"{self.name} HTTP {e.code} {e.reason}: {detail}") from None
        except urlerror.URLError as e:
            raise RuntimeError(f"{self.name} unreachable: {e.reason}") from None

    # ---- Planner -------------------------------------------------------------

    def call_planner(self, text: str) -> dict:
        payload = {
            "model": self.planner_model,
            "messages": [
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "temperature": 0.1,
            "max_tokens": 200,
        }
        data = self._post(payload)
        raw = data["choices"][0]["message"]["content"]
        return _extract_json(raw)

    # ---- VLM (multimodal) ----------------------------------------------------

    def call_vlm(self, question: str, image_bytes: bytes) -> str:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": self.vlm_model,
            "messages": [
                {"role": "system", "content": VLM_VISUAL_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]},
            ],
            "temperature": 0.2,
            "max_tokens": 300,
        }
        # VLM calls are heavier; give them more headroom.
        data = self._post(payload, timeout_s=self.timeout_s * 2)
        return data["choices"][0]["message"]["content"].strip()

    # ---- Pilot (multimodal + memory) -----------------------------------------

    def call_pilot(self, images: list, goal: str,
                   memory_lines: list) -> dict:
        """One pilot turn. `images` is a list of PNG bytes ordered oldest-first
        (newest is "now"). Returns the parsed dict from PILOT_SYSTEM_PROMPT:
        {scene, plan_step, verb, args, memory_note, done}."""
        if not images:
            raise ValueError("call_pilot requires at least one image")

        n_imgs = len(images)
        memory_block = ("\n".join(f"- {ln}" for ln in memory_lines)
                        if memory_lines else "(empty — this is your first turn)")
        user_text = (
            f"GOAL: {goal}\n\n"
            f"MEMORY (most recent last):\n{memory_block}\n\n"
            f"The {n_imgs} frames below show the last ~2 seconds of camera view, "
            f"oldest first, newest last. Use the SEQUENCE to reason about motion; "
            f"the final frame is 'now'. "
            f"Emit ONE next action as JSON per the system prompt format."
        )

        content = [{"type": "text", "text": user_text}]
        for img in images:
            b64 = base64.b64encode(img).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            })

        payload = {
            "model": self.vlm_model,
            "messages": [
                {"role": "system", "content": PILOT_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "temperature": 0.2,
            "max_tokens": 500,
        }
        # Multi-image inference on a local CPU VLM can take several seconds —
        # give it a generous timeout. Cloud paths still benefit from headroom.
        data = self._post(payload, timeout_s=self.timeout_s * 4)
        raw = data["choices"][0]["message"]["content"]
        return _extract_json(raw)


# =============================================================================
# Factory
# =============================================================================

DEFAULT_NANO_GPT_URL = "https://nano-gpt.com/api/v1/chat/completions"
# Both planner and VLM default to Kimi K2.6 — it's covered by the user's
# nano-gpt subscription (flat-rate, no per-call charge) and supports both
# structured-JSON text output and vision inputs. The _extract_json helper +
# fix_directional_sign defense make the planner robust even if Kimi's JSON
# is slightly looser than Claude's. Override via NANO_GPT_PLANNER_MODEL /
# NANO_GPT_VLM_MODEL if a job needs a different model.
DEFAULT_NANO_GPT_PLANNER_MODEL = "moonshotai/kimi-k2.6"
DEFAULT_NANO_GPT_VLM_MODEL = "moonshotai/kimi-k2.6"

DEFAULT_LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
DEFAULT_LM_STUDIO_MODEL = "smolvlm2-2.2b-instruct"


def get_backend() -> LlmBackend:
    """Construct the backend selected by LLM_BACKEND. Reads env at call time
    so the user can change LLM_BACKEND between runs without restarting any
    other process."""
    name = os.environ.get("LLM_BACKEND", "nano-gpt").strip().lower()
    timeout_s = float(os.environ.get("LLM_TIMEOUT_S",
                                     os.environ.get("LM_STUDIO_TIMEOUT", "15")))

    if name in ("nano-gpt", "nanogpt", "nano"):
        api_key = os.environ.get("NANO_GPT_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "NANO_GPT_API_KEY is not set. Either:\n"
                "  - put it in .env (gitignored) and source it, or\n"
                "  - export NANO_GPT_API_KEY=sk-nano-... in your shell, or\n"
                "  - fall back to local: export LLM_BACKEND=lm-studio")
        return OpenAiCompatibleBackend(
            name="nano-gpt",
            url=os.environ.get("NANO_GPT_URL", DEFAULT_NANO_GPT_URL),
            auth_header={"Authorization": f"Bearer {api_key}"},
            planner_model=os.environ.get("NANO_GPT_PLANNER_MODEL",
                                         DEFAULT_NANO_GPT_PLANNER_MODEL),
            vlm_model=os.environ.get("NANO_GPT_VLM_MODEL",
                                     DEFAULT_NANO_GPT_VLM_MODEL),
            timeout_s=timeout_s,
        )

    if name in ("lm-studio", "lmstudio", "lm"):
        return OpenAiCompatibleBackend(
            name="lm-studio",
            url=os.environ.get("LM_STUDIO_URL", DEFAULT_LM_STUDIO_URL),
            auth_header=None,
            planner_model=os.environ.get("LM_STUDIO_MODEL",
                                         DEFAULT_LM_STUDIO_MODEL),
            vlm_model=os.environ.get("LM_STUDIO_MODEL",
                                     DEFAULT_LM_STUDIO_MODEL),
            timeout_s=timeout_s,
        )

    raise ValueError(
        f"Unknown LLM_BACKEND={name!r}; expected 'nano-gpt' or 'lm-studio'.")


# =============================================================================
# Module-level convenience: lazy singleton
# =============================================================================
# viewer.py calls call_planner() / call_vlm() directly without caring about
# which backend is wired up. The singleton avoids re-reading env on every call.

_BACKEND: Optional[LlmBackend] = None


def active_backend() -> LlmBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = get_backend()
    return _BACKEND


def call_planner(text: str) -> dict:
    return active_backend().call_planner(text)


def call_vlm(question: str, image_bytes: bytes) -> str:
    return active_backend().call_vlm(question, image_bytes)


def call_pilot(images: list, goal: str, memory_lines: list) -> dict:
    return active_backend().call_pilot(images, goal, memory_lines)
