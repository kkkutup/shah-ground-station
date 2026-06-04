"""
Model loaders for the live controller.
======================================

`load_models()` returns (yolo_model, depth_pipe) configured for the ground
station's 4GB GPU budget: both YOLO-World and Depth Anything V2 default to
the GPU (depth in fp16, ~115 MB; YOLO-World ~300 MB), falling back to CPU
when CUDA is unavailable.

Override per-model with env vars (each accepts auto / cuda / cpu):
    DEPTH_DEVICE   — Depth Anything V2 device
    YOLO_DEVICE    — YOLO-World device
"""

import os

# Pull KEY=value pairs from .env into os.environ before anything else reads
# the environment. Idempotent; explicit shell exports still win.
from dotenv_loader import load_dotenv
load_dotenv()

# Reduce CUDA allocator fragmentation on small (≤4GB) cards. Must be set
# BEFORE torch is imported; setdefault keeps a caller-provided value intact.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from ultralytics import YOLOWorld
from transformers import pipeline


# YOLO-World replaces COCO-class YOLO11n: it's open-vocabulary, so we get the
# classes we actually care about ("windmill", "tree", "pole") instead of COCO
# surrogates ("umbrella", "stop sign").
YOLO_MODEL_NAME = "yolov8s-world.pt"

# YOLO-World device. Default "auto" → GPU when available, CPU otherwise.
# The depth model only needs ~115 MB in fp16, so a 4 GB card has plenty of
# room for YOLO-World on the GPU too. That matters a lot: yolov8s-world on
# the CPU costs hundreds of ms per detection and, sharing cores with the
# control loop, throttles the whole simulation whenever look_for/pilot runs.
# Override with YOLO_DEVICE=cpu to reclaim that VRAM for Webots.
_YOLO_DEVICE_ENV = os.environ.get("YOLO_DEVICE", "auto").strip().lower()
if _YOLO_DEVICE_ENV in ("auto", ""):
    YOLO_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
elif _YOLO_DEVICE_ENV in ("cuda", "cuda:0", "gpu"):
    if not torch.cuda.is_available():
        raise RuntimeError("YOLO_DEVICE=cuda but torch.cuda.is_available() is False")
    YOLO_DEVICE = "cuda:0"
elif _YOLO_DEVICE_ENV == "cpu":
    YOLO_DEVICE = "cpu"
else:
    raise ValueError(f"Unrecognised YOLO_DEVICE={_YOLO_DEVICE_ENV!r}; "
                     "expected one of: auto, cuda, cpu.")
YOLO_CLASSES = [
    "car", "truck", "bus", "person",
    "windmill", "wind turbine",
    "tree", "pole", "lamp post",
    "building", "house", "wall",
    "rock", "fence",
]

DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"

# Default: GPU if available, CPU otherwise. Override via DEPTH_DEVICE=cpu
# to leave the GPU for another process. Accepted: "auto", "cuda"/"cuda:0", "cpu".
_DEPTH_DEVICE_ENV = os.environ.get("DEPTH_DEVICE", "auto").strip().lower()
if _DEPTH_DEVICE_ENV in ("auto", ""):
    _DEPTH_ON_GPU = torch.cuda.is_available()
elif _DEPTH_DEVICE_ENV in ("cuda", "cuda:0", "gpu"):
    if not torch.cuda.is_available():
        raise RuntimeError("DEPTH_DEVICE=cuda but torch.cuda.is_available() is False")
    _DEPTH_ON_GPU = True
elif _DEPTH_DEVICE_ENV == "cpu":
    _DEPTH_ON_GPU = False
else:
    raise ValueError(f"Unrecognised DEPTH_DEVICE={_DEPTH_DEVICE_ENV!r}; "
                     "expected one of: auto, cuda, cpu.")

# fp16 on the GPU roughly halves the depth model's VRAM footprint and is
# enough to fit alongside other processes on a 4GB card. CPU stays fp32.
DEPTH_DTYPE = torch.float16 if _DEPTH_ON_GPU else torch.float32


def load_models():
    # YOLO-World on CPU. set_classes() bakes a text-prompt vocabulary into
    # the model so result.boxes.cls indexes into YOLO_CLASSES directly —
    # the predict() return then carries the labels we asked for, not COCO.
    print(f"[INFO] Loading YOLO-World ({YOLO_MODEL_NAME}) on {YOLO_DEVICE}...")
    yolo_model = YOLOWorld(YOLO_MODEL_NAME)
    yolo_model.set_classes(YOLO_CLASSES)
    yolo_model.to(YOLO_DEVICE)

    depth_device_id = 0 if _DEPTH_ON_GPU else -1
    depth_device_str = "cuda:0" if _DEPTH_ON_GPU else "cpu"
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

    # Confirm where the models actually landed — pipeline(device=...) can
    # silently fall back to CPU on some transformers/accelerate combos, so we
    # report the real parameter device rather than what we requested.
    try:
        _depth_dev = next(depth_pipe.model.parameters()).device
        print(f"[INFO] Depth model parameters live on: {_depth_dev}")
    except Exception as _e:
        print(f"[INFO] (could not introspect depth device: {_e})")
    try:
        _yolo_dev = next(yolo_model.model.parameters()).device
        print(f"[INFO] YOLO-World parameters live on: {_yolo_dev}")
    except Exception as _e:
        print(f"[INFO] (could not introspect YOLO device: {_e})")

    print("[INFO] Models loaded successfully.")
    return yolo_model, depth_pipe
