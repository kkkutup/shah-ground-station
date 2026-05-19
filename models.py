"""
Model loaders for the live controller.
======================================

`load_models()` returns (yolo_model, depth_pipe) configured for the ground
station's 4GB GPU budget: YOLO-World pinned to CPU, Depth Anything V2 on
GPU in fp16 when available, CPU fp32 otherwise.

Override the depth device with the DEPTH_DEVICE env var (auto / cuda / cpu).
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
# surrogates ("umbrella", "stop sign"). The model runs on CPU because a 4GB
# GPU does not have room for both Depth Anything V2 and YOLO once the
# desktop is loaded.
YOLO_MODEL_NAME = "yolov8s-world.pt"
YOLO_DEVICE = "cpu"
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

    print("[INFO] Models loaded successfully.")
    return yolo_model, depth_pipe
