"""
Minimal .env loader, stdlib-only.
=================================

Reads KEY=value lines from a `.env` file found in cwd (or any ancestor
directory) and stuffs them into `os.environ`. Existing environment variables
are preserved unless override=True — so explicit shell exports always win
over the file.

This exists so any process in the repo can read its config without the user
remembering to `source .env` first. Both llm_backend.py and obstacle_avoidance.py
call load_dotenv() at module top.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(filename: str = ".env", override: bool = False) -> bool:
    """Walk up from cwd to find `filename`. If found, parse KEY=value lines
    (skipping blanks and `#` comments) and update os.environ. Returns True
    when a file was loaded, False otherwise."""
    here = Path.cwd().resolve()
    for d in (here, *here.parents):
        path = d / filename
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            # Strip a single layer of surrounding quotes if present.
            if (len(value) >= 2 and value[0] == value[-1]
                    and value[0] in ("'", '"')):
                value = value[1:-1]
            if override or key not in os.environ:
                os.environ[key] = value
        return True
    return False
