"""Reproducible Python/MuJoCo benchmark harnesses for Anthro-01.

All modules in this package import ``mujoco`` and ``numpy`` lazily inside
runtime functions so stdlib-only test discovery succeeds without third-party
dependencies.
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

for _path in (str(SRC_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

BENCHMARK_IDS: tuple[str, ...] = (
    "locomotion_benchmark",
    "dexterous_manipulation",
    "thermal_wear_stress",
    "vascular_skin_flex",
)

__all__ = ["BENCHMARK_IDS", "REPO_ROOT", "SRC_DIR"]
