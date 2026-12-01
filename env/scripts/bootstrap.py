"""Pin the venv PyTorch/NumPy/Gymnasium before Isaac Sim Kit injects its bundled libraries."""

import pathlib
import runpy
import sys

import gymnasium  # noqa: F401
import numpy  # noqa: F401
import torch
import torchvision  # noqa: F401


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: bootstrap.py <script.py> [script_args...]")
    print(f"[bootstrap] Pinned torch {torch.__version__} ({torch.__file__})", flush=True)
    script = sys.argv.pop(1)
    sys.argv[0] = script
    script_dir = str(pathlib.Path(script).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
