"""Download the public 18-layer ForceVLA Forge PegInsert teacher checkpoint from ModelScope.

Usage:
    python scripts/download_teacher.py --output_dir "$TEACHER_CKPT_DIR"
    python scripts/download_teacher.py --output_dir ./checkpoints/teacher --prefetch_tokenizer
"""

import argparse
import os
import pathlib
import sys


DEFAULT_REPO_ID = "nwang227/forcevla-forge-peginsert-teacher"
REQUIRED_FILES = (
    "model.safetensors",
    "config.json",
    "assets/forge_peg_insert_wrench/norm_stats.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the public ForceVLA Forge PegInsert teacher.")
    parser.add_argument("--repo_id", type=str, default=DEFAULT_REPO_ID, help="Public ModelScope model repo ID.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.environ.get("TEACHER_CKPT_DIR", "./checkpoints/forcevla-forge-peginsert-teacher"),
        help="Local destination directory for the downloaded teacher checkpoint.",
    )
    parser.add_argument(
        "--prefetch_tokenizer",
        action="store_true",
        help="Also download gs://big_vision/paligemma_tokenizer.model into OPENPI_DATA_HOME.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = pathlib.Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "The 'modelscope' package is required for downloading from ModelScope.\n"
            "Install it with: uv pip install modelscope   (or: pip install modelscope)"
        ) from exc

    print(f"[download_teacher] Downloading {args.repo_id} -> {out_dir} ...", flush=True)
    snapshot_download(model_id=args.repo_id, local_dir=str(out_dir))

    missing = [rel for rel in REQUIRED_FILES if not (out_dir / rel).is_file()]
    if missing:
        raise SystemExit(f"Download incomplete; missing expected files: {missing}")

    size_gib = (out_dir / "model.safetensors").stat().st_size / (1024**3)
    print(f"[download_teacher] Verified teacher checkpoint ({size_gib:.2f} GiB) at {out_dir}", flush=True)

    if args.prefetch_tokenizer:
        model_src = pathlib.Path(__file__).resolve().parents[1] / "model_src"
        if str(model_src) not in sys.path:
            sys.path.insert(0, str(model_src))
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        from openpi.shared import download as _download

        tok_path = _download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        print(f"[download_teacher] Verified PaliGemma tokenizer at {tok_path}", flush=True)


if __name__ == "__main__":
    main()
