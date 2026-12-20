"""Build inputs for profiling the C++ engine at the real target size (CLAUDE.md 7.5).

Writes, under --out:
  model.onnx   the temporal student (default architecture, fixed-seed weights:
               profiling measures compute, which does not depend on the weights)
  seq/         --frames synthetic 960x540 multilayer EXRs (panning analytic
               scene, exact motion vectors), same structure as the test fixtures

Usage: python scripts/make_profile_inputs.py --out /tmp/profile [--frames 24]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from generate_fixtures import VIEW_LAYER, _render_frame  # noqa: E402

from frameforge.data.exr_io import write_exr_channels  # noqa: E402

LR_SIZE = (960, 540)
PAN = (2.0, -1.0)


def write_sequence(out_dir: Path, frames: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = LR_SIZE
    for t in range(frames):
        combined, depth = _render_frame(LR_SIZE, t, PAN)
        to_prev = np.zeros((h, w, 2), np.float32)
        to_next = np.zeros((h, w, 2), np.float32)
        if t > 0:
            to_prev[...] = (-PAN[0], -PAN[1])
        if t < frames - 1:
            to_next[...] = PAN
        write_exr_channels(out_dir / f"frame_{t:04d}.exr", {
            f"{VIEW_LAYER}.Combined.R": combined[..., 0],
            f"{VIEW_LAYER}.Combined.G": combined[..., 1],
            f"{VIEW_LAYER}.Combined.B": combined[..., 2],
            f"{VIEW_LAYER}.Depth.Z": depth,
            f"{VIEW_LAYER}.Vector.X": to_prev[..., 0],
            f"{VIEW_LAYER}.Vector.Y": to_prev[..., 1],
            f"{VIEW_LAYER}.Vector.Z": to_next[..., 0],
            f"{VIEW_LAYER}.Vector.W": to_next[..., 1],
        })


def export_student(path: Path, seed: int) -> int:
    import torch

    from frameforge.export_onnx import export_model
    from frameforge.models.student import FrameForgeNet

    torch.manual_seed(seed)
    model = FrameForgeNet(variant="temporal").eval()
    export_model(model, path, h=LR_SIZE[1], w=LR_SIZE[0])
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be >= 1")

    out = Path(args.out)
    params = export_student(out / "model.onnx", args.seed)
    write_sequence(out / "seq", args.frames)
    print(f"wrote {out / 'model.onnx'} ({params:,} params) and {args.frames} "
          f"{LR_SIZE[0]}x{LR_SIZE[1]} frames to {out / 'seq'}")


if __name__ == "__main__":
    main()
