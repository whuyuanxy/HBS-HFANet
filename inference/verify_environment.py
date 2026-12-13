#!/usr/bin/env python3
"""Verify minimal inference dependencies, strict weight loading, HDR I/O, and HBS import."""

import argparse
import platform
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hbs import HBSSynthesizer  # noqa: E402
from inference.infer import autocast_context, load_model  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        default=str(PROJECT_ROOT / "weights" / "HBS-HFANet_Kalantari.pth"),
    )
    parser.add_argument("--precision", choices=("amp", "fp32"), default="amp")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if device.type == "cuda":
        print(f"Device: {torch.cuda.get_device_name(device)}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")

    model = load_model(Path(args.weights), device)
    inputs = torch.rand(1, 18, 128, 128, device=device)
    with autocast_context(device, args.precision):
        output = model(inputs)
    if output.shape != (1, 3, 128, 128):
        raise RuntimeError(f"Unexpected output shape: {tuple(output.shape)}")
    if not bool(torch.isfinite(output).all().item()):
        raise FloatingPointError("The smoke-test output contains non-finite values.")

    with tempfile.TemporaryDirectory() as temporary_dir:
        path = Path(temporary_dir) / "opencv_hdr_test.hdr"
        image = np.full((16, 16, 3), 0.5, dtype=np.float32)
        if not cv2.imwrite(str(path), image):
            raise RuntimeError("OpenCV cannot write Radiance HDR files.")
        if cv2.imread(str(path), cv2.IMREAD_UNCHANGED) is None:
            raise RuntimeError("OpenCV cannot read Radiance HDR files.")

    synthesizer = HBSSynthesizer(patch_size=64)
    dummy_ldr = np.full((9, 64, 64), 32768, dtype=np.uint16)
    dummy_hdr = np.full((3, 64, 64), 0.25, dtype=np.float32)
    sample = synthesizer.render(
        route="bracket_rerendering",
        ldr_patch=dummy_ldr,
        target_patch=dummy_hdr,
        exposures=np.asarray([1.0, 4.0, 16.0], dtype=np.float32),
    )
    if sample["ldr"].shape != (9, 64, 64) or sample["target"].shape != (3, 64, 64):
        raise RuntimeError("Unexpected HBS synthesis output shape.")

    print(f"Strict weight loading: passed ({sum(p.numel() for p in model.parameters()):,} parameters)")
    print(f"{args.precision.upper()} forward pass: passed")
    print("Radiance HDR I/O: passed")
    print("HBS synthesis check: passed")


if __name__ == "__main__":
    main()
