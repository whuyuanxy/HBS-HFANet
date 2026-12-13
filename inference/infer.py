#!/usr/bin/env python3
"""Whole-image inference and PSNR/SSIM evaluation for HFANet."""

import argparse
import csv
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import HFANet  # noqa: E402


METRIC_FIELDS = ("scene", "psnr_mu", "ssim_mu", "psnr_linear", "ssim_linear")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a single scene directory or a directory containing multiple scenes.",
    )
    parser.add_argument("--weights", required=True, help="Path to an HFANet checkpoint file.")
    parser.add_argument("--output", required=True, help="Directory for saving predictions and reports.")
    parser.add_argument(
        "--precision",
        choices=("amp", "fp32"),
        default="amp",
        help="CUDA automatic mixed precision or full FP32 inference.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch device string (e.g., 'cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--pad-multiple",
        type=int,
        default=128,
        help="Reflect-pad spatial dimensions to a multiple of this value before inference.",
    )
    parser.add_argument("--mu", type=float, default=5000.0)
    return parser.parse_args()


def read_exposures(path):
    """Read three EV offsets from exposure.txt and convert to linear exposure scales."""
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    values = [value for value in values if value]
    if len(values) != 3:
        raise ValueError(f"Expected three EV values in {path}, found {len(values)}.")
    return np.power(2.0, np.asarray(values, dtype=np.float32))


def read_ldr(path):
    """Read an 8-bit or 16-bit RGB LDR image normalized to [0, 1]."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Failed to read LDR image: {path}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB image at {path}, received {image.shape}.")
    if image.dtype == np.uint8:
        scale = 255.0
    elif image.dtype == np.uint16:
        scale = 65535.0
    else:
        raise TypeError(f"Unsupported LDR dtype {image.dtype} at {path}.")
    return np.clip(image[..., ::-1].astype(np.float32) / scale, 0.0, 1.0)


def read_hdr(path):
    """Read a Radiance HDR image in RGB float32 format."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Failed to read HDR image: {path}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB HDR image at {path}, received {image.shape}.")
    return image[..., ::-1].astype(np.float32)


def find_ldr_paths(scene_dir):
    """Locate three exposure-bracket LDR inputs (TIFF preferred, PNG fallback)."""
    paths = sorted(scene_dir.glob("*.tif")) + sorted(scene_dir.glob("*.tiff"))
    if not paths:
        paths = sorted(scene_dir.glob("*.png"))
    if len(paths) != 3:
        raise ValueError(f"Expected three LDR inputs in {scene_dir}, found {len(paths)}.")
    return paths


def discover_scenes(input_path):
    input_path = input_path.resolve()
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_path}")
    if (input_path / "exposure.txt").is_file():
        find_ldr_paths(input_path)
        return [input_path]
    scenes = []
    for path in sorted(input_path.iterdir()):
        if path.is_dir() and (path / "exposure.txt").is_file():
            find_ldr_paths(path)
            scenes.append(path)
    if not scenes:
        raise RuntimeError(f"No valid HDR scenes found under {input_path}.")
    return scenes


def prepare_scene(scene_dir, device, pad_multiple):
    """Build dual-domain 18-channel model inputs [L_i, I_i] with reflection padding."""
    exposures = read_exposures(scene_dir / "exposure.txt")
    frames = [read_ldr(path) for path in find_ldr_paths(scene_dir)]
    spatial_shapes = {frame.shape[:2] for frame in frames}
    if len(spatial_shapes) != 1:
        raise ValueError(f"LDR sizes do not match in {scene_dir}: {spatial_shapes}")

    model_inputs = []
    for frame, exposure in zip(frames, exposures):
        linear = np.power(frame, 2.2) / max(float(exposure), 1e-8)
        model_inputs.append(np.concatenate((linear, frame), axis=2))
    inputs = np.concatenate(model_inputs, axis=2).transpose(2, 0, 1)
    inputs = torch.from_numpy(inputs).unsqueeze(0).to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    height, width = frames[0].shape[:2]
    pad_h = (pad_multiple - height % pad_multiple) % pad_multiple
    pad_w = (pad_multiple - width % pad_multiple) % pad_multiple
    if pad_h or pad_w:
        inputs = F.pad(inputs, (0, pad_w, 0, pad_h), mode="reflect")
    return inputs, height, width


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise TypeError("The weight file does not contain a model state dictionary.")
    if not all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        raise TypeError("The selected checkpoint mapping contains non-tensor values.")
    return checkpoint


def _load_checkpoint(weights_path):
    try:
        return torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(weights_path, map_location="cpu")


def load_model(weights_path, device):
    """Instantiate HFANet and load pretrained weights strictly."""
    weights_path = weights_path.resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weight file does not exist: {weights_path}")
    model = HFANet()
    checkpoint = _load_checkpoint(weights_path)
    state_dict = extract_state_dict(checkpoint)
    result = model.load_state_dict(state_dict, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"Weight mismatch: missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}"
        )
    return model.eval().to(device)


def autocast_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    if device.type != "cuda":
        raise ValueError("AMP inference requires a CUDA device; use --precision fp32.")
    return torch.autocast(device_type="cuda", dtype=torch.float16)


@torch.inference_mode()
def run_model(model, inputs, height, width, device, precision):
    with autocast_context(device, precision):
        prediction = model(inputs)
    prediction = prediction[..., :height, :width].float()
    if not bool(torch.isfinite(prediction).all().item()):
        raise FloatingPointError("The model produced a non-finite prediction.")
    return prediction.clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()


def mu_law(image, mu):
    image = np.clip(np.asarray(image, dtype=np.float32), 0.0, None)
    return np.log1p(mu * image) / math.log1p(mu)


def calculate_psnr(prediction, target):
    error = np.mean(
        (np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64))
        ** 2
    )
    return float("inf") if error == 0.0 else -10.0 * math.log10(float(error))


def ssim_channel(prediction, target):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    kernel_1d = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel_1d, kernel_1d)
    mean_pred = cv2.filter2D(prediction, -1, window)[5:-5, 5:-5]
    mean_target = cv2.filter2D(target, -1, window)[5:-5, 5:-5]
    var_pred = (
        cv2.filter2D(prediction * prediction, -1, window)[5:-5, 5:-5]
        - mean_pred * mean_pred
    )
    var_target = (
        cv2.filter2D(target * target, -1, window)[5:-5, 5:-5]
        - mean_target * mean_target
    )
    covariance = (
        cv2.filter2D(prediction * target, -1, window)[5:-5, 5:-5]
        - mean_pred * mean_target
    )
    numerator = (2.0 * mean_pred * mean_target + c1) * (2.0 * covariance + c2)
    denominator = (
        (mean_pred * mean_pred + mean_target * mean_target + c1)
        * (var_pred + var_target + c2)
    )
    return float(np.mean(numerator / denominator))


def calculate_ssim(prediction, target):
    return float(
        np.mean(
            [ssim_channel(prediction[..., index], target[..., index]) for index in range(3)]
        )
    )


def calculate_metrics(prediction, target, mu):
    prediction = np.clip(prediction, 0.0, 1.0)
    target = np.clip(target, 0.0, 1.0)
    pred_mu = np.clip(mu_law(prediction, mu), 0.0, 1.0)
    target_mu = np.clip(mu_law(target, mu), 0.0, 1.0)
    return {
        "psnr_mu": calculate_psnr(pred_mu, target_mu),
        "ssim_mu": calculate_ssim(pred_mu * 255.0, target_mu * 255.0),
        "psnr_linear": calculate_psnr(prediction, target),
        "ssim_linear": calculate_ssim(prediction * 255.0, target * 255.0),
    }


def save_prediction(output_dir, scene_name, prediction, mu):
    hdr_dir = output_dir / "hdr"
    png_dir = output_dir / "tonemapped"
    hdr_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    hdr_path = hdr_dir / f"{scene_name}.hdr"
    png_path = png_dir / f"{scene_name}.png"
    if not cv2.imwrite(str(hdr_path), prediction[..., ::-1].astype(np.float32)):
        raise OSError(f"Failed to write {hdr_path}.")
    mapped = np.rint(np.clip(mu_law(prediction, mu), 0.0, 1.0) * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(png_path), mapped[..., ::-1]):
        raise OSError(f"Failed to write {png_path}.")


def write_reports(output_dir, rows, args, scene_count):
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    metric_rows = [row for row in rows if row["psnr_mu"] is not None]
    averages = {}
    for field in METRIC_FIELDS[1:]:
        values = [row[field] for row in metric_rows]
        averages[field] = None if not values else float(np.mean(values))
    report = {
        "protocol": {
            "whole_image_inference": True,
            "precision": args.precision,
            "gamma": 2.2,
            "mu": args.mu,
            "pad_multiple": args.pad_multiple,
        },
        "scene_count": scene_count,
        "evaluated_scene_count": len(metric_rows),
        "average": averages,
        "scenes": rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return averages


def format_metric(value):
    return "N/A" if value is None else f"{value:.4f}"


def main():
    args = parse_args()
    if args.pad_multiple < 1:
        raise ValueError("--pad-multiple must be positive.")
    if args.mu <= 0:
        raise ValueError("--mu must be positive.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    torch.set_float32_matmul_precision("high")
    scenes = discover_scenes(Path(args.input))
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(Path(args.weights), device)

    rows = []
    for index, scene_dir in enumerate(scenes, start=1):
        inputs, height, width = prepare_scene(scene_dir, device, args.pad_multiple)
        prediction = run_model(model, inputs, height, width, device, args.precision)
        save_prediction(output_dir, scene_dir.name, prediction, args.mu)

        target_path = scene_dir / "HDRImg.hdr"
        metrics = None
        if target_path.is_file():
            target = read_hdr(target_path)
            if target.shape != prediction.shape:
                raise ValueError(
                    f"Prediction and target sizes differ for {scene_dir.name}: "
                    f"{prediction.shape} vs {target.shape}."
                )
            metrics = calculate_metrics(prediction, target, args.mu)
        row = {"scene": scene_dir.name}
        row.update(metrics or {field: None for field in METRIC_FIELDS[1:]})
        rows.append(row)
        print(
            f"[{index:02d}/{len(scenes):02d}] {scene_dir.name}: "
            f"PSNR-mu={format_metric(row['psnr_mu'])}, "
            f"SSIM-mu={format_metric(row['ssim_mu'])}, "
            f"PSNR-l={format_metric(row['psnr_linear'])}, "
            f"SSIM-l={format_metric(row['ssim_linear'])}"
        )
        del inputs

    averages = write_reports(output_dir, rows, args, len(scenes))
    print("Average metrics:")
    for field, value in averages.items():
        print(f"  {field}: {format_metric(value)}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
