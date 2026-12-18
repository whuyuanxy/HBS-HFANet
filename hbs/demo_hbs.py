#!/usr/bin/env python3
"""Inspect an HDF5 foreground bank and demonstrate online HBS bracket synthesis."""

import argparse
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np


HBS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = HBS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hbs import ForegroundRadianceLibrary, HBSConfig, HBSSynthesizer  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fg-bank",
        default=str(HBS_DIR / "foreground_banks" / "Kalantari_FGSubPatches_160.h5"),
        help="Path to a pre-built HDF5 foreground bank (place downloaded .h5 files under hbs/foreground_banks/).",
    )
    parser.add_argument(
        "--config",
        default=str(HBS_DIR / "hbs_kalantari.yaml"),
        help="Path to an HBS YAML configuration file.",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help=(
            "Optional HDR training scene directory containing 3 LDR images, exposure.txt, "
            "and HDRImg.hdr. If omitted, a synthetic background patch is used."
        ),
    )
    parser.add_argument(
        "--output",
        default="results/hbs_demo",
        help="Directory to save tone-mapped visual previews.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=128,
        help="Spatial crop size for synthesized training patches.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=4,
        help="Number of synthesized samples to generate.",
    )
    parser.add_argument(
        "--route",
        choices=("auto", "original", "bracket_rerendering", "hdr_to_bracket"),
        default="auto",
        help="Synthesis route ('auto' samples from the config route probabilities).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def mu_law_to_uint8(hdr_chw, mu=5000.0):
    """Map linear RGB CHW HDR image in [0, 1] to 8-bit mu-law tone-mapped BGR image."""
    hdr = np.clip(hdr_chw.transpose(1, 2, 0).astype(np.float32), 0.0, 1.0)
    mapped = np.log1p(mu * hdr) / math.log1p(mu)
    rgb_u8 = np.rint(np.clip(mapped, 0.0, 1.0) * 255.0).astype(np.uint8)
    return rgb_u8[..., ::-1]


def ldr_uint16_to_bgr_uint8(ldr_chw_3):
    """Convert one 16-bit RGB CHW LDR frame to an 8-bit BGR preview image."""
    rgb_u8 = np.rint(np.clip(ldr_chw_3.astype(np.float32) / 65535.0, 0.0, 1.0) * 255.0).astype(np.uint8)
    return rgb_u8.transpose(1, 2, 0)[..., ::-1]


def inspect_foreground_bank(path, preview_count=3):
    """Print HDF5 schema, root attributes, and sample provenance metadata."""
    import h5py

    with h5py.File(path, "r") as handle:
        print(f"Foreground bank: {path}")
        if handle.attrs:
            print("  Attributes:")
            for key, value in handle.attrs.items():
                print(f"    {key}: {value}")
        print("  Datasets:")
        for key in sorted(handle.keys()):
            ds = handle[key]
            print(f"    {key:18s} shape={str(ds.shape):22s} dtype={ds.dtype}")

        num_patches = int(handle["hdr_patches"].shape[0])
        count = min(preview_count, num_patches)
        if "scene_name" in handle and "center_xy" in handle:
            print(f"  First {count} sample entries:")
            for idx in range(count):
                scene = handle["scene_name"][idx]
                scene = scene.decode("utf-8") if isinstance(scene, bytes) else str(scene)
                cls_name = handle["class_name"][idx] if "class_name" in handle else ""
                cls_name = cls_name.decode("utf-8") if isinstance(cls_name, bytes) else str(cls_name)
                cx, cy = handle["center_xy"][idx].tolist()
                ratio = float(handle["fg_ratio_center"][idx]) if "fg_ratio_center" in handle else 0.0
                print(
                    f"    [{idx:04d}] scene={scene}, class={cls_name!r}, "
                    f"center=({cx}, {cy}), fg_ratio_center={ratio:.3f}"
                )


def load_scene_patch(scene_dir, patch_size):
    """Load three 16-bit LDR frames, exposures, and linear HDR target, then random-crop."""
    scene_path = Path(scene_dir)
    ev_lines = [
        line.strip()
        for line in (scene_path / "exposure.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(ev_lines) != 3:
        raise ValueError(f"Expected 3 EV values in {scene_path / 'exposure.txt'}.")
    exposures = np.power(2.0, np.asarray(ev_lines, dtype=np.float32))

    ldr_paths = sorted(scene_path.glob("*.tif")) + sorted(scene_path.glob("*.tiff"))
    if not ldr_paths:
        ldr_paths = sorted(scene_path.glob("*.png"))
    if len(ldr_paths) != 3:
        raise ValueError(f"Expected 3 LDR images in {scene_path}, found {len(ldr_paths)}.")

    frames_u16 = []
    for p in ldr_paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Failed to read RGB LDR image: {p}")
        rgb = img[..., ::-1]
        if rgb.dtype == np.uint8:
            rgb = rgb.astype(np.uint16) * 257
        elif rgb.dtype != np.uint16:
            raise TypeError(f"Unsupported LDR dtype {rgb.dtype} at {p}")
        frames_u16.append(rgb)

    hdr_bgr = cv2.imread(str(scene_path / "HDRImg.hdr"), cv2.IMREAD_UNCHANGED)
    if hdr_bgr is None or hdr_bgr.ndim != 3 or hdr_bgr.shape[2] != 3:
        raise FileNotFoundError(f"Failed to read RGB HDR target: {scene_path / 'HDRImg.hdr'}")
    hdr = np.clip(hdr_bgr[..., ::-1].astype(np.float32), 0.0, 1.0)

    height, width = hdr.shape[:2]
    if height < patch_size or width < patch_size:
        raise ValueError(f"Scene size {(height, width)} is smaller than patch_size={patch_size}.")
    y0 = random.randint(0, height - patch_size)
    x0 = random.randint(0, width - patch_size)

    ldr_crop = np.concatenate(
        [f[y0:y0 + patch_size, x0:x0 + patch_size].transpose(2, 0, 1) for f in frames_u16],
        axis=0,
    )
    hdr_crop = hdr[y0:y0 + patch_size, x0:x0 + patch_size].transpose(2, 0, 1)
    return ldr_crop, hdr_crop, exposures


def build_synthetic_patch(patch_size):
    """Create a smooth synthetic background bracket for quick standalone verification."""
    exposures = np.asarray([1.0, 4.0, 16.0], dtype=np.float32)
    yy, xx = np.mgrid[0:patch_size, 0:patch_size].astype(np.float32) / max(patch_size - 1, 1)
    hdr = np.stack(
        [
            0.05 + 0.35 * xx,
            0.04 + 0.25 * (0.5 * xx + 0.5 * yy),
            0.06 + 0.30 * yy,
        ],
        axis=0,
    ).astype(np.float32)
    frames = []
    for exp in exposures:
        ldr = np.power(np.clip(hdr * exp, 0.0, 1.0), 1.0 / 2.2)
        frames.append(np.rint(ldr * 65535.0).astype(np.uint16))
    return np.concatenate(frames, axis=0), hdr, exposures


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    inspect_foreground_bank(args.fg_bank)

    config = HBSConfig.from_yaml(args.config)
    fg_library = ForegroundRadianceLibrary(args.fg_bank, patch_size=args.patch_size)
    synthesizer = HBSSynthesizer(patch_size=args.patch_size, config=config)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating {args.num_samples} HBS samples (route={args.route}) -> {output_dir}")
    for idx in range(args.num_samples):
        if args.scene is not None:
            ldr_patch, target_patch, exposures = load_scene_patch(args.scene, args.patch_size)
        else:
            ldr_patch, target_patch, exposures = build_synthetic_patch(args.patch_size)

        sample = synthesizer.synthesize(
            ldr_patch=ldr_patch,
            target_patch=target_patch,
            exposures=exposures,
            foreground_library=fg_library,
            route=None if args.route == "auto" else args.route,
        )

        # Horizontal strip: [short LDR | ref LDR | long LDR | tone-mapped HDR target]
        tiles = [
            ldr_uint16_to_bgr_uint8(sample["ldr"][0:3]),
            ldr_uint16_to_bgr_uint8(sample["ldr"][3:6]),
            ldr_uint16_to_bgr_uint8(sample["ldr"][6:9]),
            mu_law_to_uint8(sample["target"]),
        ]
        strip = np.concatenate(tiles, axis=1)
        out_file = output_dir / f"sample_{idx:02d}_{sample['route']}.png"
        cv2.imwrite(str(out_file), strip)
        print(
            f"  [{idx + 1}/{args.num_samples}] route={sample['route']:20s} "
            f"gamma={float(sample['gamma']):.3f} -> {out_file.name}"
        )


if __name__ == "__main__":
    main()
