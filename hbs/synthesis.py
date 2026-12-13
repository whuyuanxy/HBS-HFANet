"""Core implementation of Hierarchical Bracket Synthesis (HBS)."""

from dataclasses import dataclass, field
import os
import random
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import DynamicRegime, HBSConfig
from .image_formation import (
    BASE_GAMMA,
    apply_signal_dependent_noise,
    build_identity_kernel,
    build_trajectory_kernel,
    convolve_trajectory,
    encode_ldr_bracket,
    integrate_sensor_signal,
    linearize_bracket,
    sample_camera_displacement,
    sample_spatial_radiance_field,
    translate_radiance,
)


SYNTHESIS_ROUTES = ("original", "bracket_rerendering", "hdr_to_bracket")


def _is_active(probability: float) -> bool:
    if probability <= 0.0:
        return False
    if probability >= 1.0:
        return True
    return random.random() < probability


@dataclass
class BracketState:
    """Bracket-shared ISP parameters (gamma, white balance) and dynamic regime (c_dyn)."""

    gamma: float
    white_balance: np.ndarray
    regime: DynamicRegime = field(default_factory=DynamicRegime)


@dataclass
class FrameState:
    """Frame-level exposure factors, camera displacements, and motion-blur kernels."""

    shutter_scales: np.ndarray
    gain_scales: np.ndarray
    displacements: Dict[int, Tuple[int, int]]
    blur_kernel: np.ndarray
    blur_kernels: Optional[Dict[int, np.ndarray]] = None

    @property
    def exposure_scales(self) -> np.ndarray:
        return self.shutter_scales * self.gain_scales

    def get_blur_kernels(self) -> Dict[int, np.ndarray]:
        if self.blur_kernels is not None:
            return self.blur_kernels
        return {2: self.blur_kernel}


@dataclass
class SpatialState:
    """Smooth local radiance modulation realized for one or more frames."""

    frame_index: Optional[int]
    gain: float
    field: Optional[np.ndarray]
    frame_modulations: Optional[Dict[int, Tuple[float, np.ndarray]]] = None
    apply_noise: bool = True

    def iter_modulations(self):
        if self.frame_modulations is not None:
            return self.frame_modulations.items()
        if self.frame_index is not None and self.field is not None:
            return ((self.frame_index, (self.gain, self.field)),)
        return ()


class ForegroundRadianceLibrary:
    """Load pre-extracted HDR foreground crops and binary masks from an HDF5 archive."""

    def __init__(self, path, patch_size):
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Foreground library does not exist: {path}")
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "h5py is required to load HDF5 foreground libraries."
            ) from exc

        self.patch_size = int(patch_size)
        with h5py.File(path, "r") as handle:
            self.hdr_patches = handle["hdr_patches"][:]
            self.mask_patches = handle["mask_patches"][:]
        if len(self.hdr_patches) == 0:
            raise RuntimeError(f"Foreground library is empty: {path}")

    @staticmethod
    def _warp(hdr, mask, angle, scale, tx, ty):
        height, width = mask.shape
        matrix = cv2.getRotationMatrix2D(
            ((width - 1) * 0.5, (height - 1) * 0.5),
            angle,
            scale,
        )
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        warped_hdr = cv2.warpAffine(
            hdr,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        warped_mask = cv2.warpAffine(
            mask,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        return warped_hdr.astype(np.float32), (warped_mask >= 0.5).astype(np.float32)

    def _center_crop(self, hdr, mask):
        height, width = mask.shape
        if height < self.patch_size or width < self.patch_size:
            hdr = cv2.resize(
                hdr,
                (self.patch_size, self.patch_size),
                interpolation=cv2.INTER_LINEAR,
            )
            mask = cv2.resize(
                mask,
                (self.patch_size, self.patch_size),
                interpolation=cv2.INTER_NEAREST,
            )
            return hdr.astype(np.float32), (mask >= 0.5).astype(np.float32)
        y0 = (height - self.patch_size) // 2
        x0 = (width - self.patch_size) // 2
        return (
            hdr[y0:y0 + self.patch_size, x0:x0 + self.patch_size].astype(np.float32),
            mask[y0:y0 + self.patch_size, x0:x0 + self.patch_size].astype(np.float32),
        )

    def sample_trajectory(self):
        """Sample warped short/long foreground layers and an unwarped reference layer."""
        index = random.randrange(len(self.hdr_patches))
        hdr = self.hdr_patches[index].astype(np.float32)
        raw_mask = self.mask_patches[index].astype(np.float32)
        threshold = 0.5 if float(raw_mask.max()) <= 1.0 else 127.5
        mask = (raw_mask >= threshold).astype(np.float32)

        reference = self._center_crop(hdr, mask)
        displaced = []
        for _ in range(2):
            layer = self._warp(
                hdr,
                mask,
                angle=random.uniform(-15.0, 15.0),
                scale=random.uniform(0.85, 1.15),
                tx=random.uniform(-14.0, 14.0),
                ty=random.uniform(-14.0, 14.0),
            )
            displaced.append(self._center_crop(*layer))
        return displaced[0], reference, displaced[1]


class HBSSynthesizer:
    """Sample hierarchical capture states and render coherent multi-exposure brackets."""

    def __init__(self, patch_size, config: Optional[HBSConfig] = None):
        self.patch_size = int(patch_size)
        self.config = config if config is not None else HBSConfig()

    def sample_route(self, route_probs: Optional[Sequence[float]] = None) -> str:
        """Sample one of the three construction routes (A, B, or C)."""
        if route_probs is None:
            probs = self.config.routes.normalized()
        else:
            if len(route_probs) != 3:
                raise ValueError("route_probs must provide three weights for Routes A, B, and C.")
            total = sum(max(float(v), 0.0) for v in route_probs)
            if total <= 0.0:
                raise ValueError("route_probs must sum to a positive value.")
            probs = tuple(max(float(v), 0.0) / total for v in route_probs)
        draw = random.random()
        if draw < probs[0]:
            return "original"
        if draw < probs[0] + probs[1]:
            return "bracket_rerendering"
        return "hdr_to_bracket"

    def sample_bracket_state(self) -> BracketState:
        """Sample bracket-shared ISP parameters and acquisition regime c_dyn."""
        cfg = self.config.bracket
        if not cfg.enabled:
            return BracketState(
                gamma=BASE_GAMMA,
                white_balance=np.ones(3, dtype=np.float32),
                regime=cfg.default_regime,
            )

        if (
            cfg.sample_dynamic_regime
            and self.config.sampling_mode == "conditional"
            and cfg.dynamic_regimes
        ):
            regime = random.choice(cfg.dynamic_regimes)
        else:
            regime = cfg.default_regime

        if _is_active(cfg.white_balance_probability):
            delta = random.uniform(*cfg.white_balance_delta_range)
            white_balance = np.asarray(
                [1.0 + delta, 1.0, 1.0 - delta],
                dtype=np.float32,
            )
        else:
            white_balance = np.ones(3, dtype=np.float32)

        gamma = (
            random.uniform(*cfg.gamma_range)
            if _is_active(cfg.gamma_probability)
            else BASE_GAMMA
        )
        return BracketState(gamma=gamma, white_balance=white_balance, regime=regime)

    def sample_frame_state(self, bracket_state: Optional[BracketState] = None) -> FrameState:
        """Sample frame-level exposure scales, camera displacements, and motion blur."""
        cfg = self.config.frame
        regime = (
            bracket_state.regime
            if (bracket_state is not None and self.config.sampling_mode == "conditional")
            else self.config.bracket.default_regime
        )

        shutter_scales = np.ones(3, dtype=np.float32)
        gain_scales = np.ones(3, dtype=np.float32)
        displacements = {0: (0, 0), 2: (0, 0)}

        if not cfg.enabled:
            identity = build_identity_kernel()
            return FrameState(
                shutter_scales=shutter_scales,
                gain_scales=gain_scales,
                displacements=displacements,
                blur_kernel=identity,
                blur_kernels={},
            )

        if _is_active(cfg.exposure_probability):
            exposure_frame = random.choice((0, 2))
            exposure_scale = (
                random.uniform(*regime.short_exposure_range)
                if exposure_frame == 0
                else random.uniform(*regime.long_exposure_range)
            )
            gain_scale = random.uniform(*cfg.gain_scale_range)
            gain_scales[exposure_frame] = gain_scale
            shutter_scales[exposure_frame] = exposure_scale / gain_scale

        if _is_active(cfg.camera_motion_probability):
            displacements = {
                0: sample_camera_displacement(regime.min_shift, regime.max_shift),
                2: sample_camera_displacement(regime.min_shift, regime.max_shift),
            }

        blur_kernels: Dict[int, np.ndarray] = {}
        if _is_active(cfg.motion_blur_probability):
            for frame_idx in cfg.blur_frames:
                if self.config.sampling_mode == "independent":
                    dx, dy = sample_camera_displacement(regime.min_shift, regime.max_shift)
                else:
                    dx, dy = displacements.get(frame_idx, (0, 0))
                shutter = (
                    float(shutter_scales[frame_idx])
                    if (cfg.couple_shutter_blur and self.config.sampling_mode == "conditional")
                    else None
                )
                blur_kernels[frame_idx] = build_trajectory_kernel(
                    dx,
                    dy,
                    lengths=regime.blur_lengths,
                    shutter_scale=shutter,
                )
        primary_kernel = blur_kernels.get(2, build_identity_kernel())
        return FrameState(
            shutter_scales=shutter_scales,
            gain_scales=gain_scales,
            displacements=displacements,
            blur_kernel=primary_kernel,
            blur_kernels=blur_kernels,
        )

    def sample_spatial_state(
        self,
        height,
        width,
        bracket_state: Optional[BracketState] = None,
        frame_state: Optional[FrameState] = None,
    ) -> SpatialState:
        """Sample spatial-level local radiance modulation and noise activation state."""
        del bracket_state, frame_state
        cfg = self.config.spatial
        if not cfg.enabled:
            return SpatialState(
                frame_index=None,
                gain=1.0,
                field=None,
                frame_modulations={},
                apply_noise=False,
            )

        apply_noise = _is_active(cfg.sensor_noise_probability)
        if not _is_active(cfg.local_radiance_probability) or not cfg.local_radiance_frames:
            return SpatialState(
                frame_index=None,
                gain=1.0,
                field=None,
                frame_modulations={},
                apply_noise=apply_noise,
            )

        if cfg.local_radiance_multi_frame:
            modulations: Dict[int, Tuple[float, np.ndarray]] = {}
            for frame_index in cfg.local_radiance_frames:
                gain = (
                    random.uniform(*cfg.short_gain_range)
                    if frame_index == 0
                    else random.uniform(*cfg.long_gain_range)
                )
                modulations[frame_index] = (
                    gain,
                    sample_spatial_radiance_field(height, width),
                )
            first_idx = cfg.local_radiance_frames[0]
            first_gain, first_field = modulations[first_idx]
            return SpatialState(
                frame_index=first_idx,
                gain=first_gain,
                field=first_field,
                frame_modulations=modulations,
                apply_noise=apply_noise,
            )

        frame_index = random.choice(cfg.local_radiance_frames)
        gain = (
            random.uniform(*cfg.short_gain_range)
            if frame_index == 0
            else random.uniform(*cfg.long_gain_range)
        )
        field = sample_spatial_radiance_field(height, width)
        return SpatialState(
            frame_index=frame_index,
            gain=gain,
            field=field,
            apply_noise=apply_noise,
        )

    @staticmethod
    def _composite(background, foreground, mask):
        foreground_chw = foreground.transpose(2, 0, 1)
        return (
            background * (1.0 - mask[None, ...])
            + foreground_chw * mask[None, ...]
        )

    def _compose_foreground(self, radiance, target, trajectory):
        if len(trajectory) != 3:
            raise ValueError("A foreground trajectory must contain three layers.")
        for frame_index, (foreground, mask) in enumerate(trajectory):
            radiance[frame_index] = self._composite(
                radiance[frame_index],
                foreground,
                mask,
            )
        reference_foreground, reference_mask = trajectory[1]
        target = self._composite(target, reference_foreground, reference_mask)
        return radiance, target

    @staticmethod
    def _apply_spatial_state(radiance, target, state: SpatialState):
        for frame_index, (gain, field) in state.iter_modulations():
            ldr_gain = 1.0 + (gain - 1.0) * field
            linear_gain = np.power(ldr_gain[None, ...], BASE_GAMMA)
            radiance[frame_index] *= linear_gain
            if frame_index == 1:
                target *= linear_gain
        return radiance, target

    def render(
        self,
        route,
        ldr_patch,
        target_patch,
        exposures,
        foreground_trajectory=None,
        bracket_state: Optional[BracketState] = None,
        frame_state: Optional[FrameState] = None,
        spatial_state: Optional[SpatialState] = None,
    ):
        """Render one exposure bracket from sampled or caller-supplied hierarchical states."""
        if route not in SYNTHESIS_ROUTES:
            raise ValueError(
                f"route must be one of {SYNTHESIS_ROUTES}, received {route!r}."
            )

        exposures = np.asarray(exposures, dtype=np.float32).copy()
        target = np.asarray(target_patch, dtype=np.float32).copy()
        if route == "original":
            return {
                "ldr": np.asarray(ldr_patch).copy(),
                "target": np.clip(target, 0.0, 1.0).astype(np.float32),
                "exposures": exposures,
                "gamma": np.float32(BASE_GAMMA),
                "route": route,
            }

        if route == "bracket_rerendering":
            radiance = linearize_bracket(ldr_patch, exposures)
        else:
            radiance = np.repeat(target[None, ...], 3, axis=0).astype(np.float32)

        height, width = radiance.shape[-2:]
        bracket_state = bracket_state or self.sample_bracket_state()
        frame_state = frame_state or self.sample_frame_state(bracket_state)
        spatial_state = spatial_state or self.sample_spatial_state(
            height,
            width,
            bracket_state,
            frame_state,
        )

        # 1. Spatial foreground compositing and local radiance modulation
        if foreground_trajectory is not None:
            radiance, target = self._compose_foreground(
                radiance,
                target,
                foreground_trajectory,
            )
        radiance, target = self._apply_spatial_state(radiance, target, spatial_state)

        # 2. Frame-level inter-frame camera displacement and intra-exposure motion blur
        for frame_index, (dx, dy) in frame_state.displacements.items():
            if dx != 0 or dy != 0:
                radiance[frame_index] = translate_radiance(radiance[frame_index], dx, dy)
        for frame_index, kernel in frame_state.get_blur_kernels().items():
            radiance[frame_index] = convolve_trajectory(radiance[frame_index], kernel)

        # 3. Exposure integration and signal-dependent sensor noise
        effective_exposures = exposures * frame_state.exposure_scales
        sensor_signal = integrate_sensor_signal(radiance, effective_exposures)
        if spatial_state.apply_noise:
            spatial_cfg = self.config.spatial
            for frame_index in spatial_cfg.noise_frames:
                gain = (
                    float(frame_state.gain_scales[frame_index])
                    if (
                        spatial_cfg.couple_gain_noise
                        and self.config.sampling_mode == "conditional"
                    )
                    else None
                )
                sensor_signal[frame_index] = apply_signal_dependent_noise(
                    sensor_signal[frame_index],
                    shot_noise_range=spatial_cfg.shot_noise_range,
                    read_noise_range=spatial_cfg.read_noise_range,
                    gain_scale=gain,
                )

        # 4. Bracket-shared white balance and power-law ISP encoding
        gains = bracket_state.white_balance
        sensor_signal *= gains.reshape(1, 3, 1, 1)
        target *= gains.reshape(3, 1, 1)

        return {
            "ldr": encode_ldr_bracket(
                np.clip(sensor_signal, 0.0, 1.0),
                bracket_state.gamma,
            ),
            "target": np.clip(target, 0.0, 1.0).astype(np.float32),
            "exposures": exposures,
            "gamma": np.float32(bracket_state.gamma),
            "route": route,
        }

    def synthesize(
        self,
        ldr_patch,
        target_patch,
        exposures,
        foreground_library: Optional[ForegroundRadianceLibrary] = None,
        route: Optional[str] = None,
    ):
        """Sample a route and optional foreground trajectory, then render one sample."""
        selected_route = route if route is not None else self.sample_route()
        foreground_trajectory = None
        if (
            selected_route != "original"
            and foreground_library is not None
            and self.config.spatial.enabled
            and _is_active(self.config.spatial.foreground_probability)
        ):
            foreground_trajectory = foreground_library.sample_trajectory()
        return self.render(
            route=selected_route,
            ldr_patch=ldr_patch,
            target_patch=target_patch,
            exposures=exposures,
            foreground_trajectory=foreground_trajectory,
        )
