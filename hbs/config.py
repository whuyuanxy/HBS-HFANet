"""Configuration dataclasses for Hierarchical Bracket Synthesis (HBS)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Tuple, Union


@dataclass(frozen=True)
class DynamicRegime:
    """Stack-wide exposure and motion bounds (c_dyn) for frame-level sampling."""

    short_exposure_range: Tuple[float, float] = (0.85, 0.95)
    long_exposure_range: Tuple[float, float] = (1.05, 1.20)
    min_shift: int = 1
    max_shift: int = 2
    blur_lengths: Tuple[int, ...] = (3, 5)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DynamicRegime":
        defaults = cls()
        return cls(
            short_exposure_range=tuple(
                float(v) for v in data.get("short_exposure_range", defaults.short_exposure_range)
            ),
            long_exposure_range=tuple(
                float(v) for v in data.get("long_exposure_range", defaults.long_exposure_range)
            ),
            min_shift=int(data.get("min_shift", defaults.min_shift)),
            max_shift=int(data.get("max_shift", defaults.max_shift)),
            blur_lengths=tuple(
                int(v) for v in data.get("blur_lengths", defaults.blur_lengths)
            ),
        )


DEFAULT_DYNAMIC_REGIMES: Tuple[DynamicRegime, ...] = (
    DynamicRegime(
        short_exposure_range=(0.90, 0.96),
        long_exposure_range=(1.04, 1.12),
        min_shift=1,
        max_shift=1,
        blur_lengths=(3,),
    ),
    DynamicRegime(
        short_exposure_range=(0.85, 0.95),
        long_exposure_range=(1.05, 1.20),
        min_shift=1,
        max_shift=2,
        blur_lengths=(3, 5),
    ),
    DynamicRegime(
        short_exposure_range=(0.80, 0.92),
        long_exposure_range=(1.08, 1.25),
        min_shift=1,
        max_shift=3,
        blur_lengths=(3, 5, 7),
    ),
)


@dataclass
class RouteConfig:
    """Sampling weights for Routes A (original), B (re-rendering), and C (HDR-to-bracket)."""

    original: float = 0.30
    bracket_rerendering: float = 0.60
    hdr_to_bracket: float = 0.10

    def normalized(self) -> Tuple[float, float, float]:
        weights = (
            max(float(self.original), 0.0),
            max(float(self.bracket_rerendering), 0.0),
            max(float(self.hdr_to_bracket), 0.0),
        )
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("At least one synthesis route probability must be positive.")
        return tuple(w / total for w in weights)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RouteConfig":
        defaults = cls()
        return cls(
            original=float(data.get("original", defaults.original)),
            bracket_rerendering=float(
                data.get("bracket_rerendering", defaults.bracket_rerendering)
            ),
            hdr_to_bracket=float(
                data.get("hdr_to_bracket", defaults.hdr_to_bracket)
            ),
        )


@dataclass
class BracketLevelConfig:
    """Bracket-level ISP and acquisition-regime sampling settings."""

    enabled: bool = True
    gamma_probability: float = 1.0
    gamma_range: Tuple[float, float] = (2.0, 2.4)
    white_balance_probability: float = 1.0
    white_balance_delta_range: Tuple[float, float] = (-0.10, 0.10)
    sample_dynamic_regime: bool = False
    default_regime: DynamicRegime = field(default_factory=DynamicRegime)
    dynamic_regimes: Tuple[DynamicRegime, ...] = DEFAULT_DYNAMIC_REGIMES

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BracketLevelConfig":
        defaults = cls()
        default_regime = (
            DynamicRegime.from_dict(data["default_regime"])
            if "default_regime" in data
            else defaults.default_regime
        )
        dynamic_regimes = (
            tuple(DynamicRegime.from_dict(item) for item in data["dynamic_regimes"])
            if "dynamic_regimes" in data
            else defaults.dynamic_regimes
        )
        return cls(
            enabled=bool(data.get("enabled", defaults.enabled)),
            gamma_probability=float(data.get("gamma_probability", defaults.gamma_probability)),
            gamma_range=tuple(float(v) for v in data.get("gamma_range", defaults.gamma_range)),
            white_balance_probability=float(
                data.get("white_balance_probability", defaults.white_balance_probability)
            ),
            white_balance_delta_range=tuple(
                float(v)
                for v in data.get("white_balance_delta_range", defaults.white_balance_delta_range)
            ),
            sample_dynamic_regime=bool(
                data.get("sample_dynamic_regime", defaults.sample_dynamic_regime)
            ),
            default_regime=default_regime,
            dynamic_regimes=dynamic_regimes,
        )


@dataclass
class FrameLevelConfig:
    """Frame-level exposure, camera-motion, and motion-blur sampling settings."""

    enabled: bool = True
    exposure_probability: float = 1.0
    camera_motion_probability: float = 1.0
    motion_blur_probability: float = 1.0
    gain_scale_range: Tuple[float, float] = (0.95, 1.05)
    blur_frames: Tuple[int, ...] = (2,)
    couple_shutter_blur: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FrameLevelConfig":
        defaults = cls()
        return cls(
            enabled=bool(data.get("enabled", defaults.enabled)),
            exposure_probability=float(
                data.get("exposure_probability", defaults.exposure_probability)
            ),
            camera_motion_probability=float(
                data.get("camera_motion_probability", defaults.camera_motion_probability)
            ),
            motion_blur_probability=float(
                data.get("motion_blur_probability", defaults.motion_blur_probability)
            ),
            gain_scale_range=tuple(
                float(v) for v in data.get("gain_scale_range", defaults.gain_scale_range)
            ),
            blur_frames=tuple(int(v) for v in data.get("blur_frames", defaults.blur_frames)),
            couple_shutter_blur=bool(
                data.get("couple_shutter_blur", defaults.couple_shutter_blur)
            ),
        )


@dataclass
class SpatialLevelConfig:
    """Spatial-level foreground, local illumination, and sensor-noise settings."""

    enabled: bool = True
    foreground_probability: float = 1.0
    local_radiance_probability: float = 1.0
    short_gain_range: Tuple[float, float] = (0.7, 0.9)
    long_gain_range: Tuple[float, float] = (1.1, 1.5)
    local_radiance_frames: Tuple[int, ...] = (0, 2)
    local_radiance_multi_frame: bool = False
    sensor_noise_probability: float = 1.0
    noise_frames: Tuple[int, ...] = (0,)
    shot_noise_range: Tuple[float, float] = (3e-5, 2e-4)
    read_noise_range: Tuple[float, float] = (2e-4, 1.2e-3)
    couple_gain_noise: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SpatialLevelConfig":
        defaults = cls()
        return cls(
            enabled=bool(data.get("enabled", defaults.enabled)),
            foreground_probability=float(
                data.get("foreground_probability", defaults.foreground_probability)
            ),
            local_radiance_probability=float(
                data.get("local_radiance_probability", defaults.local_radiance_probability)
            ),
            short_gain_range=tuple(
                float(v) for v in data.get("short_gain_range", defaults.short_gain_range)
            ),
            long_gain_range=tuple(
                float(v) for v in data.get("long_gain_range", defaults.long_gain_range)
            ),
            local_radiance_frames=tuple(
                int(v) for v in data.get("local_radiance_frames", defaults.local_radiance_frames)
            ),
            local_radiance_multi_frame=bool(
                data.get("local_radiance_multi_frame", defaults.local_radiance_multi_frame)
            ),
            sensor_noise_probability=float(
                data.get("sensor_noise_probability", defaults.sensor_noise_probability)
            ),
            noise_frames=tuple(int(v) for v in data.get("noise_frames", defaults.noise_frames)),
            shot_noise_range=tuple(
                float(v) for v in data.get("shot_noise_range", defaults.shot_noise_range)
            ),
            read_noise_range=tuple(
                float(v) for v in data.get("read_noise_range", defaults.read_noise_range)
            ),
            couple_gain_noise=bool(
                data.get("couple_gain_noise", defaults.couple_gain_noise)
            ),
        )


@dataclass
class HBSConfig:
    """Top-level configuration for Hierarchical Bracket Synthesis."""

    routes: RouteConfig = field(default_factory=RouteConfig)
    bracket: BracketLevelConfig = field(default_factory=BracketLevelConfig)
    frame: FrameLevelConfig = field(default_factory=FrameLevelConfig)
    spatial: SpatialLevelConfig = field(default_factory=SpatialLevelConfig)
    sampling_mode: str = "conditional"

    def __post_init__(self):
        if self.sampling_mode not in ("conditional", "independent"):
            raise ValueError(
                f"sampling_mode must be 'conditional' or 'independent', got {self.sampling_mode!r}."
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HBSConfig":
        """Build an HBSConfig from a nested dictionary (e.g., parsed from YAML/JSON)."""
        if "hbs" in data and isinstance(data["hbs"], Mapping):
            data = data["hbs"]
        return cls(
            routes=RouteConfig.from_dict(data.get("routes", {})),
            bracket=BracketLevelConfig.from_dict(data.get("bracket", {})),
            frame=FrameLevelConfig.from_dict(data.get("frame", {})),
            spatial=SpatialLevelConfig.from_dict(data.get("spatial", {})),
            sampling_mode=str(data.get("sampling_mode", "conditional")),
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "HBSConfig":
        """Load an HBSConfig from a YAML file."""
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load YAML HBS configs (pip install pyyaml)."
            ) from exc

        yaml_path = Path(path)
        with yaml_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected a YAML mapping in {yaml_path}, got {type(data).__name__}.")
        return cls.from_dict(data)
