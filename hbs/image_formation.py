"""Discrete image-formation operators for Hierarchical Bracket Synthesis (HBS)."""

import math
import random

import cv2
import numpy as np


UINT16_MAX = 65535.0
BASE_GAMMA = 2.2


def uint16_to_unit(image):
    return np.clip(image.astype(np.float32) / UINT16_MAX, 0.0, 1.0)


def unit_to_uint16(image):
    return np.rint(np.clip(image, 0.0, 1.0) * UINT16_MAX).astype(np.uint16)


def linearize_bracket(ldr_chw, exposures, gamma=BASE_GAMMA):
    """Invert a three-frame 16-bit LDR bracket to exposure-normalized radiance."""
    ldr = uint16_to_unit(ldr_chw).reshape(3, 3, *ldr_chw.shape[-2:])
    exposure = np.asarray(exposures, dtype=np.float32).reshape(3, 1, 1, 1)
    return np.power(ldr, float(gamma)) / np.maximum(exposure, 1e-8)


def integrate_sensor_signal(radiance, effective_exposures):
    """Compute clipped sensor signals from linear radiance and effective exposures."""
    exposure = np.asarray(effective_exposures, dtype=np.float32).reshape(3, 1, 1, 1)
    return np.clip(radiance.astype(np.float32) * exposure, 0.0, 1.0)


def encode_ldr_bracket(sensor_signal, gamma):
    """Apply power-law gamma encoding and 16-bit quantization."""
    encoded = np.power(np.clip(sensor_signal, 0.0, 1.0), 1.0 / float(gamma))
    return unit_to_uint16(encoded).reshape(9, *sensor_signal.shape[-2:])


def sample_spatial_radiance_field(height, width):
    """Sample a smooth anisotropic 2D Gaussian field for local illumination modulation."""
    center_x = random.uniform(0.0, width - 1.0)
    center_y = random.uniform(0.0, height - 1.0)
    sigma_long = random.uniform(max(12.0, width * 0.19), max(20.0, width * 0.50))
    sigma_short = sigma_long * random.uniform(0.5, 1.0)
    angle = random.uniform(0.0, math.pi)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = xx - center_x
    dy = yy - center_y
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    x_rotated = cos_angle * dx + sin_angle * dy
    y_rotated = -sin_angle * dx + cos_angle * dy
    return np.exp(
        -0.5
        * (
            (x_rotated / sigma_long) ** 2
            + (y_rotated / sigma_short) ** 2
        )
    ).astype(np.float32)


def smoothstep(values, low, high):
    position = np.clip((values - low) / max(high - low, 1e-8), 0.0, 1.0)
    return position * position * (3.0 - 2.0 * position)


def log_uniform(low, high):
    return math.exp(random.uniform(math.log(low), math.log(high)))


def sample_camera_displacement(min_shift=1, max_shift=2):
    """Sample a non-zero integer camera displacement within [min_shift, max_shift]."""
    min_shift = int(min_shift)
    max_shift = int(max_shift)
    if max_shift < min_shift or max_shift <= 0:
        return 0, 0
    while True:
        dx = random.randint(-max_shift, max_shift)
        dy = random.randint(-max_shift, max_shift)
        if max(abs(dx), abs(dy)) >= min_shift:
            return dx, dy


def translate_radiance(image, dx, dy, padding=2):
    """Translate a CHW radiance map by integer offsets using reflection padding."""
    dx = int(dx)
    dy = int(dy)
    if dx == 0 and dy == 0:
        return image.copy()
    _, height, width = image.shape
    pad = max(int(padding), abs(dx), abs(dy))
    padded = np.pad(
        image,
        ((0, 0), (pad, pad), (pad, pad)),
        mode="reflect",
    )
    y0 = pad + dy
    x0 = pad + dx
    return padded[:, y0:y0 + height, x0:x0 + width].copy()


def build_identity_kernel():
    """Return a unit Dirac impulse kernel representing inactive motion blur."""
    return np.ones((1, 1), dtype=np.float32)


def build_trajectory_kernel(dx, dy, lengths=(3, 5), shutter_scale=None):
    """Construct a normalized line kernel aligned with the camera displacement vector."""
    sorted_lengths = tuple(sorted(int(v) for v in lengths))
    if shutter_scale is not None and len(sorted_lengths) > 1:
        # Map larger relative shutter scales toward longer trajectory kernels.
        index = int(
            np.clip(
                round((float(shutter_scale) - 0.90) / 0.30 * (len(sorted_lengths) - 1)),
                0,
                len(sorted_lengths) - 1,
            )
        )
        length = sorted_lengths[index]
    else:
        length = int(random.choice(lengths))
    if length % 2 == 0:
        length += 1

    step_x = int(np.sign(dx))
    step_y = int(np.sign(dy))
    if step_x == 0 and step_y == 0:
        step_x = 1

    radius = length // 2
    center = length // 2
    kernel = np.zeros((length, length), dtype=np.float32)
    cv2.line(
        kernel,
        (center - step_x * radius, center - step_y * radius),
        (center + step_x * radius, center + step_y * radius),
        1.0,
        1,
    )
    return kernel / max(float(kernel.sum()), 1.0)


def convolve_trajectory(image, kernel):
    """Convolve each channel of a CHW radiance image with a 2D blur kernel."""
    if kernel is None or kernel.shape == (1, 1):
        return image
    output = np.empty_like(image, dtype=np.float32)
    for channel in range(image.shape[0]):
        output[channel] = cv2.filter2D(
            image[channel].astype(np.float32),
            ddepth=-1,
            kernel=kernel,
            borderType=cv2.BORDER_REFLECT_101,
        )
    return output


def apply_signal_dependent_noise(
    sensor_signal,
    shot_noise_range=(3e-5, 2e-4),
    read_noise_range=(2e-4, 1.2e-3),
    gain_scale=None,
):
    """Inject Poissonian-Gaussian shot and read noise weighted toward low-SNR regions."""
    ldr = np.power(np.clip(sensor_signal, 0.0, 1.0), 1.0 / BASE_GAMMA)
    peak = np.max(ldr, axis=0)
    under_weight = 1.0 - smoothstep(peak, 0.04, 0.14)
    under_weight = cv2.GaussianBlur(under_weight.astype(np.float32), (0, 0), 1.0)

    luminance = 0.2126 * ldr[0] + 0.7152 * ldr[1] + 0.0722 * ldr[2]
    local_luminance = cv2.GaussianBlur(luminance.astype(np.float32), (0, 0), 2.0)
    dark_weight = 1.0 - smoothstep(local_luminance, 0.03, 0.16)
    weight = np.power(
        np.clip(under_weight * dark_weight, 0.0, 1.0),
        1.2,
    ).astype(np.float32)
    if float(weight.max()) <= 1e-4:
        return sensor_signal

    shot_scale = log_uniform(shot_noise_range[0], shot_noise_range[1])
    read_sigma = log_uniform(read_noise_range[0], read_noise_range[1])
    if gain_scale is not None:
        gain = max(float(gain_scale), 1e-3)
        shot_scale *= gain
        read_sigma *= gain
    noise_std = np.sqrt(shot_scale * sensor_signal + read_sigma * read_sigma)
    noise = np.random.standard_normal(sensor_signal.shape).astype(np.float32)
    return np.clip(
        sensor_signal + weight[None, ...] * noise_std * noise,
        0.0,
        1.0,
    )
