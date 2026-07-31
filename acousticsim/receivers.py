"""Receiver-side transfer functions for multi-channel IR synthesis.

Each receiver maps path arrival directions (unit vectors pointing from the
receiver toward the first reflection/source, the ``AcousticPaths.directions``
convention) and a frequency grid to a complex per-channel response. All
receivers share a fixed body frame: +x front, +y left, +z up, centred on the
receiver position.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import torch

Tensor = torch.Tensor

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"


class ReceiverTransferFunction:
    """Base class: frequency-domain directional response per channel."""

    channels: int = 1
    kind: str = "base"

    def response(self, directions: Tensor, frequencies: Tensor) -> Tensor:
        """Return the complex response [channels, paths, frequencies]."""
        raise NotImplementedError

    def geometry(self) -> Optional[Tensor]:
        """Channel reference positions [channels, 3] when geometric, else None."""
        return None


def _delay_phase(delays: Tensor, frequencies: Tensor) -> Tensor:
    """exp(-2jπ f τ) for per-(channel, path) delays [C, P] -> [C, P, F]."""
    return torch.exp(-2j * math.pi * delays[..., None] * frequencies[None, None])


class MonoReceiver(ReceiverTransferFunction):
    """Single uniform (omnidirectional) channel."""

    channels = 1
    kind = "mono"

    def geometry(self) -> Tensor:
        return torch.zeros(1, 3)

    def response(self, directions: Tensor, frequencies: Tensor) -> Tensor:
        shape = (1, directions.shape[0], frequencies.shape[0])
        return torch.ones(shape, device=directions.device, dtype=torch.complex64)


class SphericalHeadHrtf(ReceiverTransferFunction):
    """Two-channel parametric HRTF (Woodworth ITD + Duda-Brown head shadow).

    Ears sit on a rigid sphere of ``head_radius`` at ±y. The interaural time
    difference follows the Woodworth model and the head-shadow magnitude uses
    the Duda-Brown single-pole/zero approximation, so no measured HRTF data
    set is required.
    """

    channels = 2
    kind = "hrtf"

    def __init__(self, head_radius: float = .0875, speed_of_sound: float = 343.0):
        if head_radius <= 0:
            raise ValueError("head_radius must be positive")
        self.head_radius = head_radius
        self.speed_of_sound = speed_of_sound

    def geometry(self) -> Tensor:
        return torch.tensor([[0., self.head_radius, 0.], [0., -self.head_radius, 0.]])

    def response(self, directions: Tensor, frequencies: Tensor) -> Tensor:
        device, dtype = directions.device, directions.dtype
        ears = torch.tensor([[0., 1., 0.], [0., -1., 0.]], device=device, dtype=dtype)
        cos_gamma = torch.einsum("ed,pd->ep", ears, directions).clamp(-1, 1)
        gamma = torch.acos(cos_gamma)
        a, c = self.head_radius, self.speed_of_sound
        # Woodworth: direct incidence leads by the projection, shadowed side
        # lags by the arc length around the sphere.
        delays = torch.where(
            gamma < math.pi / 2, -a / c * cos_gamma, a / c * (gamma - math.pi / 2),
        )
        # Duda-Brown shadow filter H(ω) = (α jω + β) / (jω + β), β = 2c/a.
        alpha = (1 + cos_gamma)[..., None]
        beta = 2 * c / a
        omega = 2 * math.pi * frequencies[None, None]
        shadow = (alpha * 1j * omega + beta) / (1j * omega + beta)
        return shadow.to(torch.complex64) * _delay_phase(delays, frequencies).to(torch.complex64)


class GeometricArrayReceiver(ReceiverTransferFunction):
    """Free-field (plane-wave) array response from channel positions."""

    def __init__(self, positions: Tensor, speed_of_sound: float = 343.0, kind: str = "array"):
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 1:
            raise ValueError("positions must have shape [channels, 3]")
        self.positions = positions
        self.speed_of_sound = speed_of_sound
        self.channels = positions.shape[0]
        self.kind = kind

    def geometry(self) -> Tensor:
        return self.positions

    def response(self, directions: Tensor, frequencies: Tensor) -> Tensor:
        positions = self.positions.to(directions.device, directions.dtype)
        delays = -torch.einsum("cd,pd->cp", positions, directions) / self.speed_of_sound
        return _delay_phase(delays, frequencies).to(torch.complex64)


def circular_array(
    channels: int = 8, radius: float = .0365, speed_of_sound: float = 343.0,
) -> GeometricArrayReceiver:
    """n-channel circular array in the xy plane, channel 0 at +x."""
    if channels < 1 or radius <= 0:
        raise ValueError("channels must be >= 1 and radius positive")
    angles = torch.arange(channels, dtype=torch.float32) * (2 * math.pi / channels)
    positions = radius * torch.stack(
        (torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)), -1,
    )
    return GeometricArrayReceiver(positions, speed_of_sound, kind="circular")


def linear_array(
    channels: int = 8, spacing: float = .05, speed_of_sound: float = 343.0,
) -> GeometricArrayReceiver:
    """n-channel uniform linear array along the y axis, centred on origin."""
    if channels < 1 or spacing <= 0:
        raise ValueError("channels must be >= 1 and spacing positive")
    offsets = (torch.arange(channels, dtype=torch.float32) - (channels - 1) / 2) * spacing
    positions = torch.stack(
        (torch.zeros_like(offsets), offsets, torch.zeros_like(offsets)), -1,
    )
    return GeometricArrayReceiver(positions, speed_of_sound, kind="linear")


class HarkTransferFunction(ReceiverTransferFunction):
    """Measured HARK transfer function (e.g. the 8ch TAMAGO ``tamago_rectf``).

    The zip is parsed with the scripts under ``tools/hark_tf``. Directions are
    matched either to the nearest measured source azimuth
    (``interpolation="nearest"``, the tamago set spans a horizontal ring in
    5° steps) or evaluated through a regularized spherical-harmonics fit
    (``interpolation="spherical-harmonics"``): the complex spectra of every
    (channel, bin) are least-squares fitted with real SH up to ``sh_order``
    (default 12) using Tikhonov regularization ``sh_regularization`` —
    essential because the measured directions cover only a ring, which makes
    plain SH fitting rank-deficient — and evaluated at arbitrary arrival
    directions. For ring-only sets the query is projected onto the measured
    ring elevation (matching the nearest lookup's azimuth-only behaviour),
    so SH acts as a smooth azimuth interpolator. Ring reconstruction error of
    the fit is ~4-10% below 5 kHz and ~25% at 5-8 kHz where the
    inter-channel phase rotates fastest. The
    complex spectra are interpolated onto the simulation frequency grid and
    tapered to zero above the measured bandwidth (fs/2 of the recording,
    8 kHz for tamago). The common bulk delay of the measurement window and
    the global magnitude scale are removed at load time so only the relative
    inter-channel structure (delays, level differences, scattering) is
    applied.
    """

    kind = "tamago_rectf"

    def __init__(
        self, tf_path: str | Path = _TOOLS_DIR / "tamago_rectf.zip",
        interpolation: str = "nearest", sh_order: int = 12,
        sh_regularization: float = 1e-3,
    ):
        if interpolation not in ("nearest", "spherical-harmonics"):
            raise ValueError(
                f"unknown interpolation: {interpolation!r} "
                "(choose 'nearest' or 'spherical-harmonics')"
            )
        if sh_order < 0:
            raise ValueError("sh_order must be non-negative")
        self.interpolation = interpolation
        self.sh_order = sh_order
        tools_dir = str(_TOOLS_DIR)
        if tools_dir not in sys.path:
            sys.path.append(tools_dir)
        from hark_tf import read_hark_tf

        config = read_hark_tf(str(tf_path))
        indices = sorted(config["tf"])
        spectra, azimuths, positions = [], [], []
        for index in indices:
            entry = config["tf"][index]
            spectra.append(torch.tensor(entry["mat"], dtype=torch.complex64))
            x, y, z = entry["position"]
            azimuths.append(math.atan2(y, x))
            positions.append((x, y, z))
        stack = torch.stack(spectra)                     # [D, C, B]
        order = torch.argsort(torch.tensor(azimuths))
        self.azimuths = torch.tensor(azimuths)[order]    # ascending, -pi..pi
        self.directions = torch.nn.functional.normalize(
            torch.tensor(positions, dtype=torch.float32)[order], dim=-1,
        )
        elevation = torch.asin(self.directions[:, 2].clamp(-1, 1))
        self.ring_elevation = float(elevation.mean())
        # A single-ring measurement (like tamago) constrains azimuth only;
        # SH evaluation projects queries onto the ring in that case.
        self.ring_only = float(elevation.std()) < 1e-3
        stack = stack[order]
        self.channels = stack.shape[1]
        rate = float(config.get("samplingRate") or 16000)
        nfft = int(config.get("nfft") or (2 * (stack.shape[2] - 1)))
        self.bin_frequencies = torch.arange(stack.shape[2]) * rate / nfft
        # Remove the shared measurement-window delay (phase slope averaged
        # over all directions and channels) and the global magnitude scale.
        phase = torch.angle(stack)
        unwrapped = phase.double()
        for b in range(1, unwrapped.shape[2]):
            step = unwrapped[..., b] - unwrapped[..., b - 1]
            unwrapped[..., b] -= (2 * math.pi) * torch.round(step / (2 * math.pi))
        df = float(self.bin_frequencies[1] - self.bin_frequencies[0])
        slopes = (unwrapped[..., 1:] - unwrapped[..., :-1]).mean() / df
        self.bulk_delay = float(-slopes / (2 * math.pi))
        compensation = torch.exp(
            2j * math.pi * self.bulk_delay * self.bin_frequencies,
        ).to(torch.complex64)
        stack = stack * compensation[None, None]
        self.spectra = stack / stack.abs().mean().clamp_min(1e-12)
        self.sh_coefficients = None
        if interpolation == "spherical-harmonics":
            from .acoustics import real_sh

            basis = real_sh(self.directions, sh_order)   # [D, K]
            gram = basis.T @ basis
            ridge = sh_regularization * gram.diagonal().mean().clamp_min(1e-12)
            identity = torch.eye(gram.shape[0], dtype=gram.dtype)
            solver = torch.linalg.solve(gram + ridge * identity, basis.T)
            flat = self.spectra.reshape(self.spectra.shape[0], -1)
            self.sh_coefficients = solver.to(torch.complex64) @ flat  # [K, C*B]

    def _direction_spectra(self, directions: Tensor) -> Tensor:
        """Measured spectra at arbitrary arrival directions [P, C, B]."""
        if self.interpolation == "spherical-harmonics":
            from .acoustics import real_sh

            query = directions.cpu().to(torch.float32)
            if self.ring_only:
                # Off-ring extrapolation of a ring-only fit is degenerate
                # (min-norm SH shrinks away from the data support), so keep
                # the azimuth and project onto the measured ring elevation —
                # the same elevation handling as the nearest lookup.
                azimuth = torch.atan2(query[:, 1], query[:, 0])
                cos_e = math.cos(self.ring_elevation)
                sin_e = math.sin(self.ring_elevation)
                query = torch.stack((
                    torch.cos(azimuth) * cos_e, torch.sin(azimuth) * cos_e,
                    torch.full_like(azimuth, sin_e),
                ), -1)
            basis = real_sh(query, self.sh_order)
            flat = basis.to(torch.complex64) @ self.sh_coefficients
            return flat.reshape(directions.shape[0], self.channels, -1)
        azimuth = torch.atan2(directions[:, 1], directions[:, 0]).cpu()
        delta = (azimuth[:, None] - self.azimuths[None]).abs()
        delta = torch.minimum(delta, 2 * math.pi - delta)
        return self.spectra[delta.argmin(-1)]

    def response(self, directions: Tensor, frequencies: Tensor) -> Tensor:
        selected = self._direction_spectra(directions)   # [P, C, B]
        f = frequencies.cpu().to(self.bin_frequencies.dtype)
        limit = float(self.bin_frequencies[-1])
        index = torch.searchsorted(self.bin_frequencies, f).clamp(1, self.bin_frequencies.numel() - 1)
        lo, hi = index - 1, index
        ratio = (
            (f - self.bin_frequencies[lo]) / (self.bin_frequencies[hi] - self.bin_frequencies[lo])
        ).clamp(0, 1).to(torch.complex64)
        interpolated = selected[..., lo] * (1 - ratio) + selected[..., hi] * ratio
        # Raised-cosine taper to zero over the last 5% of the measured band.
        taper_start = .95 * limit
        taper = torch.ones_like(f)
        rising = (f > taper_start) & (f <= limit)
        taper[rising] = .5 + .5 * torch.cos(
            math.pi * (f[rising] - taper_start) / (limit - taper_start),
        )
        taper[f > limit] = 0
        result = interpolated * taper.to(torch.complex64)
        return result.permute(1, 0, 2).to(directions.device)


def make_receiver(kind: str, **kwargs) -> ReceiverTransferFunction:
    """Factory for the switchable receiver transfer functions.

    Kinds: ``"mono"`` (単一無指向性), ``"hrtf"`` (2ch球面頭部モデル),
    ``"circular"`` / ``"linear"`` (幾何計算のnチャネルアレイ),
    ``"tamago_rectf"`` (HARK実測8chタマゴ伝達関数).
    """
    factories = {
        "mono": MonoReceiver,
        "hrtf": SphericalHeadHrtf,
        "circular": circular_array,
        "linear": linear_array,
        "tamago_rectf": HarkTransferFunction,
    }
    if kind not in factories:
        raise ValueError(f"unknown receiver kind: {kind!r} (choose from {sorted(factories)})")
    return factories[kind](**kwargs)
