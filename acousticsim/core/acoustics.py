from __future__ import annotations

import math

import torch

from .data import AcousticPaths, SimulationConfig

Tensor = torch.Tensor


def _band_spectrum(band_gains: Tensor, band_frequencies: Tensor, frequencies: Tensor) -> Tensor:
    idx = torch.searchsorted(band_frequencies, frequencies).clamp(1, band_frequencies.numel() - 1)
    lo, hi = idx - 1, idx
    ratio = (frequencies - band_frequencies[lo]) / (band_frequencies[hi] - band_frequencies[lo])
    return band_gains[..., lo] * (1 - ratio) + band_gains[..., hi] * ratio


def fractional_delay_taps(
    delay_samples: Tensor, config: SimulationConfig,
) -> tuple[Tensor, Tensor]:
    """FIR fractional-delay filters for a batch of sample delays.

    Returns ``(offsets [P], taps [P, K])`` such that a unit impulse delayed by
    ``delay_samples[p]`` is approximated by ``taps[p, k]`` placed at integer
    sample ``offsets[p] + k``. Supported ``config.fractional_delay`` modes:

    - ``"linear"``  — 2-tap linear interpolation.
    - ``"lagrange"`` — order-``config.lagrange_order`` Lagrange interpolation
      centred on the delay.
    - ``"windowed-sinc"`` — ``config.sinc_taps``-tap Hann-windowed sinc,
      normalized to unity DC gain. This is the finite-length counterpart of
      AcoustiX's exact spectral (full-length sinc) interpolation.
    """
    mode = config.fractional_delay
    if mode == "linear":
        base = torch.floor(delay_samples)
        frac = delay_samples - base
        return base.long(), torch.stack((1 - frac, frac), -1)
    if mode == "lagrange":
        order = config.lagrange_order
        if order < 1:
            raise ValueError("lagrange_order must be at least 1")
        base = torch.floor(delay_samples).long() - (order - 1) // 2
        mu = delay_samples - base.to(delay_samples.dtype)
        k = torch.arange(order + 1, device=delay_samples.device, dtype=delay_samples.dtype)
        taps = torch.ones(delay_samples.shape[0], order + 1,
                          device=delay_samples.device, dtype=delay_samples.dtype)
        for m in range(order + 1):
            factor = (mu[:, None] - m) / (k[None] - m)
            factor[:, m] = 1
            taps = taps * factor
        return base, taps
    if mode == "windowed-sinc":
        count = config.sinc_taps
        if count < 3 or count % 2 == 0:
            raise ValueError("sinc_taps must be an odd number >= 3")
        half = count // 2
        base = torch.floor(delay_samples).long() - half
        mu = delay_samples - base.to(delay_samples.dtype)
        k = torch.arange(count, device=delay_samples.device, dtype=delay_samples.dtype)
        x = k[None] - mu[:, None]
        window = (0.5 + 0.5 * torch.cos(math.pi * x / (half + 1))).clamp_min(0)
        taps = torch.sinc(x) * window
        return base, taps / taps.sum(-1, keepdim=True)
    raise ValueError(f"unknown fractional_delay mode: {mode!r}")


def delay_response(
    arrival_times: Tensor, frequencies: Tensor, config: SimulationConfig,
) -> Tensor:
    """[P, F] complex frequency response of the configured delay kernel."""
    if config.fractional_delay in ("ideal", "acoustix"):
        response = torch.exp(-2j * math.pi * arrival_times[:, None] * frequencies[None])
        if config.fractional_delay == "acoustix":
            # AcoustiX builds a one-sided complex spectrum and keeps the real
            # part of the IFFT; the Hermitian projection multiplies each path
            # by (1 + exp(2jπ·frac))/2, attenuating half-sample delays.
            delays = arrival_times * config.sample_rate
            frac = delays - torch.floor(delays)
            factor = (1 + torch.exp(2j * math.pi * frac.to(response.dtype))) / 2
            response = response * factor[:, None]
        return response
    offsets, taps = fractional_delay_taps(arrival_times * config.sample_rate, config)
    tap_indices = torch.arange(
        taps.shape[1], device=arrival_times.device, dtype=arrival_times.dtype,
    )
    basis = torch.exp(
        -2j * math.pi * tap_indices[:, None] * frequencies[None] / config.sample_rate
    )
    kernel = taps.to(basis.dtype) @ basis
    base_phase = torch.exp(
        -2j * math.pi * offsets.to(arrival_times.dtype)[:, None]
        * frequencies[None] / config.sample_rate
    )
    return kernel * base_phase


def excitation_spectrum(
    samples: int, config: SimulationConfig, device, dtype,
) -> Tensor | None:
    """rfft spectrum of the configured excitation kernel (None when flat).

    ``"acoustix-sinc"`` reproduces AcoustiX's IR template
    (``ir_kernel(x, frequency, decay)`` on ``x = linspace(-10, 10, 2·N)``,
    causal half, peak-normalized): a wide low-frequency sinc whose ringing
    sits at ``excitation_frequency·10/T`` Hz (400 Hz for the published
    0.5 s / frequency=40 configuration).
    """
    mode = config.excitation_kernel
    if mode == "none":
        return None
    if mode != "acoustix-sinc":
        raise ValueError(f"unknown excitation_kernel mode: {mode!r}")
    x = torch.linspace(-10, 10, 2 * samples, device=device, dtype=dtype)
    argument = config.excitation_frequency * math.pi * x
    kernel = torch.where(
        x == 0,
        torch.ones_like(x),
        torch.sin(argument) / (config.excitation_decay * argument),
    )
    template = kernel[samples:]
    template = template / template.max()
    return torch.fft.rfft(template)


def path_signs(paths: AcousticPaths, config: SimulationConfig) -> Tensor:
    """Per-path ±1 phase signs following the randomization policy.

    Direct sound and specular reflections below ``sign_random_min_order``
    always keep their sign. Specular orders at or above that threshold flip
    randomly when ``high_order_sign_randomization`` is set, and diffuse paths
    flip randomly when ``diffuse_sign_randomization`` is set. Draws come from
    a CPU generator seeded with ``sign_seed`` so CPU/CUDA results match.
    """
    count = len(paths)
    device, dtype = paths.lengths.device, paths.lengths.dtype
    diffuse = paths.diffuse_mask()
    randomize = torch.zeros(count, dtype=torch.bool, device=device)
    if config.high_order_sign_randomization:
        randomize |= ~diffuse & (paths.reflection_orders >= config.sign_random_min_order)
    if config.diffuse_sign_randomization:
        randomize |= diffuse
    signs = torch.ones(count, device=device, dtype=dtype)
    if bool(randomize.any()):
        generator = torch.Generator().manual_seed(config.sign_seed)
        draws = torch.randint(0, 2, (count,), generator=generator) * 2 - 1
        signs = torch.where(randomize, draws.to(device=device, dtype=dtype), signs)
    return signs


_PATH_CHUNK = 8192


def paths_to_rir(
    paths: AcousticPaths, band_frequencies: Tensor, config: SimulationConfig,
    channel_weights: Tensor | None = None,
) -> Tensor:
    samples = int(round(config.sample_rate * config.rir_seconds))
    bins = samples // 2 + 1
    f = torch.linspace(0, config.sample_rate / 2, bins, device=paths.lengths.device, dtype=paths.lengths.dtype)
    signed_gains = paths.band_gains * path_signs(paths, config)[:, None]
    spectrum = None
    for start in range(0, len(paths), _PATH_CHUNK):
        stop = start + _PATH_CHUNK
        gains = _band_spectrum(signed_gains[start:stop], band_frequencies, f)
        phase = delay_response(paths.arrival_times[start:stop], f, config)
        response = gains.to(phase.dtype) * phase
        if channel_weights is None:
            part = response.sum(0, keepdim=True)
        else:
            part = torch.einsum("cp,pf->cf", channel_weights[:, start:stop].to(response.dtype), response)
        spectrum = part if spectrum is None else spectrum + part
    excitation = excitation_spectrum(samples, config, paths.lengths.device, paths.lengths.dtype)
    if excitation is not None:
        spectrum = spectrum * excitation[None]
    return torch.fft.irfft(spectrum, n=samples, dim=-1)


def receiver_rir(
    paths: AcousticPaths, band_frequencies: Tensor, receiver, config: SimulationConfig,
) -> Tensor:
    """Multi-channel RIR through a receiver transfer function.

    ``receiver`` is a ``ReceiverTransferFunction`` whose ``response()`` maps
    arrival directions and the frequency grid to per-channel complex spectra;
    the per-path delay kernel, sign policy, and excitation kernel follow the
    same configuration as ``paths_to_rir``.
    """
    samples = int(round(config.sample_rate * config.rir_seconds))
    bins = samples // 2 + 1
    f = torch.linspace(0, config.sample_rate / 2, bins, device=paths.lengths.device, dtype=paths.lengths.dtype)
    signed_gains = paths.band_gains * path_signs(paths, config)[:, None]
    chunk = max(1, min(_PATH_CHUNK, (1 << 24) // max(1, receiver.channels * bins)))
    spectrum = None
    for start in range(0, len(paths), chunk):
        stop = start + chunk
        gains = _band_spectrum(signed_gains[start:stop], band_frequencies, f)
        phase = delay_response(paths.arrival_times[start:stop], f, config)
        transfer = receiver.response(paths.directions[start:stop], f)
        part = ((gains.to(phase.dtype) * phase)[None] * transfer.to(phase.dtype)).sum(1)
        spectrum = part if spectrum is None else spectrum + part
    excitation = excitation_spectrum(samples, config, paths.lengths.device, paths.lengths.dtype)
    if excitation is not None:
        spectrum = spectrum * excitation[None]
    return torch.fft.irfft(spectrum, n=samples, dim=-1)


def real_sh(directions: Tensor, order: int) -> Tensor:
    """ACN-ordered, orthonormal real spherical harmonics through recurrence."""
    if order < 0:
        raise ValueError("Ambisonics order must be non-negative")
    x, y, z = directions.unbind(-1)
    phi = torch.atan2(y, x)
    result = []
    # Associated Legendre polynomials without Condon-Shortley phase.
    p: dict[tuple[int, int], Tensor] = {(0, 0): torch.ones_like(z)}
    for l in range(order + 1):
        if l > 0:
            p[(l, l)] = (2 * l - 1) * torch.sqrt((1 - z.square()).clamp_min(0)) * p[(l - 1, l - 1)]
            p[(l, l - 1)] = (2 * l - 1) * z * p[(l - 1, l - 1)]
        for m in range(0, max(0, l - 1)):
            p[(l, m)] = ((2 * l - 1) * z * p[(l - 1, m)] - (l + m - 1) * p[(l - 2, m)]) / (l - m)
        for m in range(-l, l + 1):
            am = abs(m)
            norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
            if m < 0:
                value = math.sqrt(2) * norm * p[(l, am)] * torch.sin(am * phi)
            elif m > 0:
                value = math.sqrt(2) * norm * p[(l, am)] * torch.cos(am * phi)
            else:
                value = norm * p[(l, 0)]
            result.append(value)
    return torch.stack(result, -1)


def ambisonics_rir(paths: AcousticPaths, bands: Tensor, config: SimulationConfig, order: int = 1) -> Tensor:
    weights = real_sh(paths.directions, order).T
    return paths_to_rir(paths, bands, config, weights)


def microphone_array_rir(
    paths: AcousticPaths, bands: Tensor, microphone_positions: Tensor, config: SimulationConfig
) -> Tensor:
    samples = int(round(config.sample_rate * config.rir_seconds))
    bins = samples // 2 + 1
    f = torch.linspace(0, config.sample_rate / 2, bins, device=paths.lengths.device, dtype=paths.lengths.dtype)
    signed_gains = paths.band_gains * path_signs(paths, config)[:, None]
    delays = -(microphone_positions[:, None] * paths.directions[None]).sum(-1) / config.speed_of_sound
    mic_count = microphone_positions.shape[0]
    spectrum = None
    for start in range(0, len(paths), _PATH_CHUNK):
        stop = start + _PATH_CHUNK
        gains = _band_spectrum(signed_gains[start:stop], bands, f)
        arrivals = paths.arrival_times[start:stop][None] + delays[:, start:stop]
        phase = delay_response(arrivals.reshape(-1), f, config)
        phase = phase.reshape(mic_count, arrivals.shape[1], -1)
        part = (gains[None].to(phase.dtype) * phase).sum(1)
        spectrum = part if spectrum is None else spectrum + part
    excitation = excitation_spectrum(samples, config, paths.lengths.device, paths.lengths.dtype)
    if excitation is not None:
        spectrum = spectrum * excitation[None]
    return torch.fft.irfft(spectrum, n=samples, dim=-1)


def acoustic_metrics(rir: Tensor, sample_rate: int) -> dict[str, float]:
    h = rir.reshape(-1, rir.shape[-1]).square().mean(0)
    peak = int(h.argmax())
    tail = torch.flip(torch.cumsum(torch.flip(h, [0]), 0), [0]).clamp_min(1e-20)
    decay = 10 * torch.log10(tail / tail.max())
    t = torch.arange(h.numel(), device=h.device) / sample_rate

    def rt(lo: float, hi: float, scale: float) -> float:
        mask = (decay <= lo) & (decay >= hi)
        if mask.sum() < 2:
            return float("nan")
        a = torch.stack((t[mask], torch.ones_like(t[mask])), 1)
        slope = torch.linalg.lstsq(a, decay[mask, None]).solution[0, 0]
        return float(scale / (-slope)) if slope < 0 else float("nan")

    total = h.sum().clamp_min(1e-20)
    c50_i, c80_i = min(h.numel(), peak + int(.05 * sample_rate)), min(h.numel(), peak + int(.08 * sample_rate))
    c50 = 10 * torch.log10(h[:c50_i].sum() / h[c50_i:].sum().clamp_min(1e-20))
    c80 = 10 * torch.log10(h[:c80_i].sum() / h[c80_i:].sum().clamp_min(1e-20))
    return {"EDT_s": rt(0, -10, 60), "T20_s": rt(-5, -25, 60), "T30_s": rt(-5, -35, 60),
            "C50_dB": float(c50), "C80_dB": float(c80), "peak_time_s": peak / sample_rate,
            "energy": float(total)}
