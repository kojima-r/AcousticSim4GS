"""Display series and summaries computed from impulse responses.

Downsampled waveform envelopes, Schroeder decay curves, octave-band
energies, smoothed spectra, and the per-engine payload/metric summaries
embedded into the comparison reports.
"""

from __future__ import annotations

import math

import torch

from ..core.acoustics import acoustic_metrics

BANDS = (125., 250., 500., 1000., 2000., 4000.)
DISPLAY_MS = 150.
ENVELOPE_BLOCKS = 240
EDC_POINTS = 300
SPECTRUM_POINTS = 60
SPECTRUM_RANGE_HZ = (50., 20_000.)


def _finite(value: float, digits: int) -> float | None:
    return round(value, digits) if math.isfinite(value) else None


def _envelope(ir: torch.Tensor, sample_rate: int) -> list[dict]:
    shown = min(ir.numel(), int(DISPLAY_MS / 1000 * sample_rate))
    peak = float(ir.abs().max().clamp_min(1e-12))
    normalized = ir[:shown] / peak
    block = max(1, shown // ENVELOPE_BLOCKS)
    usable = (shown // block) * block
    blocks = normalized[:usable].reshape(-1, block)
    times = (torch.arange(blocks.shape[0]) * block + block / 2) / sample_rate * 1000
    return [
        {
            "t": round(float(t), 3),
            "lo": round(float(lo), 4),
            "hi": round(float(hi), 4),
        }
        for t, lo, hi in zip(times, blocks.amin(-1), blocks.amax(-1))
    ]


def _schroeder_db(ir: torch.Tensor, sample_rate: int) -> list[dict]:
    energy = ir.square()
    edc = torch.flip(torch.cumsum(torch.flip(energy, [0]), 0), [0])
    edc = 10 * torch.log10((edc / edc.max().clamp_min(1e-20)).clamp_min(1e-12))
    shown = min(ir.numel(), int(DISPLAY_MS / 1000 * sample_rate))
    step = max(1, shown // EDC_POINTS)
    idx = torch.arange(0, shown, step)
    return [
        {"t": round(float(i) / sample_rate * 1000, 3), "db": round(float(edc[i]), 2)}
        for i in idx
    ]


def _band_energies_db(ir: torch.Tensor, sample_rate: int) -> list[float]:
    spectrum = torch.fft.rfft(ir).abs().square()
    freqs = torch.fft.rfftfreq(ir.numel(), 1 / sample_rate)
    energies = []
    for center in BANDS:
        lo, hi = center / math.sqrt(2), center * math.sqrt(2)
        band = spectrum[(freqs >= lo) & (freqs < hi)].sum()
        energies.append(10 * math.log10(max(float(band), 1e-20)))
    top = max(energies)
    return [round(e - top, 2) for e in energies]


def _spectrum_db(ir: torch.Tensor, sample_rate: int) -> list[dict]:
    """1/6-octave smoothed magnitude spectrum, normalized to 0 dB peak."""
    power = torch.fft.rfft(ir).abs().square()
    freqs = torch.fft.rfftfreq(ir.numel(), 1 / sample_rate)
    lo_hz, hi_hz = SPECTRUM_RANGE_HZ
    hi_hz = min(hi_hz, sample_rate / 2)
    centers = torch.logspace(
        math.log10(lo_hz), math.log10(hi_hz), SPECTRUM_POINTS,
    )
    half = 2 ** (1 / 12)
    points = []
    for center in centers.tolist():
        window = power[(freqs >= center / half) & (freqs < center * half)]
        if not window.numel():
            continue
        points.append(
            {"f": round(center, 1),
             "db": 10 * math.log10(max(float(window.mean()), 1e-20))}
        )
    top = max(point["db"] for point in points)
    return [{"f": p["f"], "db": round(p["db"] - top, 2)} for p in points]


def _metric_summary(ir: torch.Tensor, sample_rate: int) -> dict:
    metrics = acoustic_metrics(ir, sample_rate)
    t20 = _finite(metrics["T20_s"], 3)
    t30 = _finite(metrics["T30_s"], 3)
    rt60 = t30 if t30 is not None else t20
    return {
        "peakTimeMs": round(1000 * metrics["peak_time_s"], 3),
        "C50_dB": _finite(metrics["C50_dB"], 2),
        "C80_dB": _finite(metrics["C80_dB"], 2),
        "T20_s": t20,
        "T30_s": t30,
        "RT60_s": rt60,
        "RT60_basis": "T30" if t30 is not None else ("T20" if t20 is not None else None),
    }


def _engine_payload(ir: torch.Tensor, arrival_ms: list[float], sample_rate: int) -> dict:
    return {
        "directToaMs": round(min(arrival_ms), 3) if arrival_ms else None,
        **_metric_summary(ir, sample_rate),
        "bandsDb": _band_energies_db(ir, sample_rate),
    }

