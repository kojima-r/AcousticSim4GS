"""Broadband (SEVD) MUSIC direction-of-arrival estimation.

``music_spectrum`` computes the wideband MUSIC pseudo-spectrum from a
multi-channel STFT recording and per-direction steering vectors built
from the same receiver transfer function used for the recording.
"""

from __future__ import annotations

import math

import torch

def _stft(signal: torch.Tensor, nfft: int, hop: int) -> torch.Tensor:
    """[C, T] -> [C, frames, bins] complex spectrogram with a Hann window."""
    window = torch.hann_window(nfft, periodic=True, dtype=signal.dtype)
    frames = signal.unfold(-1, nfft, hop)            # [C, frames, nfft]
    return torch.fft.rfft(frames * window, dim=-1)


def music_spectrum(
    recording: torch.Tensor, steering: torch.Tensor, band: torch.Tensor,
    nfft: int, hop: int, n_sources: int = 1,
) -> torch.Tensor:
    """Broadband SEVD-MUSIC spatial spectrum in dB (peak-normalized).

    ``recording`` is [C, T]; ``steering`` is [directions, C, bins] complex on
    the STFT bin grid; ``band`` holds the bin indices summed over. Per bin the
    spatial correlation is eigendecomposed and the MUSIC pseudo-spectrum
    ``(aᴴa)/(aᴴ Eₙ Eₙᴴ a)`` is accumulated over the band.
    """
    spectrogram = _stft(recording, nfft, hop)
    channels = recording.shape[0]
    power = torch.zeros(steering.shape[0], dtype=torch.float64)
    for index in band.tolist():
        snapshot = spectrogram[:, :, index]          # [C, frames]
        correlation = snapshot @ snapshot.conj().T / snapshot.shape[1]
        _, vectors = torch.linalg.eigh(correlation.to(torch.complex128))
        noise_space = vectors[:, :channels - n_sources]
        a = steering[:, :, index].to(torch.complex128)
        numerator = a.abs().square().sum(-1)
        projection = (a.conj() @ noise_space).abs().square().sum(-1)
        power += (numerator / projection.clamp_min(1e-18)).real
    db = 10 * torch.log10(power / power.max())
    return db.to(torch.float32)


def _wrap_degrees(delta: float) -> float:
    return (delta + 180.) % 360. - 180.

