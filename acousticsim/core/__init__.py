"""Simulation core: data structures, Soft Hit geometry, image sources,
RIR synthesis, receivers, scenes, SPZ input, calibration, and meshing."""

from .acoustics import (
    delay_response, fractional_delay_taps, path_signs, receiver_rir,
)
from .data import AcousticPaths, GaussianSurface, SimulationConfig, SoftHit
from .geometry import GaussianIndex, soft_hit
from .receivers import ReceiverTransferFunction, make_receiver
from .simulator import AcousticSimulator
from .spz import SpzCloud, SpzFormatError, load_spz, load_spz_surface

__all__ = [
    "AcousticPaths",
    "AcousticSimulator",
    "GaussianIndex",
    "GaussianSurface",
    "ReceiverTransferFunction",
    "SimulationConfig",
    "SoftHit",
    "SpzCloud",
    "SpzFormatError",
    "delay_response",
    "fractional_delay_taps",
    "load_spz",
    "load_spz_surface",
    "make_receiver",
    "path_signs",
    "receiver_rir",
    "soft_hit",
]
