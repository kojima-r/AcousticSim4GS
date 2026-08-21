"""Surface-aligned Gaussian acoustic simulation.

Package layout:
- ``acousticsim.core`` — simulation core (re-exported here so
  ``import acousticsim`` keeps working as the public API)
- ``acousticsim.benchmark`` — comparison experiments / benchmarks
- ``acousticsim.report`` — report and viewer-data generation
- ``acousticsim.util`` — miscellaneous helpers
"""

from .core import (
    AcousticPaths,
    AcousticSimulator,
    GaussianIndex,
    GaussianSurface,
    ReceiverTransferFunction,
    SimulationConfig,
    SoftHit,
    SpzCloud,
    SpzFormatError,
    delay_response,
    fractional_delay_taps,
    load_spz,
    load_spz_surface,
    make_receiver,
    path_signs,
    receiver_rir,
    soft_hit,
)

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
