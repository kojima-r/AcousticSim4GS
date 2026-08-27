"""Gradient calibration (MAP): point-estimate counterpart of
``calibration_hmc``.

``calibrate_grad`` consumes the same ``EstimationProblem`` (and optional
start vector ``z0``) as ``calibration_hmc.calibrate_hmc`` and returns the
same ``EstimationResult`` shape: it maximizes the identical log posterior
with Adam, yielding a MAP point estimate without uncertainty. Switching
between the AcoustiX-matched ideal gain model and the full simulator's own
gains is done when building the ``ForwardModel``
(``gain_model="ideal" | "simulator"``); both estimators support both.
"""

from __future__ import annotations

import torch

from .inference import EstimationProblem, EstimationResult


def calibrate_grad(
    problem: EstimationProblem, *, z0: torch.Tensor | None = None,
    steps: int = 1000, learning_rate: float = .05,
) -> EstimationResult:
    """Maximize the log posterior of ``problem`` with Adam (MAP estimate).

    Interface mirror of ``calibration_hmc.calibrate_hmc``: same problem and
    ``z0`` in, an ``EstimationResult`` out (``z`` is the MAP vector,
    ``parameters`` its natural-unit decode, ``diagnostics`` the
    negative-log-posterior history).
    """
    if z0 is None:
        z0 = torch.zeros(problem.z_dim, dtype=torch.float64)
    z = z0.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=learning_rate)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = -problem.log_posterior(z)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    z = z.detach()
    return EstimationResult(
        z=z, parameters=problem.unpack(z),
        diagnostics={"losses": losses, "finalLoss": losses[-1]},
    )
