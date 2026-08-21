"""Gradient-based calibration of simulation parameters.

``calibrate`` is the point-estimate counterpart of
``acousticsim.core.hmc.hmc_sample``: both consume the same
``log_posterior`` callable (built by ``acousticsim.core.hmc.
make_log_posterior`` over the material R_b/d_b, air absorption alpha,
scale s and noise sigma) and the same unconstrained start vector ``z0``;
``calibrate`` maximizes it with Adam (a MAP estimate) where
``hmc_sample`` draws from the posterior.
"""

from __future__ import annotations

import torch


def calibrate(
    log_posterior, z0: torch.Tensor, *,
    steps: int = 400, learning_rate: float = .05,
) -> tuple[torch.Tensor, list[float]]:
    """Maximize ``log_posterior`` from ``z0`` with Adam (MAP estimate).

    Returns ``(z, losses)`` where ``z`` is the unconstrained MAP vector
    (decode it with ``acousticsim.core.hmc.unpack``) and ``losses`` the
    negative-log-posterior history. Interface mirrors ``hmc_sample``,
    which returns ``(chain, acceptance, step)`` for the same inputs.
    """
    z = z0.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=learning_rate)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = -log_posterior(z)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return z.detach(), losses


def calibrate_material(
    initial_logits: torch.Tensor, simulated_factors: torch.Tensor, observed_band_gains: torch.Tensor,
    steps: int = 200, learning_rate: float = 0.05,
) -> tuple[torch.Tensor, list[float]]:
    """Fit cluster material logits to measured band gains.

    simulated_factors is [measurements, clusters, bands], describing fixed
    visibility/geometric factors. Reflection amplitudes are sqrt(specular).
    """
    logits = initial_logits.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    history = []
    for _ in range(steps):
        optimizer.zero_grad()
        probabilities = logits.softmax(-1)
        predicted = torch.einsum("mcb,cb->mb", simulated_factors, probabilities[..., 1].sqrt())
        loss = (torch.log(predicted.abs() + 1e-7) - torch.log(observed_band_gains.abs() + 1e-7)).abs().mean()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return logits.softmax(-1).detach(), history
