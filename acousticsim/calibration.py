from __future__ import annotations

import torch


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
