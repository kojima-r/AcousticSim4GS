"""HMC calibration: posterior sampling counterpart of ``calibration_grad``.

``calibrate_hmc`` consumes the same ``EstimationProblem`` (and optional
start vector ``z0``) as ``calibration_grad.calibrate_grad`` and returns the
same ``EstimationResult`` shape (an ``HmcResult`` adding the posterior
chain). The low-level ``hmc_sample`` (plain-torch leapfrog +
dual-averaging step size + diagonal mass adaptation + trajectory jitter)
and the Geyer ``effective_sample_size`` remain available for direct use on
an arbitrary log density.
"""

from __future__ import annotations

import math

import torch

from .inference import ALPHA_REF, EstimationProblem, HmcResult, Parameters

def hmc_sample(
    log_posterior, z0: torch.Tensor, *,
    warmup: int = 300, samples: int = 600, leapfrog: int = 24,
    seed: int = 7, target_accept: float = .8, initial_step: float = .05,
):
    """Plain-torch HMC: leapfrog + dual-averaging step size (warmup) and a
    diagonal mass matrix estimated from the late warmup draws."""
    generator = torch.Generator().manual_seed(seed)

    def logp_grad(z):
        z = z.detach().requires_grad_(True)
        value = log_posterior(z)
        grad, = torch.autograd.grad(value, z)
        return value.detach(), grad.detach()

    z = z0.clone().double()
    logp, grad = logp_grad(z)
    step = initial_step
    mu = math.log(10 * initial_step)
    log_step_avg, h_avg = math.log(initial_step), 0.
    gamma, t0, kappa = .05, 10., .75
    mass = torch.ones_like(z)                     # diag(M): p ~ N(0, M)
    mass_updates = {int(warmup * .5), int(warmup * .85)}
    warm_draws = []
    chain, accept_count = [], 0

    for iteration in range(warmup + samples):
        momentum = torch.randn(z.shape, generator=generator, dtype=z.dtype) * mass.sqrt()
        # Jitter the trajectory length to break leapfrog resonances.
        steps_now = leapfrog - int(torch.randint(
            0, max(1, leapfrog // 2), (1,), generator=generator,
        ))
        z_new, grad_new = z.clone(), grad.clone()
        p = momentum.clone()
        p = p + .5 * step * grad_new
        for lf in range(steps_now):
            z_new = z_new + step * p / mass
            logp_new, grad_new = logp_grad(z_new)
            if lf < steps_now - 1:
                p = p + step * grad_new
        p = p + .5 * step * grad_new
        energy_old = -logp + .5 * (momentum.square() / mass).sum()
        energy_new = -logp_new + .5 * (p.square() / mass).sum()
        log_accept = float(energy_old - energy_new)
        accept_prob = min(1., math.exp(min(0., log_accept))) \
            if math.isfinite(log_accept) else 0.
        if float(torch.rand((), generator=generator)) < accept_prob:
            z, logp, grad = z_new, logp_new, grad_new
            if iteration >= warmup:
                accept_count += 1
        elif iteration >= warmup:
            pass
        if iteration < warmup:
            # Dual averaging toward the target acceptance rate.
            count = iteration + 1
            h_avg = (1 - 1 / (count + t0)) * h_avg \
                + (target_accept - accept_prob) / (count + t0)
            log_step = mu - math.sqrt(count) / gamma * h_avg
            eta = count ** -kappa
            log_step_avg = eta * log_step + (1 - eta) * log_step_avg
            step = math.exp(log_step)
            warm_draws.append(z.clone())
            if iteration + 1 in mass_updates and len(warm_draws) > 20:
                draws = torch.stack(warm_draws[len(warm_draws) // 2:])
                variance = draws.var(0).clamp_min(1e-6)
                mass = 1. / variance
            if iteration + 1 == warmup:
                step = math.exp(log_step_avg)
        else:
            chain.append(z.clone())
    chain = torch.stack(chain)
    acceptance = accept_count / max(1, samples)
    return chain, acceptance, step


def effective_sample_size(series: torch.Tensor) -> float:
    """Geyer initial-positive-sequence ESS for one parameter series."""
    x = series - series.mean()
    n = x.numel()
    fft_len = 2 * n
    spectrum = torch.fft.rfft(x, n=fft_len)
    autocov = torch.fft.irfft(spectrum * spectrum.conj(), n=fft_len)[:n].real
    autocov = autocov / autocov[0].clamp_min(1e-30)
    total = 0.
    lag = 1
    while lag + 1 < n:
        pair = float(autocov[lag] + autocov[lag + 1])
        if pair < 0:
            break
        total += pair
        lag += 2
    return float(n / max(1., 1. + 2. * total))


def calibrate_hmc(
    problem: EstimationProblem, *, z0: torch.Tensor | None = None,
    warmup: int = 300, samples: int = 600, leapfrog: int = 24,
    seed: int = 7, target_accept: float = .8, initial_step: float = .05,
) -> HmcResult:
    """Sample the posterior of ``problem`` with HMC.

    Interface mirror of ``calibration_grad.calibrate_grad``: same problem
    and ``z0`` in, an ``EstimationResult`` out. ``parameters`` holds the
    natural-space posterior means; per-parameter spreads/ESS can be
    computed from ``result.chain`` (decode columns with
    ``problem.unpack``-style transforms).
    """
    if z0 is None:
        z0 = torch.zeros(problem.z_dim, dtype=torch.float64)
    chain, acceptance, step = hmc_sample(
        problem.log_posterior, z0, warmup=warmup, samples=samples,
        leapfrog=leapfrog, seed=seed, target_accept=target_accept,
        initial_step=initial_step,
    )
    bands = problem.model.bands.numel()
    naturals = Parameters(
        reflect=torch.sigmoid(chain[:, :bands]).mean(0),
        share=torch.sigmoid(chain[:, bands:2 * bands]).mean(0),
        alpha=(torch.exp(chain[:, -3]) * ALPHA_REF).mean(),
        scale=(torch.exp(chain[:, -2]) * problem.scale_ref).mean(),
        sigma=(torch.exp(chain[:, -1]) * problem.sigma_ref).mean(),
    )
    return HmcResult(
        z=chain.mean(0), parameters=naturals,
        diagnostics={"acceptance": acceptance, "step": step},
        chain=chain,
    )
