"""Differentiable frozen-geometry forward model and pure-torch HMC.

``ForwardModel`` freezes the 3DGS path geometry (lengths, orders, arrival
times, signs, delay responses) and precomputes the linear synthesis
pipeline into order/band/Chebyshev-node spectra so each ``rir()`` call is
a small tensor contraction independent of the path count; ``hmc_sample``
is a plain-torch Hamiltonian Monte Carlo sampler (leapfrog +
dual-averaging step size + diagonal mass adaptation + trajectory jitter)
and ``effective_sample_size`` the Geyer initial-positive-sequence ESS.
"""

from __future__ import annotations

import math

import torch

from .acoustics import delay_response, excitation_spectrum, path_signs
from .simulator import AcousticSimulator

TRUE_RHO = math.sqrt(.72)     # effective amplitude reflectivity of both engines
TRUE_REFLECT = .72            # reflected-energy fraction of the matched runs
TRUE_SHARE = 0.               # diffuse share of the matched runs (scattering off)
TRUE_ALPHA = 1e-4             # 1/m air absorption of the matched runs
ALPHA_REF = 3e-4              # lognormal prior median (deliberately off-truth)
CHEB_NODES = 20               # exp(-alpha L) interpolation nodes over path lengths

PRIOR_SD = {"reflect": 1.5, "share": 1.5, "alpha": 1.5, "scale": 1.0, "sigma": 1.5}


def derived_rho(reflect: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    """Effective per-bounce specular amplitude reflectivity rho_b.

    ``reflect`` is the per-band reflected-energy fraction R_b and ``share``
    the diffuse share d_b of that reflected energy; the specular amplitude
    is sqrt(R_b (1 - d_b)).
    """
    return torch.sqrt((reflect * (1 - share)).clamp_min(0))


def material_rows(reflect: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    """[B, 4] material energy rows [absorption, specular, diffuse,
    transmission] implied by (R_b, d_b); transmission is lumped into the
    absorption column."""
    return torch.stack((
        1 - reflect, reflect * (1 - share), reflect * share,
        torch.zeros_like(reflect),
    ), dim=-1)


class ForwardModel:
    """Differentiable theta -> RIR map on frozen 3DGS path geometry.

    The synthesis pipeline of ``paths_to_rir`` (band interpolation, delay
    response, sign policy, excitation) is linear in the per-path band gains
    and the path geometry is frozen, so ``_freeze_synthesis`` precomputes it
    into order/band/Chebyshev-node spectra; each ``rir()`` call is then a
    small tensor contraction independent of the path count. The only
    approximation is the Chebyshev interpolation of ``exp(-alpha L_p)`` over
    the frozen length range (``CHEB_NODES`` nodes, relative error far below
    solver tolerance for any plausible air absorption).
    """

    def __init__(self, surface, source, receiver, config, bands, max_order=3):
        simulator = AcousticSimulator(surface, bands, config)
        paths = simulator.paths(source, receiver, max_order=max_order)
        dtype = torch.float64
        self.config = config
        self.bands = bands.to(dtype)
        self.lengths = paths.lengths.to(dtype)
        self.orders = paths.reflection_orders.to(dtype)
        self.arrivals = paths.arrival_times.to(dtype).clone()
        # AcoustiX's synthesize_ir ceil-rounds the FIRST (direct) arrival to
        # an integer sample, exempting it from the |cos(pi*frac)| fractional
        # attenuation; replicate that so the direct amplitude is comparable.
        direct = int(torch.argmin(self.arrivals))
        self.arrivals[direct] = math.ceil(
            float(self.arrivals[direct]) * config.sample_rate
        ) / config.sample_rate
        diffuse = paths.diffuse_mask()
        self.diffuse_count = int(diffuse.sum())
        self.path_count = len(paths)
        self.specular_count = self.path_count - self.diffuse_count
        # Generation-time material of the frozen trace, reduced to the
        # (reflected energy R_b, diffuse share d_b) parameterization; the
        # tiny transmission column is lumped into absorption, matching the
        # simulator's continuation energy (specular + diffuse).
        rows = surface.material.to(dtype).mean(0)              # [B, 4]
        self.gen_reflect = rows[:, 1] + rows[:, 2]
        self.gen_share = rows[:, 2] / self.gen_reflect.clamp_min(1e-12)
        # Ideal specular base amplitude 1/(4 pi L) on the frozen 3DGS
        # geometry. The simulator's scan-faithful cover factor
        # (1 - exp(-sum support)) < 1 is deliberately excluded: AcoustiX has
        # no such term, and keeping it biases the estimated reflectivity
        # upward by ~1/cover per bounce (measured rho -> 0.98).
        base = 1. / (4. * math.pi * self.lengths.clamp_min(1e-9))
        base = base[:, None].expand(-1, bands.numel()).contiguous()
        if self.diffuse_count:
            # Diffuse rows keep the traced stochastic factor (Lambertian
            # rain, ray solid angle, frozen bounce choices) with the
            # generation material and absorption divided out. A k-bounce
            # diffuse path carries energy R^(k-1) (intermediate bounces)
            # times R d (final Lambert connection), so its amplitude is
            # R^(k/2) sqrt(d) times the pure geometry factor.
            regen = (
                self.gen_reflect[None] ** (self.orders[diffuse, None] / 2)
                * self.gen_share.sqrt()[None]
                * torch.exp(-config.air_absorption * self.lengths[diffuse])[:, None]
            )
            base[diffuse] = paths.band_gains.to(dtype)[diffuse] / regen
        self.base = base
        self.frozen_paths = paths
        self._freeze_synthesis(paths)

    def _freeze_synthesis(self, paths) -> None:
        config = self.config
        dtype = torch.float64
        samples = int(round(config.sample_rate * config.rir_seconds))
        bins = samples // 2 + 1
        f = torch.linspace(0, config.sample_rate / 2, bins, dtype=dtype)
        # Band interpolation weights, identical to acoustics._band_spectrum.
        idx = torch.searchsorted(self.bands, f).clamp(1, self.bands.numel() - 1)
        lo, hi = idx - 1, idx
        ratio = (f - self.bands[lo]) / (self.bands[hi] - self.bands[lo])
        n_bands = self.bands.numel()
        weights = torch.zeros(n_bands, bins, dtype=dtype)
        cols = torch.arange(bins)
        weights[lo, cols] = weights[lo, cols] + (1 - ratio)
        weights[hi, cols] = weights[hi, cols] + ratio
        # Chebyshev nodes over the frozen length range; barycentric cardinal
        # functions evaluated at every path length.
        m = CHEB_NODES
        j = torch.arange(m, dtype=dtype)
        angles = math.pi * (2 * j + 1) / (2 * m)
        low = float(self.lengths.min())
        high = max(float(self.lengths.max()), low + 1e-3)
        self._nodes = low + (high - low) * (torch.cos(angles) + 1) / 2
        bary = torch.where(j.long() % 2 == 0, 1., -1.) * torch.sin(angles)
        diff = self.lengths[:, None] - self._nodes[None]
        near = diff.abs() < 1e-9
        cardinal = bary[None] / torch.where(near, torch.ones_like(diff), diff)
        cardinal = torch.where(near.any(-1, keepdim=True), near.to(dtype), cardinal)
        cardinal = cardinal / cardinal.sum(-1, keepdim=True)
        # Accumulate U[b, (type*K + k)*M + m, f] =
        #   sum_p sign_p base_pb l_m(L_p) D_p(f)
        # over paths of order k, split by path type (specular vs diffuse)
        # because the two carry different material coefficients; chunked so
        # the delay response never holds all paths at once.
        signs = path_signs(paths, config).to(dtype)
        orders = self.orders.long()
        diffuse = paths.diffuse_mask()
        order_count = int(orders.max()) + 1
        spectra = torch.zeros(
            n_bands, 2 * order_count * m, bins, dtype=torch.complex128,
        )
        for start in range(0, self.path_count, 2048):
            stop = min(start + 2048, self.path_count)
            response = delay_response(self.arrivals[start:stop], f, config)
            response = response * signs[start:stop, None].to(response.dtype)
            coeff = self.base[start:stop, :, None] * cardinal[start:stop, None, :]
            chunk_type = diffuse[start:stop].long()
            slot = chunk_type * order_count + orders[start:stop]
            for s in slot.unique():
                rows = slot == s
                block = coeff[rows].reshape(-1, n_bands * m).T
                update = torch.complex(
                    block @ response[rows].real, block @ response[rows].imag,
                )
                spectra[:, s * m:(s + 1) * m] += update.view(n_bands, m, bins)
        self._order_count = order_count
        self._spectra = spectra
        self._weights = weights.to(torch.complex128)
        self._excitation = excitation_spectrum(
            samples, config, self.lengths.device, dtype,
        )
        self._samples = samples

    def rir(
        self, reflect: torch.Tensor, share: torch.Tensor,
        alpha: torch.Tensor, scale: torch.Tensor,
    ) -> torch.Tensor:
        """RIR for the material (R_b, d_b), air absorption and scale.

        Per band, a k-bounce specular path carries amplitude
        (R_b (1 - d_b))^(k/2) and a k-bounce diffuse path R_b^(k/2)
        sqrt(d_b), both times exp(-alpha L) resolved through the frozen
        Chebyshev spectra.
        """
        k = torch.arange(self._order_count, dtype=reflect.dtype)
        spec = (reflect * (1 - share)).clamp_min(1e-12)[:, None] ** (k[None] / 2)
        diff = reflect.clamp_min(1e-12)[:, None] ** (k[None] / 2) \
            * share.clamp_min(0).sqrt()[:, None]
        coef = torch.cat((spec, diff), dim=1)                  # [B, 2K]
        beta = torch.exp(-alpha * self._nodes)                 # [M]
        coeff = (coef[:, :, None] * beta[None, None, :]).reshape(reflect.numel(), 1, -1)
        blended = torch.bmm(coeff.to(self._spectra.dtype), self._spectra)
        spectrum = (self._weights * blended.squeeze(1)).sum(0) * scale
        if self._excitation is not None:
            spectrum = spectrum * self._excitation
        return torch.fft.irfft(spectrum, n=self._samples)


def unpack(z: torch.Tensor, scale_ref: float, sigma_ref: float):
    """z (2B+3) -> (reflect [B], share [B], alpha, scale, sigma).

    ``reflect`` (R_b) is the per-band reflected-energy fraction, ``share``
    (d_b) the diffuse share of that reflected energy — together the
    estimated material rows (see ``material_rows``); ``alpha``/``scale``/
    ``sigma`` are lognormal around their reference values.
    """
    bands = (z.numel() - 3) // 2
    reflect = torch.sigmoid(z[:bands])
    share = torch.sigmoid(z[bands:2 * bands])
    alpha = torch.exp(z[-3]) * ALPHA_REF
    scale = torch.exp(z[-2]) * scale_ref
    sigma = torch.exp(z[-1]) * sigma_ref
    return reflect, share, alpha, scale, sigma


def make_log_posterior(model: ForwardModel, observed: torch.Tensor,
                       scale_ref: float, sigma_ref: float):
    """Log posterior over z (2B+3); shared by ``hmc_sample`` (posterior
    sampling) and ``acousticsim.core.calibration.calibrate`` (MAP)."""
    n = observed.numel()
    bands = model.bands.numel()

    def log_posterior(z: torch.Tensor) -> torch.Tensor:
        reflect, share, alpha, scale, sigma = unpack(z, scale_ref, sigma_ref)
        prediction = model.rir(reflect, share, alpha, scale)
        residual = observed - prediction
        log_like = -n * torch.log(sigma) - residual.square().sum() / (2 * sigma.square())
        log_prior = (
            -(z[:bands].square() / (2 * PRIOR_SD["reflect"] ** 2)).sum()
            - (z[bands:2 * bands].square() / (2 * PRIOR_SD["share"] ** 2)).sum()
            - z[-3].square() / (2 * PRIOR_SD["alpha"] ** 2)
            - z[-2].square() / (2 * PRIOR_SD["scale"] ** 2)
            - z[-1].square() / (2 * PRIOR_SD["sigma"] ** 2)
        )
        return log_like + log_prior
    return log_posterior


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

