"""Shared inference machinery for the two calibration methods.

Method-neutral pieces used by both ``calibration_grad.calibrate_grad``
(MAP via Adam) and ``calibration_hmc.calibrate_hmc`` (posterior sampling):
the differentiable frozen-geometry ``ForwardModel`` (with a switchable
gain model: the ideal AcoustiX-matched specular amplitude, or the full
simulator's own gains including scan-faithful cover factors), the
unconstrained parameterization (``unpack``/``Parameters``), the log
posterior, and the ``EstimationProblem``/``EstimationResult`` interface
types shared by the two estimators.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .acoustics import delay_response, excitation_spectrum, path_signs
from .simulator import AcousticSimulator

ALPHA_REF = 3e-4              # lognormal prior median for the air absorption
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

    def __init__(self, surface, source, receiver, config, bands, max_order=3,
                 gain_model="ideal"):
        if gain_model not in ("ideal", "simulator"):
            raise ValueError(f"unknown gain_model: {gain_model!r}")
        self.gain_model = gain_model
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
        # Specular base amplitude per gain model:
        # - "ideal": 1/(4 pi L) on the frozen geometry. The simulator's
        #   scan-faithful cover factor (1 - exp(-sum support)) < 1 is
        #   deliberately excluded: AcoustiX has no such term, and keeping it
        #   biases the estimated reflectivity upward by ~1/cover per bounce.
        # - "simulator": the simulator's own traced gains with the
        #   generation material/absorption divided out, so cover factors and
        #   every simulator-specific term are retained and the model
        #   reproduces AcousticSimulator exactly at the generation material
        #   (the full-simulator calibration mode).
        if gain_model == "simulator":
            regen_spec = (
                (self.gen_reflect * (1 - self.gen_share))[None]
                ** (self.orders[:, None] / 2)
                * torch.exp(-config.air_absorption * self.lengths)[:, None]
            )
            base = (paths.band_gains.to(dtype) / regen_spec).contiguous()
        else:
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





@dataclass
class Parameters:
    """Estimated parameters in natural units (shared by both estimators)."""

    reflect: torch.Tensor   # R_b   per-band reflected-energy fraction
    share: torch.Tensor     # d_b   diffuse share of the reflected energy
    alpha: torch.Tensor     # air absorption [1/m]
    scale: torch.Tensor     # global scale s
    sigma: torch.Tensor     # observation noise SD

    @property
    def rho(self) -> torch.Tensor:
        """Effective specular amplitude reflectivity sqrt(R_b (1 - d_b))."""
        return derived_rho(self.reflect, self.share)

    @property
    def material(self) -> torch.Tensor:
        """[B, 4] material energy rows implied by (R_b, d_b)."""
        return material_rows(self.reflect, self.share)


@dataclass
class EstimationProblem:
    """One estimation task, consumed identically by ``calibrate_grad`` and
    ``calibrate_hmc``: the forward model, the observed IR and the reference
    scales that anchor the lognormal transforms of ``scale``/``sigma``."""

    model: ForwardModel
    observed: torch.Tensor
    scale_ref: float
    sigma_ref: float
    template_residual: float | None = None

    @property
    def z_dim(self) -> int:
        return 2 * self.model.bands.numel() + 3

    def unpack(self, z: torch.Tensor) -> Parameters:
        return Parameters(*unpack(z, self.scale_ref, self.sigma_ref))

    def log_posterior(self, z: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "_log_posterior"):
            object.__setattr__(self, "_log_posterior", make_log_posterior(
                self.model, self.observed, self.scale_ref, self.sigma_ref,
            ))
        return self._log_posterior(z)

    def predict(self, parameters: Parameters) -> torch.Tensor:
        return self.model.rir(
            parameters.reflect, parameters.share,
            parameters.alpha, parameters.scale,
        )

    def residual(self, parameters: Parameters) -> float:
        with torch.no_grad():
            prediction = self.predict(parameters)
            return float(
                (self.observed - prediction).norm() / self.observed.norm(),
            )

    @classmethod
    def from_observation(cls, model: ForwardModel, observed: torch.Tensor):
        """Anchor the reference scales with a least-squares fit of the
        generation-material template, as both estimators expect."""
        with torch.no_grad():
            template = model.rir(
                model.gen_reflect, model.gen_share,
                torch.tensor(model.config.air_absorption, dtype=torch.float64),
                torch.tensor(1., dtype=torch.float64),
            )
            scale_ref = float(
                (observed @ template) / (template @ template).clamp_min(1e-30),
            )
            fit = observed - scale_ref * template
            template_residual = float(fit.norm() / observed.norm())
            sigma_ref = float(fit.std().clamp_min(1e-12))
        return cls(model, observed, scale_ref, sigma_ref, template_residual)


@dataclass
class EstimationResult:
    """Common return type of ``calibrate_grad`` and ``calibrate_hmc``.

    ``z`` is the representative unconstrained vector (the MAP point for the
    gradient method, the unconstrained chain mean for HMC) and
    ``parameters`` its decoded natural-unit counterpart (for HMC: the
    natural-space posterior means). ``diagnostics`` holds method-specific
    information (gradient: ``losses``/``finalLoss``; HMC: ``acceptance``/
    ``step``).
    """

    z: torch.Tensor
    parameters: Parameters
    diagnostics: dict = field(default_factory=dict)


@dataclass
class HmcResult(EstimationResult):
    """``calibrate_hmc`` result; adds the unconstrained posterior chain."""

    chain: torch.Tensor | None = None
