"""Bayesian simulation-parameter estimation via HMC on the differentiable
3DGS Soft Hit forward model, with AcoustiX impulse responses as observations.

The AcoustiX ``matched`` runs (analytic meshes, deterministic settings) act
as measured IRs ``y``. The 3DGS path geometry (lengths, reflection orders,
arrival times, soft-hit cover terms) is computed once and frozen; the
per-path band gains are then re-parameterized analytically as

    g_pb(theta) = s * base_pb * rho_b^{k_p} * exp(-alpha * L_p)

where ``base_pb = 1/(4 pi L_p)`` is the ideal specular amplitude on the
frozen 3DGS geometry (the scan-faithful cover factor is excluded to match
AcoustiX's amplitude model), ``rho_b`` the per-band amplitude
reflectivity, ``alpha`` the air absorption and ``s`` a global scale that
absorbs the engines' source-gain conventions. RIR synthesis stays on the
AcoustiX-matched kernels (acoustix-sinc excitation, acoustix fractional
delay), so the whole map ``theta -> RIR`` is differentiable and a
Hamiltonian Monte Carlo sampler (plain torch: leapfrog + dual-averaging
step size + diagonal mass adaptation) explores the posterior

    y ~ Normal(RIR(theta), sigma^2 I)

jointly over rho (6 bands), alpha, s and the noise scale sigma.

Every scene is estimated in two variants: specular-only image sources
(variant A) and additionally the stochastic scattering-ray diffuse paths
(variant B, ``diffuse_enabled=True``). Diffuse paths keep their traced
stochastic factor ``b_pb`` (Lambertian rain, ray solid angle, split
fractions, frozen +-1 signs) with the generation-time reflectivity and air
absorption divided out, so the same ``rho_b^{k_p} exp(-alpha L_p)``
parameterization applies: under a fixed specular:diffuse energy-split
ratio, every reflected-energy factor scales with ``rho_b^2``, hence the
diffuse path amplitude scales with ``rho_b^{k_p}`` exactly.

Because the synthesis pipeline is linear in the per-path band gains and
the geometry is frozen, the whole paths-by-frequency pass is precomputed
into order/band/Chebyshev-node spectra; ``exp(-alpha L_p)`` is the only
non-separable factor and is Chebyshev-interpolated over the frozen length
range, making each posterior-gradient evaluation independent of the path
count (thousands of diffuse paths run as fast as dozens of specular ones).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from .acoustics import delay_response, excitation_spectrum, path_signs
from .acoustix_comparison import ROOM_BUILDERS, _envelope
from .data import SimulationConfig
from .simulator import AcousticSimulator

BANDS = (125., 250., 500., 1000., 2000., 4000.)
TRUE_RHO = math.sqrt(.72)     # amplitude reflectivity used by both engines
TRUE_ALPHA = 1e-4             # 1/m air absorption of the matched runs
ALPHA_REF = 3e-4              # lognormal prior median (deliberately off-truth)
CHEB_NODES = 20               # exp(-alpha L) interpolation nodes over path lengths

PRIOR_SD = {"rho": 1.5, "alpha": 1.5, "scale": 1.0, "sigma": 1.5}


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
        # Ideal specular base amplitude 1/(4 pi L) on the frozen 3DGS
        # geometry. The simulator's scan-faithful cover factor
        # (1 - exp(-sum support)) < 1 is deliberately excluded: AcoustiX has
        # no such term, and keeping it biases the estimated reflectivity
        # upward by ~1/cover per bounce (measured rho -> 0.98).
        base = 1. / (4. * math.pi * self.lengths.clamp_min(1e-9))
        base = base[:, None].expand(-1, bands.numel()).contiguous()
        if self.diffuse_count:
            # Diffuse rows keep the traced stochastic factor (Lambertian
            # rain, ray solid angle, split fractions) with the generation
            # reflectivity/absorption divided out: under a fixed
            # specular:diffuse split ratio every reflected-energy factor
            # scales with rho_b^2, so the amplitude scales with rho_b^{k_p}
            # and the same parameterization as the specular rows applies.
            regen = TRUE_RHO ** self.orders[diffuse, None] * torch.exp(
                -config.air_absorption * self.lengths[diffuse]
            )[:, None]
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
        # Accumulate U[b, k*M+m, f] = sum_p sign_p base_pb l_m(L_p) D_p(f)
        # over paths of order k, chunked so the delay response never holds
        # all paths at once.
        signs = path_signs(paths, config).to(dtype)
        orders = self.orders.long()
        order_count = int(orders.max()) + 1
        spectra = torch.zeros(n_bands, order_count * m, bins, dtype=torch.complex128)
        for start in range(0, self.path_count, 2048):
            stop = min(start + 2048, self.path_count)
            response = delay_response(self.arrivals[start:stop], f, config)
            response = response * signs[start:stop, None].to(response.dtype)
            coeff = self.base[start:stop, :, None] * cardinal[start:stop, None, :]
            for k in orders[start:stop].unique():
                rows = orders[start:stop] == k
                block = coeff[rows].reshape(-1, n_bands * m).T
                update = torch.complex(
                    block @ response[rows].real, block @ response[rows].imag,
                )
                spectra[:, k * m:(k + 1) * m] += update.view(n_bands, m, bins)
        self._order_count = order_count
        self._spectra = spectra
        self._weights = weights.to(torch.complex128)
        self._excitation = excitation_spectrum(
            samples, config, self.lengths.device, dtype,
        )
        self._samples = samples

    def rir(self, rho: torch.Tensor, alpha: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        k = torch.arange(self._order_count, dtype=rho.dtype)
        rho_pow = rho[:, None] ** k[None]                      # [B, K]
        beta = torch.exp(-alpha * self._nodes)                 # [M]
        coeff = (rho_pow[:, :, None] * beta[None, None, :]).reshape(rho.numel(), 1, -1)
        blended = torch.bmm(coeff.to(self._spectra.dtype), self._spectra)
        spectrum = (self._weights * blended.squeeze(1)).sum(0) * scale
        if self._excitation is not None:
            spectrum = spectrum * self._excitation
        return torch.fft.irfft(spectrum, n=self._samples)


def unpack(z: torch.Tensor, scale_ref: float, sigma_ref: float):
    """z (9) -> (rho [6], alpha, scale, sigma) in natural units."""
    rho = torch.sigmoid(z[:6])
    alpha = torch.exp(z[6]) * ALPHA_REF
    scale = torch.exp(z[7]) * scale_ref
    sigma = torch.exp(z[8]) * sigma_ref
    return rho, alpha, scale, sigma


def make_log_posterior(model: ForwardModel, observed: torch.Tensor,
                       scale_ref: float, sigma_ref: float):
    n = observed.numel()

    def log_posterior(z: torch.Tensor) -> torch.Tensor:
        rho, alpha, scale, sigma = unpack(z, scale_ref, sigma_ref)
        prediction = model.rir(rho, alpha, scale)
        residual = observed - prediction
        log_like = -n * torch.log(sigma) - residual.square().sum() / (2 * sigma.square())
        log_prior = (
            -(z[:6].square() / (2 * PRIOR_SD["rho"] ** 2)).sum()
            - z[6].square() / (2 * PRIOR_SD["alpha"] ** 2)
            - z[7].square() / (2 * PRIOR_SD["scale"] ** 2)
            - z[8].square() / (2 * PRIOR_SD["sigma"] ** 2)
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


def _histogram(values: torch.Tensor, bins: int = 30):
    low, high = float(values.min()), float(values.max())
    if high <= low:
        high = low + 1e-9
    counts = torch.histc(values, bins=bins, min=low, max=high)
    edges = torch.linspace(low, high, bins + 1)
    return {
        "edges": [round(float(v), 8) for v in edges],
        "counts": [int(v) for v in counts],
    }


def _param_summary(name, label, values, true_value, trace_points=240):
    sorted_vals = values.sort().values
    def quantile(q):
        return float(sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))])
    thin = max(1, len(values) // trace_points)
    return {
        "name": name, "label": label,
        "trueValue": true_value,
        "mean": float(values.mean()),
        "std": float(values.std()),
        "q05": quantile(.05), "q50": quantile(.5), "q95": quantile(.95),
        "ess": round(effective_sample_size(values), 1),
        "hist": _histogram(values),
        "trace": [round(float(v), 8) for v in values[::thin]],
    }


# Band-wise ground truth for the synthetic self-check scene.
SYNTHETIC_RHO = (0.90, 0.87, 0.85, 0.82, 0.80, 0.78)
SYNTHETIC_NOISE = 0.01


def infer_scene(
    room: dict, *, device="cpu", spacing=.30, seed=7, max_order=3,
    warmup=300, samples=600, leapfrog=24, synthetic=False,
    diffuse=False, diffuse_rays=2048, diffuse_max_bounces=4,
) -> dict:
    torch.manual_seed(seed)
    observed = torch.tensor(room["matched"]["ir"], dtype=torch.float64)
    config = SimulationConfig(
        rir_seconds=len(observed) / 48_000,
        excitation_kernel="acoustix-sinc", fractional_delay="acoustix",
        diffuse_enabled=diffuse, diffuse_rays=diffuse_rays,
        diffuse_max_bounces=diffuse_max_bounces,
    )
    bands = torch.tensor(BANDS)
    builder = ROOM_BUILDERS[room["id"]]
    surface = builder(spacing=spacing, device=device, seed=seed, dtype=torch.float64)
    model = ForwardModel(
        surface, torch.tensor(room["source"], dtype=torch.float64),
        torch.tensor(room["receiver"], dtype=torch.float64),
        config, bands, max_order=max_order,
    )
    rho_truth = [TRUE_RHO] * 6
    if synthetic:
        # Self-check: the observation comes from the forward model itself
        # with band-varying reflectivity plus white sensor noise, so the
        # posterior must recover the exact ground truth.
        rho_truth = list(SYNTHETIC_RHO)
        with torch.no_grad():
            clean = model.rir(
                torch.tensor(SYNTHETIC_RHO, dtype=torch.float64),
                torch.tensor(TRUE_ALPHA), torch.tensor(1.),
            )
        noise_gen = torch.Generator().manual_seed(seed + 1)
        observed = clean + SYNTHETIC_NOISE * float(clean.abs().max()) * torch.randn(
            clean.shape, generator=noise_gen, dtype=torch.float64,
        )

    # Reference scales: least-squares fit at the configured parameter values
    # initializes the global scale; sigma_ref from that fit's residual.
    with torch.no_grad():
        rho0 = torch.full((6,), TRUE_RHO, dtype=torch.float64)
        template = model.rir(rho0, torch.tensor(TRUE_ALPHA), torch.tensor(1.))
        scale_ref = float((observed @ template) / (template @ template).clamp_min(1e-30))
        residual0 = float((observed - scale_ref * template).norm() / observed.norm())
        sigma_ref = float((observed - scale_ref * template).std().clamp_min(1e-12))

    log_posterior = make_log_posterior(model, observed, scale_ref, sigma_ref)
    # MAP initialization: a short Adam ascent keeps the HMC warmup from
    # wandering into pathological regions (e.g. huge air absorption kills
    # every reflection and flattens the likelihood, stalling the chain).
    z0 = torch.zeros(9, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([z0], lr=.05)
    for _ in range(400):
        optimizer.zero_grad()
        loss = -log_posterior(z0)
        loss.backward()
        optimizer.step()
    z0 = z0.detach()
    chain, acceptance, step = hmc_sample(
        log_posterior, z0, warmup=warmup, samples=samples,
        leapfrog=leapfrog, seed=seed,
    )

    natural = {
        "rho": torch.sigmoid(chain[:, :6]),
        "alpha": torch.exp(chain[:, 6]) * ALPHA_REF,
        "scale": torch.exp(chain[:, 7]) * scale_ref,
        "sigma": torch.exp(chain[:, 8]) * sigma_ref,
    }
    params = []
    for band_index, hz in enumerate(BANDS):
        label = f"ρ {hz/1000:g}k Hz" if hz >= 1000 else f"ρ {hz:g} Hz"
        params.append(_param_summary(
            f"rho{band_index}", label,
            natural["rho"][:, band_index], rho_truth[band_index],
        ))
    params.append(_param_summary("alpha", "空気吸収 α (1/m)", natural["alpha"], TRUE_ALPHA))
    params.append(_param_summary("scale", "スケール s", natural["scale"], None))
    params.append(_param_summary("sigma", "ノイズ σ", natural["sigma"], None))

    # Posterior-mean reconstruction for the report.
    with torch.no_grad():
        rho_mean = natural["rho"].mean(0)
        prediction = model.rir(
            rho_mean, natural["alpha"].mean(), natural["scale"].mean(),
        )
        residual_mean = float((observed - prediction).norm() / observed.norm())

    base_id = ("synthetic-" if synthetic else "") + room["id"]
    description = (
        "観測は3DGS順モデル自身（帯域別ρ真値・α=1e-4・s=1）＋ピーク比1%の"
        "ガウス雑音。順モデルが正しいときにHMCが真値を回復することの検証。"
    ) if synthetic else room["description"]
    if diffuse:
        description += (
            f" 変種B: 確率的散乱レイ（{diffuse_rays}本・最大{diffuse_max_bounces}"
            "バウンス、Lambert接続・符号ランダム化）による拡散経路を順モデルに含む。"
        )
        if not synthetic:
            description += (
                "観測のAcoustiX matchedは散乱オフのため、モデル側だけが持つ"
                "拡散尾部がσ・s・ρの実効推定へどう吸収されるかを見る。"
            )
    return {
        "id": base_id + ("-diffuse" if diffuse else ""),
        "baseId": base_id,
        "variant": "diffuse" if diffuse else "specular",
        "label": (("0) 合成自己検証（" + room["label"].split(") ", 1)[-1]
                   + "、真値既知）") if synthetic else room["label"])
                 + ("〔B: ＋拡散反射〕" if diffuse else "〔A: 鏡面のみ〕"),
        "description": description,
        "paths": model.path_count,
        "specularPaths": model.specular_count,
        "diffusePaths": model.diffuse_count,
        "observation": (
            ("3DGS順モデル（拡散反射含む）＋1%雑音（合成）" if diffuse
             else "3DGS順モデル＋1%雑音（合成）") if synthetic
            else "AcoustiX matched（解析メッシュ・決定的条件・散乱なし）"
        ),
        "acceptance": round(acceptance, 3),
        "stepSize": round(step, 6),
        "scaleRef": scale_ref,
        "residualAtConfigured": round(residual0, 4),
        "residualAtPosteriorMean": round(residual_mean, 4),
        "params": params,
        "wave": {
            "observed": _envelope(observed.float(), 48_000),
            "model": _envelope(prediction.float(), 48_000),
        },
    }


def build_report(
    acoustix_json="results/acoustix-room-results.json",
    scene_ids=(
        "synthetic-rectangle", "synthetic-combined-rectangles",
        "synthetic-cylinder-room", "synthetic-baffle-room", "synthetic-sphere",
        "rectangle", "combined-rectangles",
    ),
    device="cpu", spacing=.30, seed=7, max_order=3,
    warmup=300, samples=600, leapfrog=24,
    variants=("specular", "diffuse"), diffuse_rays=2048, diffuse_max_bounces=4,
) -> dict:
    data = json.loads(Path(acoustix_json).read_text(encoding="utf-8"))
    rooms = {room["id"]: room for room in data["rooms"]}
    scenes = []
    synthetic_numbers: dict[str, int] = {}
    for scene_id in scene_ids:
        synthetic = scene_id.startswith("synthetic-")
        room_id = scene_id.removeprefix("synthetic-")
        if room_id not in rooms or room_id not in ROOM_BUILDERS:
            raise ValueError(f"unknown scene id: {scene_id!r}")
        for variant in variants:
            result = infer_scene(
                rooms[room_id], device=device, spacing=spacing, seed=seed,
                max_order=max_order, warmup=warmup, samples=samples,
                leapfrog=leapfrog, synthetic=synthetic,
                diffuse=variant == "diffuse", diffuse_rays=diffuse_rays,
                diffuse_max_bounces=diffuse_max_bounces,
            )
            if synthetic:
                count = synthetic_numbers.setdefault(
                    scene_id, len(synthetic_numbers) + 1,
                )
                result["label"] = result["label"].replace("0)", f"0-{count})", 1)
            scenes.append(result)
            summary = ", ".join(
                f'{p["label"]}={p["mean"]:.3g}±{p["std"]:.2g}'
                for p in result["params"][:1] + result["params"][6:7]
            )
            print(f'[{result["id"]}] 受理率 {result["acceptance"]:.2f}, '
                  f'残差 設定値{result["residualAtConfigured"]:.3f}→'
                  f'事後平均{result["residualAtPosteriorMean"]:.3f}, '
                  f'経路 {result["specularPaths"]}+{result["diffusePaths"]}, '
                  f'{summary}', flush=True)
    return {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "config": {
            "device": device, "seed": seed, "spacingM": spacing,
            "maxOrder": max_order, "bandsHz": list(BANDS),
            "hmc": {
                "warmup": warmup, "samples": samples, "leapfrog": leapfrog,
                "targetAccept": .8, "massAdaptation": "diagonal (warmup 60%)",
                "stepAdaptation": "dual averaging",
            },
            "parameters": (
                "帯域別振幅反射率 ρ_b（6帯域, sigmoid）, 空気吸収 α（lognormal, "
                f"事前中央値 {ALPHA_REF}）, グローバルスケール s, ノイズ σ"
            ),
            "trueValues": {"rho": TRUE_RHO, "alpha": TRUE_ALPHA},
            "kernels": "acoustix-sinc 励振 + acoustix fractional delay（一致合成）",
            "variants": list(variants),
            "diffuse": {
                "rays": diffuse_rays, "maxBounces": diffuse_max_bounces,
                "signRandomization": True, "raySeed": 0,
            },
            "torchVersion": torch.__version__,
        },
        "scenes": scenes,
    }


REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HMCシミュレーションパラメータ推定</title>
<!-- 数式レンダリングのみ MathJax (CDN) を使用: 本レポートに限りユーザー指定の例外 -->
<script>window.MathJax={tex:{inlineMath:[["\\(","\\)"]],displayMath:[["$$","$$"]]},chtml:{displayAlign:"left",displayIndent:"1em"}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2;--amber:#ffbe5c;--pink:#ff7795}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:40px 24px 64px}a{color:var(--cyan)}
h1{font-size:clamp(26px,4.5vw,44px);line-height:1.05;margin:8px 0 12px;letter-spacing:-.04em}
h2{font-size:clamp(18px,2.6vw,26px);margin:48px 0 6px;letter-spacing:-.02em}
.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase;font-size:12px}
.lead,.desc{max-width:900px;color:var(--muted);font-size:15px}
.desc{font-size:13px;margin:0 0 12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:10px 0 12px}
.charts.wide{grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}
.chart-wrap,.table-wrap{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:14px;padding:14px}
.chart-wrap h3{margin:0 0 6px;font-size:12px;color:var(--muted);font-weight:600}
svg{width:100%;height:auto;display:block}
.axis-line{stroke:#547068;stroke-width:1}.gridline{stroke:#1e3832;stroke-width:1}
.tick{fill:#8ca89f;font-size:10px}
table{width:100%;border-collapse:collapse;font:12px ui-monospace,monospace}
th,td{padding:4px 8px;text-align:right;border-bottom:1px solid #1c332d;color:var(--muted)}
th{color:var(--text);font-weight:600}td:first-child,th:first-child{text-align:left}
.legend{display:flex;gap:12px;flex-wrap:wrap;margin:4px 0 6px;font-size:11px;color:var(--muted)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}
.note{color:var(--muted);font-size:13px;max-width:900px;margin-top:20px}
.report-nav{margin:2px 0 0;font-size:13px;color:var(--muted)}.report-nav a{color:var(--cyan)}.report-nav b{color:var(--text);font-weight:600}
.method{background:color-mix(in srgb,var(--panel) 80%,transparent);border:1px solid var(--line);border-radius:16px;padding:8px 22px 18px;margin:26px 0 8px;max-width:980px}
.method h2{margin:14px 0 4px;font-size:20px}
.method h3{margin:18px 0 2px;font-size:14px;color:var(--cyan)}
.method p{color:var(--muted);font-size:13.5px;max-width:920px;margin:6px 0}
.method mjx-container{color:var(--text)}
.method mjx-container[display="true"]{margin:10px 0!important;overflow-x:auto;overflow-y:hidden}
.symbols{margin-top:8px}
.symbols td,.symbols th{text-align:left;font-size:12.5px}
.symbols td:nth-child(3),.symbols th:nth-child(3){text-align:right;white-space:nowrap}
.symbols td.group{color:var(--cyan);font-weight:700;padding-top:12px;border-bottom-color:var(--line)}
</style></head><body><main>
<p class="eyebrow">Surface-Aligned Gaussian Soft Hit</p>
<h1>HMCシミュレーションパラメータ推定</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <b>HMC推定</b></p>
<p class="lead" id="lead"></p>

<section class="method">
<h2>手法の詳細</h2>

<h3>1. 微分可能な順モデル</h3>
<p>3DGS Soft Hit の image-source 法で経路集合 \(\{(L_p,\;k_p,\;\tau_p)\}_{p=1}^{P}\)（経路長・反射次数・到達時刻）を一度だけ計算して凍結する。パラメータ \(\theta=(\boldsymbol\rho,\alpha,s)\) に対する経路・帯域別の振幅ゲインは理想鏡面モデル</p>
$$
g_{p,b}(\theta) \;=\; s\,\frac{\rho_b^{\,k_p}\, e^{-\alpha L_p}}{4\pi L_p}
$$
<p>で解析的に与える（3DGS固有の scan-faithful カバー項 \((1-e^{-S_p})\)（\(S_p\): 経路 \(p\) のソフトヒットが横切る Gaussian 支持の総和）は AcoustiX の振幅モデルに存在しないため除外する）。RIR はAcoustiX一致カーネルで周波数領域合成する:</p>
$$
\hat{y}(t;\theta) \;=\; \mathcal{F}^{-1}\!\Big[\, E(f)\, \sum_{p=1}^{P} \tilde g_p(f;\theta)\, D_p(f) \,\Big](t)
$$
<p>ここで \(\tilde g_p(f;\theta)\) は帯域ゲイン \(g_{p,b}\) の周波数線形補間、\(D_p(f)\) は acoustix fractional delay の遅延応答（観測合成と同じく最先着の直接音のみ整数サンプルへ切り上げ、他は小数部 \(\phi_p\) に対し \(|\cos \pi\phi_p|\) の減衰を伴う）、\(E(f)\) は acoustix-sinc 励振テンプレートのスペクトルである。\(\theta \mapsto \hat y\) はすべてテンソル演算のため、勾配は torch autograd で厳密に評価できる。</p>
<p><b>拡散反射の変種（B: ＋拡散反射）:</b> 各シーンは鏡面のみ（変種A、経路集合 \(\mathcal P_{\mathrm{spec}}\)）と、確率的散乱レイによる拡散経路を加えた変種B（\(\mathcal P = \mathcal P_{\mathrm{spec}} \cup \mathcal P_{\mathrm{diff}}\)）の2通りで推定する。拡散経路 \(p \in \mathcal P_{\mathrm{diff}}\)（最終バウンスで Lambert 接続、反射回数 \(k_p\)）のゲインは、シミュレータが生成時パラメータ \((\mathring\rho,\mathring\alpha)=(\sqrt{0.72},\,10^{-4})\) でトレースした帯域ゲイン \(\hat g_{p,b}\) から確率的幾何係数を凍結して再パラメータ化する:</p>
$$
g_{p,b}(\theta) \;=\; s\, \eta_{p,b}\, \rho_b^{\,k_p}\, e^{-\alpha L_p},
\qquad
\eta_{p,b} \;=\; \hat g_{p,b}\;\mathring\rho^{-k_p}\, e^{\mathring\alpha L_p}
$$
<p>\(\eta_{p,b}\) には Lambert 接続の \(\cos\theta_r/(\pi r_{\mathrm{recv}}^2)\)（\(\theta_r\): 最終バウンス面の法線と受音方向のなす角、\(r_{\mathrm{recv}}\): 最終バウンス点から受音点までの距離）、レイ立体角 \(1/(4\pi N_{\mathrm{ray}})\)、鏡面:拡散の分岐率、凍結された符号 \(\varsigma_p\in\{\pm1\}\)（シード固定の符号ランダム化）が含まれる。仮定は「材料のエネルギー配分比を固定したまま帯域 \(b\) の総反射エネルギー \(R_b\) が \(\rho_b^2\) に比例して変化する」こと、すなわち拡散配分率 \(d_b = R_{\mathrm{diff},b}/R_b\) を固定して \(R_b=\rho_b^2\) とすることで、このとき中間バウンスの振幅係数 \(\sqrt{R_b}=\rho_b\)（\(k_p-1\) 回）と最終拡散接続の振幅係数 \(\sqrt{d_b R_b}=\sqrt{d_b}\,\rho_b\) の積は厳密に \(\sqrt{d_b}\,\rho_b^{k_p}\) となり、定数 \(\sqrt{d_b}\) は \(\eta_{p,b}\) に吸収される。変種Bの合成自己検証では観測も拡散経路込みの順モデルから生成する。AcoustiX観測（散乱オフ）に対する変種Bは、観測に存在しない拡散尾部をモデルが持つ設定であり、その過剰分が \(\sigma\)・\(s\)・\(\rho_b\) の実効推定へどう吸収されるかを変種Aとの比較で見る。</p>

<h3>2. 確率モデル・パラメータ変換・事前分布</h3>
$$
y \;\big|\; \theta,\sigma \;\sim\; \mathcal{N}\!\big(\hat y(\theta),\, \sigma^2 I_N\big),
\qquad
\log \mathrm{p}(y\mid\theta,\sigma) \;=\; -\,N\log\sigma \;-\; \frac{\lVert y-\hat y(\theta)\rVert_2^2}{2\sigma^2} \;+\; \text{const}
$$
<p>制約付きパラメータは非制約変数 \(z\in\mathbb{R}^9\) へ変換してサンプリングする:</p>
$$
\rho_b = \operatorname{logistic}(z_b)\;(b=1..6),\qquad
\alpha = \alpha_{\mathrm{ref}}\, e^{z_7},\qquad
s = s_0\, e^{z_8},\qquad
\sigma = \sigma_0\, e^{z_9}
$$
<p>事前は \(z_b \sim \mathcal N(0, 1.5^2)\)、\(z_7 \sim \mathcal N(0, 1.5^2)\)（\(\alpha_{\mathrm{ref}}=3\times10^{-4}\)、真値 \(10^{-4}\) から意図的にずらした事前中央値）、\(z_8 \sim \mathcal N(0,1^2)\)、\(z_9 \sim \mathcal N(0,1.5^2)\)。基準スケール \(s_0\) は設定値パラメータでの最小二乗フィット \(s_0 = \langle y, \hat y_0\rangle / \lVert \hat y_0\rVert^2\)、\(\sigma_0\) はその残差の標準偏差で初期化する。</p>

<h3>3. Hamiltonian Monte Carlo</h3>
<p>対象は \(\pi(z) \propto \mathrm{p}(y\mid z)\,\mathrm{p}(z)\)（\(\mathrm{p}(\cdot)\): 確率密度。立体で表記し、斜体の経路添字 \(p\) と区別する）。補助運動量 \(r \sim \mathcal N(0, M)\)（\(M\) は対角質量行列）を導入し、ハミルトニアン</p>
$$
H(z, r) \;=\; -\log \pi(z) \;+\; \tfrac{1}{2}\, r^{\top} M^{-1} r
$$
<p>を leapfrog 積分（ステップ幅 \(\varepsilon\)、ステップ数 \(N_{\mathrm{lf}}'\)、積分ステップ添字 \(i\)）で近似的に保存しながら軌道を生成する:</p>
$$
r_{i+\frac12} = r_i + \tfrac{\varepsilon}{2}\nabla_z \log\pi(z_i),\qquad
z_{i+1} = z_i + \varepsilon\, M^{-1} r_{i+\frac12},\qquad
r_{i+1} = r_{i+\frac12} + \tfrac{\varepsilon}{2}\nabla_z \log\pi(z_{i+1})
$$
<p>終端 \((z',r')\) で Metropolis 補正 \(a = \min\{1,\ \exp(H(z,r) - H(z',r'))\}\) により受理判定する。勾配 \(\nabla_z \log\pi\) は上記の順モデル全体（帯域補間・遅延応答・励振・逆FFT）を通じて自動微分で計算される。実装上の頑健化は次の3点:</p>
<p><b>(i) ステップ幅の適応（dual averaging、目標受理率 \(\delta=0.8\)）:</b> warmup 反復 \(u=1,2,\dots\) ごとに</p>
$$
\bar H_u = \Big(1 - \tfrac{1}{u + u_0}\Big)\bar H_{u-1} + \tfrac{\delta - a_u}{u + u_0},\qquad
\log\varepsilon_u = \mu - \tfrac{\sqrt{u}}{\gamma}\,\bar H_u,\qquad
\log\bar\varepsilon_u = u^{-\kappa}\log\varepsilon_u + (1 - u^{-\kappa})\log\bar\varepsilon_{u-1}
$$
<p>（\(a_u\): 反復 \(u\) の受理確率、\(\mu=\log(10\,\varepsilon_0)\)、\(\varepsilon_0=0.05\): 初期ステップ幅、\(\bar H_0=0\)、\(\gamma=0.05,\ u_0=10,\ \kappa=0.75\)）を更新し、warmup終了後は \(\bar\varepsilon\) に固定する。</p>
<p><b>(ii) 対角質量行列の適応:</b> warmup標本の後半窓から \(M = \operatorname{diag}\big(1/\widehat{\operatorname{Var}}(z)\big)\)（\(\widehat{\operatorname{Var}}\): 標本分散）を warmup の50%・85%時点で2回推定する。</p>
<p><b>(iii) 軌道長ジッタとMAP初期化:</b> 反復ごとに \(N_{\mathrm{lf}}' \sim \mathrm{Uniform}\{\lceil N_{\mathrm{lf}}/2\rceil,\dots,N_{\mathrm{lf}}\}\)（\(N_{\mathrm{lf}}\): 設定上限、既定24）として leapfrog の共鳴（U-turn による特定次元の停滞）を回避し、初期値 \(z^{(0)}\) は Adam による MAP 推定（400ステップ）で与えて warmup が病的領域（例: \(\alpha\) 過大で全反射が消え尤度が平坦化）へ迷い込むのを防ぐ。</p>

<h3>4. 数値実装: 凍結スペクトル分解</h3>
<p>合成パイプライン（帯域補間・遅延応答・符号・励振）は帯域ゲイン \(g_{p,b}\) に線形で、経路幾何は凍結されているため、経路数×周波数ビンの総和を事前計算へ移す。\(\theta\) 依存で経路ごとに分離できないのは \(e^{-\alpha L_p}\) のみなので、凍結経路長の範囲 \([L_{\min}, L_{\max}]\) 上のチェビシェフ節点 \(x_1,\dots,x_J\)（\(J=20\)）による多項式補間 \(e^{-\alpha L} \approx \sum_j e^{-\alpha x_j}\, \ell_j(L)\)（\(L\): 経路長の変数、\(\ell_j\): 重心形式のカーディナル関数）で分離する。反射次数 \(k\)・帯域 \(b\)・節点 \(j\) ごとに凍結スペクトル</p>
$$
U_{k,b,j}(f) \;=\; \sum_{p:\,k_p=k} \varsigma_p\, B_{p,b}\, \ell_j(L_p)\, D_p(f)
$$
<p>ここで \(B_{p,b}\) は経路の基底振幅（鏡面経路では \(1/(4\pi L_p)\)、拡散経路では \(\eta_{p,b}\)。鏡面経路の符号は \(\varsigma_p=1\)）である。</p>
<p>を一度だけ集約すれば、以後の各評価は経路数に依存しない縮約</p>
$$
\hat y(t;\theta) \;=\; \mathcal F^{-1}\!\Big[\, E(f)\; s \sum_b W_b(f) \sum_k \rho_b^{\,k} \sum_{j=1}^{J} e^{-\alpha x_j}\; U_{k,b,j}(f) \,\Big](t)
$$
<p>（\(W_b(f)\): 帯域線形補間の重み）で済む。\(e^{-\alpha L}\) は整関数なのでチェビシェフ補間は超幾何収束し、\(J=20\) では想定される \(\alpha\) の全域で相対誤差が解の許容誤差より桁違いに小さい（テストで直接合成との一致を検証）。これにより数千本の拡散経路を含む変種Bでも、勾配1回の評価が鏡面のみと同程度のコストになり、HMCの数万回の勾配評価が現実的になる。</p>

<h3>5. 診断</h3>
<p>有効サンプル数は Geyer の初期正値系列による自己相関和で推定する:</p>
$$
\mathrm{ESS} \;=\; \frac{n}{1 + 2\sum_{q\ge1} \hat\rho_q}
\qquad(n:\ \text{本サンプル数、}\hat\rho_q:\ \text{ラグ}\,q\,\text{の標本自己相関。連続ペア和が正の区間まで加算})
$$
<p>併せて受理率・トレース・事後平均での相対残差 \(\lVert y-\hat y\rVert_2/\lVert y\rVert_2\) を各シーンに掲載する。合成自己検証シーン（0-1〜0-5）は観測を順モデル自身＋1%雑音で生成した統制条件であり、順モデルが正しいときに全パラメータが90%信用区間内で真値を回復することを確認する。AcoustiX観測シーン（1, 2）では残る合成系統差を \(\sigma\) と \(s\) が吸収し、\(\rho_b\) は実効値として推定される。</p>

<h3>6. 記号の定義一覧</h3>
<p>本節までに現れる全記号の定義。記号は全体で一意である。唯一の例外は \(\pi\) で、引数なしは円周率（例: \(4\pi L_p\)）、引数付き \(\pi(z)\) は目標分布を表し、表記で区別できる。確率密度 \(\mathrm{p}(\cdot)\)（立体）と経路添字 \(p\)（斜体）も書体で区別する。</p>
<div class="table-wrap symbols"><table>
<thead><tr><th>記号</th><th>定義</th><th>初出</th></tr></thead>
<tbody>
<tr><td colspan="3" class="group">順モデル</td></tr>
<tr><td>\(p\)</td><td>経路の添字（下付きでのみ使用）</td><td>§1</td></tr>
<tr><td>\(P\)</td><td>凍結された経路の総数</td><td>§1</td></tr>
<tr><td>\(\mathcal P,\ \mathcal P_{\mathrm{spec}},\ \mathcal P_{\mathrm{diff}}\)</td><td>全経路集合と、その鏡面（image-source）・拡散（散乱レイ）部分集合（変種B）</td><td>§1</td></tr>
<tr><td>\(L_p\)</td><td>経路 \(p\) の全長 [m]（全区間の合計）</td><td>§1</td></tr>
<tr><td>\(k_p\)</td><td>経路 \(p\) の反射（バウンス）回数。直接音は \(k_p=0\)</td><td>§1</td></tr>
<tr><td>\(\tau_p\)</td><td>経路 \(p\) の到達時刻 [s]（\(=L_p/c\)、音速 \(c=343\) m/s。最先着の直接音のみ整数サンプルへ切り上げ）</td><td>§1</td></tr>
<tr><td>\(\theta=(\boldsymbol\rho,\alpha,s)\)</td><td>推定対象の物理パラメータの組</td><td>§1</td></tr>
<tr><td>\(b\)</td><td>周波数帯域の添字（\(b=1..6\): 125, 250, 500, 1000, 2000, 4000 Hz）</td><td>§1</td></tr>
<tr><td>\(\rho_b\)</td><td>帯域 \(b\) の反射毎の振幅反射率（\(\boldsymbol\rho=(\rho_1,\dots,\rho_6)\)）</td><td>§1</td></tr>
<tr><td>\(\alpha\)</td><td>空気吸収係数 [1/m]（振幅減衰 \(e^{-\alpha L}\)）</td><td>§1</td></tr>
<tr><td>\(s\)</td><td>グローバルスケール（両エンジンの音源ゲイン規約差を吸収）</td><td>§1</td></tr>
<tr><td>\(g_{p,b}(\theta)\)</td><td>経路 \(p\)・帯域 \(b\) の振幅ゲイン</td><td>§1</td></tr>
<tr><td>\(e\)</td><td>自然対数の底</td><td>§1</td></tr>
<tr><td>\(S_p\)</td><td>経路 \(p\) のソフトヒットが横切る Gaussian 支持の総和（カバー項 \(1-e^{-S_p}\)。本モデルでは除外）</td><td>§1</td></tr>
<tr><td>\(\hat y(t;\theta)\)</td><td>順モデルが合成するRIR（\(t\): 時間 [s]）</td><td>§1</td></tr>
<tr><td>\(\mathcal F^{-1}\)</td><td>逆フーリエ変換（実装は逆FFT）</td><td>§1</td></tr>
<tr><td>\(f\)</td><td>周波数 [Hz]</td><td>§1</td></tr>
<tr><td>\(E(f)\)</td><td>acoustix-sinc 励振テンプレートのスペクトル</td><td>§1</td></tr>
<tr><td>\(\tilde g_p(f;\theta)\)</td><td>帯域ゲイン \(g_{p,b}\) の周波数線形補間</td><td>§1</td></tr>
<tr><td>\(D_p(f)\)</td><td>経路 \(p\) の遅延応答（acoustix fractional delay）</td><td>§1</td></tr>
<tr><td>\(\phi_p\)</td><td>経路 \(p\) の遅延のサンプル小数部（減衰係数 \(|\cos\pi\phi_p|\)）</td><td>§1</td></tr>
<tr><td>\(\hat g_{p,b}\)</td><td>シミュレータが生成時にトレースした拡散経路の帯域ゲイン</td><td>§1</td></tr>
<tr><td>\(\mathring\rho,\ \mathring\alpha\)</td><td>生成時のパラメータ値（\(\sqrt{0.72},\ 10^{-4}\)）</td><td>§1</td></tr>
<tr><td>\(\eta_{p,b}\)</td><td>拡散経路の凍結確率的幾何係数（\(\hat g_{p,b}\,\mathring\rho^{-k_p} e^{\mathring\alpha L_p}\)）</td><td>§1</td></tr>
<tr><td>\(\theta_r\)</td><td>最終バウンス面の法線と受音方向のなす角（Lambert 接続）</td><td>§1</td></tr>
<tr><td>\(r_{\mathrm{recv}}\)</td><td>最終バウンス点から受音点までの距離 [m]</td><td>§1</td></tr>
<tr><td>\(N_{\mathrm{ray}}\)</td><td>散乱レイの本数（既定2048）</td><td>§1</td></tr>
<tr><td>\(\varsigma_p\)</td><td>経路 \(p\) の凍結符号 \(\in\{\pm1\}\)（拡散経路のシード固定符号ランダム化）</td><td>§1</td></tr>
<tr><td>\(R_b,\ R_{\mathrm{diff},b}\)</td><td>帯域 \(b\) の総反射エネルギーと、その拡散成分</td><td>§1</td></tr>
<tr><td>\(d_b\)</td><td>拡散配分率 \(R_{\mathrm{diff},b}/R_b\)（固定と仮定）</td><td>§1</td></tr>
<tr><td colspan="3" class="group">確率モデル・事前分布</td></tr>
<tr><td>\(y\)</td><td>観測インパルス応答（AcoustiX matched、または合成自己検証の順モデル出力＋雑音）</td><td>§2</td></tr>
<tr><td>\(N\)</td><td>観測IRのサンプル数（\(I_N\): \(N\times N\) 単位行列）</td><td>§2</td></tr>
<tr><td>\(\mathcal N(\cdot,\cdot)\)</td><td>正規分布</td><td>§2</td></tr>
<tr><td>\(\mathrm{p}(\cdot)\)</td><td>確率密度関数（立体表記。斜体の経路添字 \(p\) とは別記号）</td><td>§2</td></tr>
<tr><td>\(\sigma\)</td><td>観測ノイズの標準偏差（推定対象）</td><td>§2</td></tr>
<tr><td>\(z\in\mathbb R^9\)</td><td>非制約サンプリング変数（\(z_1..z_6\to\rho_b\)、\(z_7\to\alpha\)、\(z_8\to s\)、\(z_9\to\sigma\)）</td><td>§2</td></tr>
<tr><td>\(\operatorname{logistic}\)</td><td>\(x\mapsto 1/(1+e^{-x})\)</td><td>§2</td></tr>
<tr><td>\(\alpha_{\mathrm{ref}}\)</td><td>\(\alpha\) の lognormal 事前の中央値 \(3\times10^{-4}\)（真値からずらした値）</td><td>§2</td></tr>
<tr><td>\(s_0\)</td><td>基準スケール: 設定値パラメータでの最小二乗フィット \(\langle y,\hat y_0\rangle/\lVert\hat y_0\rVert^2\)</td><td>§2</td></tr>
<tr><td>\(\hat y_0\)</td><td>設定値パラメータ \((\mathring\rho,\mathring\alpha,s{=}1)\) でのモデルRIR</td><td>§2</td></tr>
<tr><td>\(\sigma_0\)</td><td>基準ノイズ: 上記フィット残差の標準偏差</td><td>§2</td></tr>
<tr><td>\(\langle\cdot,\cdot\rangle,\ \lVert\cdot\rVert_2\)</td><td>ユークリッド内積とL2ノルム</td><td>§2</td></tr>
<tr><td colspan="3" class="group">Hamiltonian Monte Carlo</td></tr>
<tr><td>\(\pi\)</td><td>円周率（引数なしのとき）</td><td>§1</td></tr>
<tr><td>\(\pi(z)\)</td><td>目標分布（非正規化事後密度。引数付きのとき）</td><td>§3</td></tr>
<tr><td>\(r\)</td><td>補助運動量ベクトル \(\in\mathbb R^9\)</td><td>§3</td></tr>
<tr><td>\(M\)</td><td>対角質量行列（\(r\sim\mathcal N(0,M)\)）</td><td>§3</td></tr>
<tr><td>\(H(z,r)\)</td><td>ハミルトニアン</td><td>§3</td></tr>
<tr><td>\(\varepsilon\)</td><td>leapfrog ステップ幅（\(\varepsilon_0=0.05\): 初期値、\(\varepsilon_u\): 反復 \(u\) の値、\(\bar\varepsilon_u\): その対数平均）</td><td>§3</td></tr>
<tr><td>\(i\)</td><td>leapfrog 積分ステップの添字</td><td>§3</td></tr>
<tr><td>\(N_{\mathrm{lf}},\ N_{\mathrm{lf}}'\)</td><td>leapfrog ステップ数の設定上限（既定24）と、反復ごとにジッタされた実ステップ数</td><td>§3</td></tr>
<tr><td>\((z',r')\)</td><td>leapfrog 軌道の終端状態</td><td>§3</td></tr>
<tr><td>\(a,\ a_u\)</td><td>Metropolis 受理確率（\(a_u\): warmup 反復 \(u\) での値）</td><td>§3</td></tr>
<tr><td>\(u,\ u_0\)</td><td>warmup 反復番号と dual averaging の安定化オフセット（\(u_0=10\)）</td><td>§3</td></tr>
<tr><td>\(\bar H_u\)</td><td>受理率誤差 \(\delta-a_u\) の移動平均（\(\bar H_0=0\)）</td><td>§3</td></tr>
<tr><td>\(\mu\)</td><td>dual averaging の吸引点 \(\log(10\,\varepsilon_0)\)</td><td>§3</td></tr>
<tr><td>\(\gamma,\ \kappa\)</td><td>dual averaging の減衰係数（\(0.05\)）と平均化指数（\(0.75\)）</td><td>§3</td></tr>
<tr><td>\(\delta\)</td><td>目標受理率 \(0.8\)</td><td>§3</td></tr>
<tr><td>\(\widehat{\operatorname{Var}}(z)\)</td><td>warmup 標本後半窓の成分別標本分散</td><td>§3</td></tr>
<tr><td>\(z^{(0)}\)</td><td>チェーン初期値（Adam による MAP 推定）</td><td>§3</td></tr>
<tr><td colspan="3" class="group">数値実装</td></tr>
<tr><td>\(L\)</td><td>経路長を走る変数 [m]（補間対象 \(e^{-\alpha L}\) の引数）</td><td>§4</td></tr>
<tr><td>\([L_{\min},L_{\max}]\)</td><td>凍結経路長の範囲</td><td>§4</td></tr>
<tr><td>\(j,\ J\)</td><td>チェビシェフ節点の添字と個数（\(J=20\)）</td><td>§4</td></tr>
<tr><td>\(x_j\)</td><td>\([L_{\min},L_{\max}]\) 上のチェビシェフ節点</td><td>§4</td></tr>
<tr><td>\(\ell_j(L)\)</td><td>重心形式のカーディナル関数（節点 \(x_j\) で1、他の節点で0）</td><td>§4</td></tr>
<tr><td>\(k\)</td><td>反射次数を走る総和添字（\(k=0,\dots,\max_p k_p\)）</td><td>§4</td></tr>
<tr><td>\(B_{p,b}\)</td><td>経路 \(p\)・帯域 \(b\) の基底振幅（鏡面: \(1/(4\pi L_p)\)、拡散: \(\eta_{p,b}\)）</td><td>§4</td></tr>
<tr><td>\(U_{k,b,j}(f)\)</td><td>次数 \(k\)・帯域 \(b\)・節点 \(j\) の凍結スペクトル</td><td>§4</td></tr>
<tr><td>\(W_b(f)\)</td><td>帯域線形補間の重み（\(\tilde g_p(f)=\sum_b W_b(f)\,g_{p,b}\)）</td><td>§4</td></tr>
<tr><td colspan="3" class="group">診断</td></tr>
<tr><td>\(\mathrm{ESS}\)</td><td>有効サンプル数（Geyer 初期正値系列）</td><td>§5</td></tr>
<tr><td>\(n\)</td><td>本サンプル数（既定600）</td><td>§5</td></tr>
<tr><td>\(q,\ \hat\rho_q\)</td><td>自己相関のラグと、ラグ \(q\) の標本自己相関</td><td>§5</td></tr>
</tbody></table></div>
</section>

<div id="comparison"></div>
<div id="sections"></div>
<p class="note" id="footNote"></p>
</main>
<script>
"use strict";
const data=__DATA__;
const cfg=data.config;
const COL={obs:"#ffbe5c",model:"#5de2c2",truth:"#ff7795",diffuse:"#c98bff"};
document.getElementById("lead").textContent=
 `AcoustiX（解析メッシュ・一致条件）のインパルス応答を観測 y とし、3DGS Soft Hit の微分可能なRIR合成 y=RIR(θ)+ε を順モデルとして、θ=（${cfg.parameters}）の事後分布を Hamiltonian Monte Carlo（leapfrog ${cfg.hmc.leapfrog}、warmup ${cfg.hmc.warmup}＋本サンプル ${cfg.hmc.samples}、デュアル平均化ステップ・対角質量適応）で推定した。経路幾何（長さ・反射次数・到達時刻・Soft Hitカバー項）は3DGSで一度だけ計算して固定し、勾配は torch autograd がRIR合成（${cfg.kernels}）を通して伝播する。設定値は ρ=√0.72≈0.849・α=1e-4 で、両エンジンの残る系統差（励振カーネル・Fresnel反射の入射角依存）は σ とスケール s が吸収する。各シーンは〔A: 鏡面のみ〕（image-source 経路のみ）と〔B: ＋拡散反射〕（確率的散乱レイ ${cfg.diffuse?cfg.diffuse.rays:0}本・最大${cfg.diffuse?cfg.diffuse.maxBounces:0}バウンスの拡散経路を順モデルに追加、diffuse_enabled=True）の2変種で推定し比較する。`;
document.getElementById("footNote").textContent=
 `事後分布の縦破線は設定値（真値）。ESSはGeyer初期正値系列による有効サンプル数。残差はIR全長の相対L2。ρの帯域差はAcoustiXのFresnel反射（入射角・周波数依存）を角度非依存の帯域反射率で近似した実効値を表す。変種Bの拡散経路は凍結された確率的幾何係数上で ρ_b^k・e^(−αL) を再パラメータ化したもの（手法の詳細 §1・§4 参照）。`;
function svgEl(t,a,x){const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;return e}
function frame(svg,W,H,pad,x0,x1,y0,y1,xfmt){
 svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
 const sx=v=>pad.l+(v-x0)/(x1-x0)*(W-pad.l-pad.r);
 const sy=v=>H-pad.b-(v-y0)/(y1-y0)*(H-pad.t-pad.b);
 svg.append(svgEl("line",{x1:pad.l,y1:H-pad.b,x2:W-pad.r,y2:H-pad.b,class:"axis-line"}));
 for(let i=0;i<=2;i++){const v=x0+(x1-x0)*i/2;svg.append(svgEl("text",{x:sx(v),y:H-pad.b+12,class:"tick","text-anchor":"middle"},(xfmt||(u=>u.toPrecision(3)))(v)))}
 return{sx,sy,add:(t,a,x)=>{const e=svgEl(t,a,x);svg.append(e);return e}};
}
function histChart(el,param){
 const svg=svgEl("svg",{});el.append(svg);
 const e=param.hist.edges,c=param.hist.counts,peak=Math.max(...c,1);
 const f=frame(svg,260,150,{l:6,r:6,t:8,b:20},e[0],e[e.length-1],0,peak*1.05);
 for(let i=0;i<c.length;i++){
  const x=f.sx(e[i]),w=f.sx(e[i+1])-x;
  svg.append(svgEl("rect",{x:x+.3,y:f.sy(c[i]),width:Math.max(.5,w-.6),height:f.sy(0)-f.sy(c[i]),fill:COL.model,opacity:.75}));
 }
 if(param.trueValue!=null&&param.trueValue>=e[0]&&param.trueValue<=e[e.length-1])
  f.add("line",{x1:f.sx(param.trueValue),y1:f.sy(0),x2:f.sx(param.trueValue),y2:f.sy(peak*1.02),stroke:COL.truth,"stroke-width":1.6,"stroke-dasharray":"4 3"});
}
function traceChart(el,param){
 const svg=svgEl("svg",{});el.append(svg);
 const t=param.trace,lo=Math.min(...t),hi=Math.max(...t);
 const f=frame(svg,260,90,{l:6,r:6,t:6,b:14},0,t.length-1,lo,hi===lo?lo+1e-9:hi,v=>"");
 let d="";t.forEach((v,i)=>{d+=(i?"L":"M")+f.sx(i).toFixed(1)+" "+f.sy(v).toFixed(1)});
 f.add("path",{d,fill:"none",stroke:COL.model,"stroke-width":1});
 if(param.trueValue!=null)f.add("line",{x1:f.sx(0),y1:f.sy(param.trueValue),x2:f.sx(t.length-1),y2:f.sy(param.trueValue),stroke:COL.truth,"stroke-width":1,"stroke-dasharray":"4 3"});
}
function waveChart(el,scene){
 const svg=svgEl("svg",{});el.append(svg);
 const f=frame(svg,520,240,{l:10,r:8,t:8,b:20},0,Math.max(...scene.wave.observed.map(p=>p.t)),-1.05,1.05,v=>v.toFixed(0)+" ms");
 for(const[key,color]of[["observed",COL.obs],["model",COL.model]]){
  const env=scene.wave[key];
  let d="";
  env.forEach((p,i)=>{d+=(i?"L":"M")+f.sx(p.t).toFixed(1)+" "+f.sy(p.hi).toFixed(1)});
  for(let i=env.length-1;i>=0;i--)d+="L"+f.sx(env[i].t).toFixed(1)+" "+f.sy(env[i].lo).toFixed(1);
  f.add("path",{d:d+"Z",fill:color,opacity:.4});
 }
}
function bandChart(el,pair){
 const svg=svgEl("svg",{});el.append(svg);
 const series=[["specular",COL.model],["diffuse",COL.diffuse]].filter(([k])=>pair[k]);
 const pts=series.flatMap(([k])=>pair[k].params.slice(0,6).flatMap(p=>[p.mean-p.std,p.mean+p.std,p.trueValue].filter(v=>v!=null)));
 const lo=Math.min(...pts),hi=Math.max(...pts),padY=(hi-lo||.02)*.15;
 const f=frame(svg,300,170,{l:34,r:8,t:10,b:22},-.5,5.5,lo-padY,hi+padY,v=>"");
 const bandNames=["125","250","500","1k","2k","4k"];
 bandNames.forEach((n,i)=>svg.append(svgEl("text",{x:f.sx(i),y:160,class:"tick","text-anchor":"middle"},n)));
 for(let g=0;g<=3;g++){const v=lo-padY+(hi-lo+2*padY)*g/3;
  f.add("line",{x1:f.sx(-.5),y1:f.sy(v),x2:f.sx(5.5),y2:f.sy(v),class:"gridline"});
  f.add("text",{x:30,y:f.sy(v)+3,class:"tick","text-anchor":"end"},v.toFixed(3));}
 const truth=(pair.specular||pair.diffuse).params.slice(0,6).map(p=>p.trueValue);
 if(truth.every(v=>v!=null)){
  let d="";truth.forEach((v,i)=>{d+=(i?"L":"M")+f.sx(i).toFixed(1)+" "+f.sy(v).toFixed(1)});
  f.add("path",{d,fill:"none",stroke:COL.truth,"stroke-width":1.4,"stroke-dasharray":"4 3"});
 }
 for(const[key,color]of series){
  const dx=key==="diffuse"?4:-4;
  const rho=pair[key].params.slice(0,6);
  let d="";rho.forEach((p,i)=>{d+=(i?"L":"M")+(f.sx(i)+dx).toFixed(1)+" "+f.sy(p.mean).toFixed(1)});
  f.add("path",{d,fill:"none",stroke:color,"stroke-width":1.4,opacity:.9});
  rho.forEach((p,i)=>{
   f.add("line",{x1:f.sx(i)+dx,y1:f.sy(p.mean-p.std),x2:f.sx(i)+dx,y2:f.sy(p.mean+p.std),stroke:color,"stroke-width":1.2});
   f.add("circle",{cx:f.sx(i)+dx,cy:f.sy(p.mean),r:2.4,fill:color});
  });
 }
}
(function renderComparison(){
 const groups=new Map();
 for(const s of data.scenes){
  if(!groups.has(s.baseId))groups.set(s.baseId,{});
  groups.get(s.baseId)[s.variant||"specular"]=s;
 }
 const pairs=[...groups.values()].filter(p=>p.specular&&p.diffuse);
 if(!pairs.length)return;
 const holder=document.getElementById("comparison");
 const rhoBar=s=>{const r=s.params.slice(0,6);return{mean:r.reduce((a,p)=>a+p.mean,0)/6,std:r.reduce((a,p)=>a+p.std,0)/6}};
 const get=(s,n)=>s.params.find(p=>p.name===n);
 const rows=pairs.map(p=>{
  const a=rhoBar(p.specular),b=rhoBar(p.diffuse);
  const name=p.specular.label.replace(/〔.*$/,"");
  return`<tr><td>${name}</td>
   <td>${p.specular.paths}</td><td>${p.diffuse.specularPaths}+${p.diffuse.diffusePaths}</td>
   <td>${p.specular.residualAtPosteriorMean}</td><td>${p.diffuse.residualAtPosteriorMean}</td>
   <td>${a.mean.toPrecision(4)}±${a.std.toPrecision(2)}</td><td>${b.mean.toPrecision(4)}±${b.std.toPrecision(2)}</td>
   <td>${(b.mean-a.mean>=0?"+":"")+(b.mean-a.mean).toFixed(4)}</td>
   <td>${get(p.specular,"alpha").mean.toPrecision(3)}</td><td>${get(p.diffuse,"alpha").mean.toPrecision(3)}</td>
   <td>${get(p.specular,"sigma").mean.toPrecision(3)}</td><td>${get(p.diffuse,"sigma").mean.toPrecision(3)}</td></tr>`;
 }).join("");
 holder.innerHTML=`<h2>変種比較: 〔A: 鏡面のみ〕 vs 〔B: ＋拡散反射〕</h2>
 <p class="desc">同一観測（合成シーンは各変種の順モデル自身から生成）に対する2変種の事後推定の要約。ρ̄ は6帯域の事後平均の平均（±は帯域平均SD）。合成シーンでは両変種とも真値回復が期待され、AcoustiX観測シーン（散乱オフ）では変種Bの拡散尾部の過剰分が ρ・s・σ の実効値へ吸収される様子が現れる。</p>
 <div class="table-wrap"><table><thead><tr><th>シーン</th><th>経路数 A</th><th>経路数 B（鏡面+拡散）</th><th>残差 A</th><th>残差 B</th><th>ρ̄ A</th><th>ρ̄ B</th><th>Δρ̄ (B−A)</th><th>α A</th><th>α B</th><th>σ A</th><th>σ B</th></tr></thead><tbody>${rows}</tbody></table></div>
 <div class="legend"><span><i style="background:${COL.model}"></i>A: 鏡面のみ</span><span><i style="background:${COL.diffuse}"></i>B: ＋拡散反射</span><span><i style="background:${COL.truth}"></i>設定値（真値）</span></div>
 <div class="charts" id="bandCharts"></div>`;
 const charts=holder.querySelector("#bandCharts");
 for(const p of pairs){
  const wrap=document.createElement("div");wrap.className="chart-wrap";
  wrap.innerHTML=`<h3>${p.specular.label.replace(/〔.*$/,"")} — 帯域別 ρ 事後平均±SD</h3>`;
  charts.append(wrap);
  bandChart(wrap,p);
 }
})();
const root=document.getElementById("sections");
for(const scene of data.scenes){
 const sec=document.createElement("section");
 const fmtSig=(v,d=4)=>v==null?"—":Number(v).toPrecision(d);
 sec.innerHTML=`<h2>${scene.label}</h2>
 <p class="desc">${scene.description} — 観測: ${scene.observation}、3DGS経路 ${scene.diffusePaths?`${scene.paths}本（鏡面${scene.specularPaths}+拡散${scene.diffusePaths}）`:`${scene.paths}本`}（幾何固定）。HMC受理率 ${scene.acceptance}、ステップ ${scene.stepSize}。相対残差: 設定値 ${scene.residualAtConfigured} → 事後平均 ${scene.residualAtPosteriorMean}。</p>
 <div class="legend"><span><i style="background:${COL.obs}"></i>観測（AcoustiX）</span><span><i style="background:${COL.model}"></i>事後平均で再構成した3DGS RIR / 事後分布</span><span><i style="background:${COL.truth}"></i>設定値（真値）</span></div>
 <div class="charts wide"><div class="chart-wrap"><h3>IR包絡: 観測 vs 事後平均再構成（正規化）</h3></div></div>
 <div class="table-wrap"><table><thead><tr><th>パラメータ</th><th>設定値</th><th>事後平均</th><th>SD</th><th>90%区間</th><th>ESS</th></tr></thead><tbody>${
  scene.params.map(p=>`<tr><td>${p.label}</td><td>${p.trueValue==null?"—":fmtSig(p.trueValue)}</td><td>${fmtSig(p.mean)}</td><td>${fmtSig(p.std,3)}</td><td>[${fmtSig(p.q05)}, ${fmtSig(p.q95)}]</td><td>${p.ess}</td></tr>`).join("")
 }</tbody></table></div>
 <h3 style="margin:18px 0 4px;font-size:14px;color:var(--muted)">事後分布（ヒストグラム）と トレース</h3>
 <div class="charts hists"></div>`;
 root.append(sec);
 waveChart(sec.querySelector(".charts.wide .chart-wrap"),scene);
 const holder=sec.querySelector(".charts.hists");
 for(const p of scene.params){
  const wrap=document.createElement("div");wrap.className="chart-wrap";
  wrap.innerHTML=`<h3>${p.label} — 平均 ${Number(p.mean).toPrecision(4)}</h3>`;
  holder.append(wrap);
  histChart(wrap,p);
  traceChart(wrap,p);
 }
}
</script></body></html>
'''


def write_report(bundle: dict, json_output, html_output):
    json_path, html_path = Path(json_output), Path(html_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    embedded = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    html_path.write_text(REPORT_TEMPLATE.replace("__DATA__", embedded), encoding="utf-8")
    return json_path, html_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustix-json", default="results/acoustix-room-results.json")
    parser.add_argument("--scenes", nargs="+",
                        default=[
                            "synthetic-rectangle", "synthetic-combined-rectangles",
                            "synthetic-cylinder-room", "synthetic-baffle-room",
                            "synthetic-sphere",
                            "rectangle", "combined-rectangles",
                        ])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--spacing", type=float, default=.30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-order", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--leapfrog", type=int, default=24)
    parser.add_argument("--variants", nargs="+", default=["specular", "diffuse"],
                        choices=("specular", "diffuse"),
                        help="推定する順モデル変種（A:鏡面のみ / B:＋拡散反射）")
    parser.add_argument("--diffuse-rays", type=int, default=2048)
    parser.add_argument("--diffuse-max-bounces", type=int, default=4)
    parser.add_argument("--output-json", default="results/hmc-report-results.json")
    parser.add_argument("--output-html", default="viewer/hmc-report.html")
    args = parser.parse_args()
    bundle = build_report(
        args.acoustix_json, tuple(args.scenes), args.device, args.spacing,
        args.seed, args.max_order, args.warmup, args.samples, args.leapfrog,
        tuple(args.variants), args.diffuse_rays, args.diffuse_max_bounces,
    )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
