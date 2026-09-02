"""Bayesian simulation-parameter estimation via HMC on the differentiable
3DGS Soft Hit forward model, with AcoustiX impulse responses as observations.

The AcoustiX ``matched`` runs (analytic meshes, deterministic settings) act
as measured IRs ``y``. The 3DGS path geometry (lengths, reflection orders,
arrival times, soft-hit cover terms) is computed once and frozen; the
per-path band gains are then re-parameterized analytically by the
per-band MATERIAL — reflected-energy fraction R_b and diffuse share d_b —
plus air absorption and a global scale:

    specular path: g_pb = s * base_pb * (R_b (1-d_b))^(k_p/2) * exp(-alpha L_p)
    diffuse path:  g_pb = s * base_pb * R_b^(k_p/2) sqrt(d_b) * exp(-alpha L_p)

where ``base_pb`` is 1/(4 pi L_p) for specular paths (the scan-faithful
cover factor is excluded to match AcoustiX's amplitude model) and the
frozen stochastic trace factor for diffuse paths; the effective specular
amplitude reflectivity rho_b = sqrt(R_b (1-d_b)) is reported as a derived
quantity. ``s`` absorbs the engines' source-gain conventions. RIR synthesis stays on the
AcoustiX-matched kernels (acoustix-sinc excitation, acoustix fractional
delay), so the whole map ``theta -> RIR`` is differentiable and a
Hamiltonian Monte Carlo sampler (plain torch: leapfrog + dual-averaging
step size + diagonal mass adaptation) explores the posterior

    y ~ Normal(RIR(theta), sigma^2 I)

jointly over the material (R_b, d_b; 6 bands each), alpha, s and the
noise scale sigma. The same log posterior is also maximized with Adam
(``acousticsim.core.calibration_grad.calibrate_grad``, a MAP point
estimate) both as
the HMC initialization and as a gradient-calibration baseline that the
report compares against the posterior.

Every scene is estimated in two variants: specular-only image sources
(variant A) and additionally the stochastic scattering-ray diffuse paths
(variant B, ``diffuse_enabled=True``). Diffuse paths keep their traced
stochastic factor ``b_pb`` (Lambertian rain, ray solid angle, frozen
bounce choices, frozen +-1 signs) with the generation-time material and
air absorption divided out, so the ``R_b^(k/2) sqrt(d_b)``
parameterization is exact on the frozen geometry.

Because the synthesis pipeline is linear in the per-path band gains and
the geometry is frozen, the whole paths-by-frequency pass is precomputed
into order/band/Chebyshev-node spectra; ``exp(-alpha L_p)`` is the only
non-separable factor and is Chebyshev-interpolated over the frozen length
range, making each posterior-gradient evaluation independent of the path
count (thousands of diffuse paths run as fast as dozens of specular ones).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import torch

import math

from ..core.calibration_grad import calibrate_grad
from ..core.calibration_hmc import calibrate_hmc, effective_sample_size
from ..core.data import SimulationConfig
from ..core.inference import (
    ALPHA_REF, EstimationProblem, ForwardModel, derived_rho,
)
from ..core.rooms import ROOM_BUILDERS, THIN_PILLAR_ROOM_IDS
from ..util.ir_series import _envelope

# Ground truth of the AcoustiX-matched observations (experiment-side
# constants; the inference machinery itself is truth-agnostic).
TRUE_RHO = math.sqrt(.72)     # effective amplitude reflectivity of both engines
TRUE_REFLECT = .72            # reflected-energy fraction of the matched runs
TRUE_SHARE = 0.               # diffuse share of the matched runs (scattering off)
TRUE_ALPHA = 1e-4             # 1/m air absorption of the matched runs

BANDS = (125., 250., 500., 1000., 2000., 4000.)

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


def _param_summary(name, label, values, true_value, map_value=None,
                   trace_points=240):
    sorted_vals = values.sort().values
    def quantile(q):
        return float(sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))])
    thin = max(1, len(values) // trace_points)
    return {
        "name": name, "label": label,
        "trueValue": true_value,
        "map": None if map_value is None else float(map_value),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "q05": quantile(.05), "q50": quantile(.5), "q95": quantile(.95),
        "ess": round(effective_sample_size(values), 1),
        "hist": _histogram(values),
        "trace": [round(float(v), 8) for v in values[::thin]],
    }


# Band-wise ground truth for the synthetic self-check scene: effective
# specular amplitude rho_b plus a constant diffuse share (the generation
# material's 0.09/0.81); reflect follows as R_b = rho_b^2 / (1 - d).
SYNTHETIC_RHO = (0.90, 0.87, 0.85, 0.82, 0.80, 0.78)
SYNTHETIC_SHARE = 0.09 / 0.81
SYNTHETIC_NOISE = 0.01
CALIBRATION_STEPS = 1000
CALIBRATION_LR = .05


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
    band_count = len(BANDS)
    rho_truth = [TRUE_RHO] * band_count
    share_truth = [TRUE_SHARE] * band_count
    scale_truth = None
    sigma_truth = None
    if synthetic:
        # Self-check: the observation comes from the forward model itself
        # with band-varying material plus white sensor noise, so both the
        # posterior and the gradient calibration must recover the truth.
        rho_truth = list(SYNTHETIC_RHO)
        share_truth = [SYNTHETIC_SHARE] * band_count
        syn_share = torch.full((band_count,), SYNTHETIC_SHARE, dtype=torch.float64)
        syn_reflect = torch.tensor(
            SYNTHETIC_RHO, dtype=torch.float64,
        ).square() / (1 - syn_share)
        with torch.no_grad():
            clean = model.rir(
                syn_reflect, syn_share, torch.tensor(TRUE_ALPHA), torch.tensor(1.),
            )
        # Generation settings shown as the configured truth in the report:
        # scale s = 1 and noise sigma = SYNTHETIC_NOISE * max|clean|.
        scale_truth = 1.
        sigma_truth = SYNTHETIC_NOISE * float(clean.abs().max())
        noise_gen = torch.Generator().manual_seed(seed + 1)
        observed = clean + sigma_truth * torch.randn(
            clean.shape, generator=noise_gen, dtype=torch.float64,
        )

    # Shared estimation problem: reference scales come from the
    # generation-material least-squares fit inside from_observation.
    problem = EstimationProblem.from_observation(model, observed)
    scale_ref, sigma_ref = problem.scale_ref, problem.sigma_ref
    residual0 = problem.template_residual
    # Gradient calibration (MAP): same log posterior maximized with Adam.
    # It doubles as the HMC initialization (keeps the warmup out of
    # pathological regions) and as the point-estimate baseline the report
    # compares against the posterior.
    grad_result = calibrate_grad(
        problem, steps=CALIBRATION_STEPS, learning_rate=CALIBRATION_LR,
    )
    losses = grad_result.diagnostics["losses"]
    cal = grad_result.parameters
    cal_rho, cal_share = cal.rho, cal.share
    cal_alpha, cal_scale, cal_sigma = cal.alpha, cal.scale, cal.sigma
    with torch.no_grad():
        cal_prediction = problem.predict(cal)
    residual_cal = problem.residual(cal)

    hmc_result = calibrate_hmc(
        problem, z0=grad_result.z, warmup=warmup, samples=samples,
        leapfrog=leapfrog, seed=seed,
    )
    chain = hmc_result.chain
    acceptance = hmc_result.diagnostics["acceptance"]
    step = hmc_result.diagnostics["step"]

    reflect_chain = torch.sigmoid(chain[:, :band_count])
    share_chain = torch.sigmoid(chain[:, band_count:2 * band_count])
    natural = {
        "rho": derived_rho(reflect_chain, share_chain),
        "share": share_chain,
        "alpha": torch.exp(chain[:, -3]) * ALPHA_REF,
        "scale": torch.exp(chain[:, -2]) * scale_ref,
        "sigma": torch.exp(chain[:, -1]) * sigma_ref,
    }
    params = []
    for band_index, hz in enumerate(BANDS):
        tag = f"{hz/1000:g}k Hz" if hz >= 1000 else f"{hz:g} Hz"
        params.append(_param_summary(
            f"rho{band_index}", f"ρ {tag}",
            natural["rho"][:, band_index], rho_truth[band_index],
            cal_rho[band_index],
        ))
    for band_index, hz in enumerate(BANDS):
        tag = f"{hz/1000:g}k Hz" if hz >= 1000 else f"{hz:g} Hz"
        params.append(_param_summary(
            f"share{band_index}", f"拡散配分 d {tag}",
            natural["share"][:, band_index], share_truth[band_index],
            cal_share[band_index],
        ))
    params.append(_param_summary(
        "alpha", "空気吸収 α (1/m)", natural["alpha"], TRUE_ALPHA, cal_alpha))
    params.append(_param_summary(
        "scale", "スケール s", natural["scale"], scale_truth, cal_scale))
    params.append(_param_summary(
        "sigma", "ノイズ σ", natural["sigma"], sigma_truth, cal_sigma))

    # Posterior-mean reconstruction for the report.
    with torch.no_grad():
        prediction = model.rir(
            reflect_chain.mean(0), share_chain.mean(0),
            natural["alpha"].mean(), natural["scale"].mean(),
        )
        residual_mean = float((observed - prediction).norm() / observed.norm())

    base_id = ("synthetic-" if synthetic else "") + room["id"]
    description = (
        "観測は3DGS順モデル自身（帯域別の材料真値 R_b・d_b、α=1e-4・s=1）＋ピーク比1%の"
        "ガウス雑音。順モデルが正しいときにHMCと勾配較正が真値を回復することの検証。"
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
        "residualAtCalibration": round(residual_cal, 4),
        "residualAtPosteriorMean": round(residual_mean, 4),
        "calibration": {
            "steps": CALIBRATION_STEPS, "learningRate": CALIBRATION_LR,
            "finalLoss": round(losses[-1], 2),
            "residual": round(residual_cal, 4),
        },
        "params": params,
        "wave": {
            "observed": _envelope(observed.float(), 48_000),
            "model": _envelope(prediction.float(), 48_000),
            "calibrated": _envelope(cal_prediction.float(), 48_000),
        },
    }


def build_report(
    acoustix_json="results/acoustix-room-results.json",
    scene_ids=(
        "synthetic-rectangle", "synthetic-combined-rectangles",
        "synthetic-cylinder-room", "synthetic-baffle-room", "synthetic-sphere",
        "rectangle", "combined-rectangles", "cylinder-room", "baffle-room",
        "sphere",
        *THIN_PILLAR_ROOM_IDS,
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
                f'{p["label"]}={p["mean"]:.3g}±{p["std"]:.2g} (較正{p["map"]:.3g})'
                for p in result["params"][:1] + result["params"][12:13]
            )
            print(f'[{result["id"]}] 受理率 {result["acceptance"]:.2f}, '
                  f'残差 設定値{result["residualAtConfigured"]:.3f}→'
                  f'較正{result["residualAtCalibration"]:.3f}→'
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
                "帯域別材料: 反射エネルギー率 R_b・拡散配分率 d_b（各6帯域, "
                "logistic 変換。導出量 ρ_b=√(R_b(1−d_b))）, 空気吸収 α"
                f"（対数正規事前, 中央値 {ALPHA_REF}）, グローバルスケール s, ノイズ σ"
            ),
            "trueValues": {"rho": TRUE_RHO, "reflect": 0.72, "share": TRUE_SHARE,
                           "alpha": TRUE_ALPHA},
            "calibration": {
                "estimator": "MAP（同一の対数事後を Adam で最大化）",
                "steps": CALIBRATION_STEPS, "learningRate": CALIBRATION_LR,
            },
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

