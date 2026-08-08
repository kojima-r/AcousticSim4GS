from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import torch

Tensor = torch.Tensor


@dataclass
class SimulationConfig:
    sample_rate: int = 48_000
    rir_seconds: float = 0.5
    speed_of_sound: float = 343.0
    support_sigma: float = 3.0
    depth_sigma_min: float = 0.02
    depth_sigma_scale: float = 0.5
    normal_sigma_degrees: float = 25.0
    cluster_cross_weight: float = 0.0
    min_hit_confidence: float = 1e-5
    air_absorption: float = 1e-4
    boundary_mode: str = "scan-faithful"
    seed_count: int = 4
    eps: float = 1e-8
    # Occlusion tests ignore blockers closer to a surface endpoint than this
    # many local splat sigmas: on convex bodies (thin pillars, spheres) the
    # neighbouring splats' tangent-plane support otherwise self-occludes
    # every connection leaving the surface. 0 disables the clip.
    self_occlusion_clip_sigma: float = 3.0
    # Stochastic diffuse scattering rays (traced in addition to image sources).
    diffuse_enabled: bool = False
    diffuse_rays: int = 2048
    diffuse_max_bounces: int = 4
    diffuse_energy_floor: float = 1e-12
    diffuse_ray_seed: int = 0
    # Fractional-delay filter used when synthesizing RIR kernels.
    # "windowed-sinc" (default) matches AcoustiX's sinc interpolation;
    # "ideal" is the exact spectral phase, "linear"/"lagrange" are cheaper.
    fractional_delay: str = "windowed-sinc"
    lagrange_order: int = 5
    sinc_taps: int = 81
    # Excitation kernel convolved into the RIR. "none" keeps broadband
    # band-interpolated pulses; "acoustix-sinc" applies AcoustiX's wide
    # low-frequency sinc template (ir_kernel(frequency, decay)).
    excitation_kernel: str = "none"
    excitation_frequency: float = 40.0
    excitation_decay: float = 0.25
    # Specular reflection amplitude model. "energy" (default) uses the
    # positive amplitude sqrt(E_spec); "signed" flips the sign on every
    # reflection ((-sqrt(E_spec))^order), matching AcoustiX's effective
    # per-bounce field inversion.
    reflection_model: str = "energy"
    # Phase (sign) randomization at RIR rendering time. Direct sound and
    # specular orders below `sign_random_min_order` always keep their sign.
    high_order_sign_randomization: bool = False
    sign_random_min_order: int = 4
    diffuse_sign_randomization: bool = True
    sign_seed: int = 0

    @classmethod
    def from_file(cls, path: str | Path) -> "SimulationConfig":
        """Load overrides from a JSON file holding a subset of the fields."""
        data = json.loads(Path(path).read_text())
        valid = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - valid)
        if unknown:
            raise ValueError(f"unknown SimulationConfig fields: {unknown}")
        return cls(**data)


@dataclass
class GaussianSurface:
    centers: Tensor
    basis: Tensor
    variances: Tensor
    normals: Tensor
    confidence: Tensor
    material: Tensor
    cluster: Tensor
    roughness: Optional[Tensor] = None
    dynamic: Optional[Tensor] = None

    def __post_init__(self) -> None:
        n = self.centers.shape[0]
        expected = {
            "basis": (n, 3, 2),
            "variances": (n, 2),
            "normals": (n, 3),
            "confidence": (n,),
            "cluster": (n,),
        }
        if self.centers.shape != (n, 3):
            raise ValueError("centers must have shape [N,3]")
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if self.material.ndim != 3 or self.material.shape[:1] != (n,) or self.material.shape[-1] != 4:
            raise ValueError("material must have shape [N,bands,4]")
        if not torch.isfinite(self.centers).all():
            raise ValueError("surface contains non-finite coordinates")
        self.normals = torch.nn.functional.normalize(self.normals, dim=-1)
        self.variances = self.variances.clamp_min(torch.finfo(self.centers.dtype).eps)
        self.confidence = self.confidence.clamp(0, 1)
        # Accept probabilities or unconstrained logits while preserving energy.
        sums = self.material.sum(-1, keepdim=True)
        valid_prob = bool(((self.material >= 0).all() & (sums > 0).all()).item())
        self.material = self.material / sums.clamp_min(1e-8) if valid_prob else self.material.softmax(-1)
        if self.roughness is None:
            self.roughness = torch.zeros(n, device=self.centers.device, dtype=self.centers.dtype)
        if self.dynamic is None:
            self.dynamic = torch.zeros(n, device=self.centers.device, dtype=torch.bool)

    @property
    def device(self) -> torch.device:
        return self.centers.device

    @property
    def bands(self) -> int:
        return self.material.shape[1]

    def transformed(self, rotation: Tensor, translation: Tensor, mask: Optional[Tensor] = None) -> "GaussianSurface":
        mask = self.dynamic if mask is None else mask
        centers, basis, normals = self.centers.clone(), self.basis.clone(), self.normals.clone()
        centers[mask] = centers[mask] @ rotation.T + translation
        basis[mask] = torch.einsum("ij,njk->nik", rotation, basis[mask])
        normals[mask] = normals[mask] @ rotation.T
        return GaussianSurface(
            centers, basis, self.variances.clone(), normals, self.confidence.clone(),
            self.material.clone(), self.cluster.clone(), self.roughness.clone(), self.dynamic.clone()
        )

    @classmethod
    def from_covariances(
        cls, centers: Tensor, covariance: Tensor, material: Tensor, cluster: Tensor,
        opacity_logits: Optional[Tensor] = None, depth_uncertainty: Optional[Tensor] = None,
    ) -> "GaussianSurface":
        values, vectors = torch.linalg.eigh(covariance)
        order = torch.argsort(values, dim=-1, descending=True)
        values = torch.gather(values, 1, order)
        vectors = torch.gather(vectors, 2, order[:, None, :].expand(-1, 3, -1))
        normals, basis = vectors[:, :, 2], vectors[:, :, :2]
        planarity = 1 - values[:, 2] / values[:, 1].clamp_min(1e-8)
        opacity_logits = torch.ones_like(planarity) if opacity_logits is None else opacity_logits
        depth_uncertainty = torch.zeros_like(planarity) if depth_uncertainty is None else depth_uncertainty
        confidence = torch.sigmoid(opacity_logits + 2 * planarity - depth_uncertainty)
        return cls(centers, basis, values[:, :2], normals, confidence, material, cluster)


@dataclass
class SoftHit:
    valid: Tensor
    distance: Tensor
    position: Tensor
    normal: Tensor
    material: Tensor
    confidence: Tensor
    roughness: Tensor
    cluster: Tensor
    weights: Tensor
    # Seed-splat scale sqrt(mean variance) [R]; sizes the local support for
    # self-intersection clipping in occlusion tests.
    local_sigma: Optional[Tensor] = None


@dataclass
class AcousticPaths:
    lengths: Tensor
    arrival_times: Tensor
    directions: Tensor
    band_gains: Tensor
    reflection_orders: Tensor
    cluster_history: Tensor
    vertices: Optional[Tensor] = None
    diffuse: Optional[Tensor] = None

    def __len__(self) -> int:
        return self.lengths.numel()

    def diffuse_mask(self) -> Tensor:
        if self.diffuse is not None:
            return self.diffuse
        return torch.zeros(len(self), dtype=torch.bool, device=self.lengths.device)
