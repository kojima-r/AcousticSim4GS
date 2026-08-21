from __future__ import annotations

import math

import torch

from .acoustics import ambisonics_rir, microphone_array_rir, paths_to_rir, receiver_rir
from .data import AcousticPaths, GaussianSurface, SimulationConfig
from .geometry import GaussianIndex, segment_occluded, soft_hit

Tensor = torch.Tensor

MAX_REFLECTION_ORDER = 10


def _uniform_sphere(count: int, generator: torch.Generator, device, dtype) -> Tensor:
    """Uniform directions on the unit sphere, drawn on CPU for device parity."""
    u = torch.rand(count, 2, generator=generator)
    z = 1 - 2 * u[:, 0]
    phi = 2 * math.pi * u[:, 1]
    s = (1 - z.square()).clamp_min(0).sqrt()
    directions = torch.stack((s * torch.cos(phi), s * torch.sin(phi), z), -1)
    return directions.to(device=device, dtype=dtype)


def _cosine_hemisphere(normals: Tensor, generator: torch.Generator) -> Tensor:
    """Cosine-weighted directions around per-row unit normals."""
    u = torch.rand(normals.shape[0], 2, generator=generator)
    u = u.to(device=normals.device, dtype=normals.dtype)
    radius, phi = u[:, 0].sqrt(), 2 * math.pi * u[:, 1]
    height = (1 - u[:, 0]).clamp_min(0).sqrt()
    axis = torch.zeros_like(normals)
    near_z = normals[:, 2].abs() < 0.9
    axis[near_z, 2] = 1
    axis[~near_z, 0] = 1
    tangent = torch.nn.functional.normalize(torch.linalg.cross(normals, axis), dim=-1)
    bitangent = torch.linalg.cross(normals, tangent)
    return (
        (radius * torch.cos(phi))[:, None] * tangent
        + (radius * torch.sin(phi))[:, None] * bitangent
        + height[:, None] * normals
    )


def plane_sequences(
    num_planes: int, order: int, start: int, stop: int, device,
) -> Tensor:
    """Decode plane-id sequences [start, stop) without consecutive repeats.

    Mixed-radix enumeration (first digit base ``num_planes``, later digits
    base ``num_planes - 1`` offset around the previous plane) that yields
    exactly ``itertools.product(range(num_planes), repeat=order)`` filtered
    by ``seq[i] != seq[i - 1]``, in the same lexicographic order.
    """
    index = torch.arange(start, stop, device=device, dtype=torch.long)
    sequences = torch.empty((index.numel(), order), device=device, dtype=torch.long)
    radix = (num_planes - 1) ** (order - 1)
    previous = index // radix
    remainder = index - previous * radix
    sequences[:, 0] = previous
    for position in range(1, order):
        radix = (num_planes - 1) ** (order - 1 - position)
        offset = remainder // radix
        remainder = remainder - offset * radix
        current = offset + (offset >= previous).long()
        sequences[:, position] = current
        previous = current
    return sequences


class AcousticSimulator:
    def __init__(self, surface: GaussianSurface, band_frequencies: Tensor, config: SimulationConfig | None = None):
        self.surface = surface
        self.bands = band_frequencies.to(surface.device, surface.centers.dtype)
        if self.bands.numel() != surface.bands:
            raise ValueError("band frequency count must equal material band count")
        self.config = config or SimulationConfig()
        self.index = GaussianIndex(surface, self.config.support_sigma)

    def _cluster_planes(self):
        planes = []
        for cluster in torch.unique(self.surface.cluster):
            ids = self.surface.cluster == cluster
            w = self.surface.confidence[ids]
            w = w / w.sum().clamp_min(self.config.eps)
            center = (w[:, None] * self.surface.centers[ids]).sum(0)
            normals = self.surface.normals[ids]
            ref = normals[0]
            normals = torch.where((normals * ref).sum(-1, keepdim=True) < 0, -normals, normals)
            normal = torch.nn.functional.normalize((w[:, None] * normals).sum(0), dim=0)
            material = torch.einsum("n,nbk->bk", w, self.surface.material[ids])
            sigma = (w * torch.sqrt(self.surface.variances[ids].mean(-1))).sum()
            planes.append((cluster, center, normal, material, float(sigma)))
        return planes

    def _surface_support(self, cluster: Tensor, hit: Tensor) -> Tensor:
        ids = self.surface.cluster == cluster
        delta = hit - self.surface.centers[ids]
        uv = torch.einsum("ndk,nd->nk", self.surface.basis[ids], delta)
        mahal = (uv.square() / self.surface.variances[ids]).sum(-1)
        return torch.exp(-.5 * mahal) * self.surface.confidence[ids]

    def _segment_is_clear(
        self, start: Tensor, end: Tensor,
        start_clip: tuple[Tensor, float] | None = None,
        end_clip: tuple[Tensor, float] | None = None,
    ) -> bool:
        """Occlusion test for one segment.

        ``start_clip`` / ``end_clip`` are optional ``(surface normal, local
        sigma)`` pairs for endpoints that lie on a surface; candidates near
        such an endpoint and at most half a sigma above its tangent plane
        are the endpoint's own splat support, not occluders.
        """
        delta = end - start
        length = delta.norm()
        margin = 1e-3
        if float(length) <= 2 * margin:
            return True
        direction = delta / length
        origin = start + margin * direction
        limit = float(length) - 2 * margin
        origins = origin[None]
        directions = direction[None]
        regions = []
        for anchor, clip in ((start, start_clip), (end, end_clip)):
            if clip is None:
                continue
            normal, sigma = clip
            regions.append((
                anchor[None], normal[None],
                start.new_tensor([self.config.self_occlusion_clip_sigma * sigma]),
                start.new_tensor([.5 * sigma]),
            ))
        candidates = self.index.ray_candidates(origins, directions, limit)
        hit = soft_hit(
            self.surface, origins, directions, self.config, candidates,
            clip_regions=regions or None,
        )
        return not (bool(hit.valid[0]) and float(hit.distance[0]) < limit)

    def _image_source_prefilter(
        self, sequences: Tensor, points: Tensor, normals: Tensor,
        source: Tensor, receiver: Tensor,
    ) -> Tensor:
        """Batched mirror-and-backtrack test of `_reflection_path` geometry.

        Applies only the plane-intersection gates (|denom| >= eps and
        u strictly inside (0, 1)); Gaussian support and occlusion are left to
        `_reflection_path`, so this never rejects a path that the full
        validation would accept.
        """
        count, order = sequences.shape
        p = points[sequences]
        n = normals[sequences]
        image = source.expand(count, 3)
        images = []
        for position in range(order):
            offset = ((image - p[:, position]) * n[:, position]).sum(-1, keepdim=True)
            image = image - 2 * offset * n[:, position]
            images.append(image)
        valid = torch.ones(count, dtype=torch.bool, device=sequences.device)
        current = receiver.expand(count, 3)
        for position in range(order - 1, -1, -1):
            ray = images[position] - current
            denom = (ray * n[:, position]).sum(-1)
            u = ((p[:, position] - current) * n[:, position]).sum(-1) / denom
            valid = valid & (denom.abs() >= self.config.eps) & (u > 0) & (u < 1)
            current = current + u.unsqueeze(-1) * ray
        return valid

    def _reflection_path(self, sequence, source: Tensor, receiver: Tensor):
        images = []
        image = source
        for _, point, normal, _, _ in sequence:
            image = image - 2 * (image - point).dot(normal) * normal
            images.append(image)

        current = receiver
        reverse_hits, reverse_supports = [], []
        support_threshold = math.exp(-.5 * self.config.support_sigma**2)
        for index in range(len(sequence) - 1, -1, -1):
            cluster, point, normal, _, _ = sequence[index]
            ray = images[index] - current
            denom = ray.dot(normal)
            if abs(float(denom)) < self.config.eps:
                return None
            u = (point - current).dot(normal) / denom
            if not (0 < float(u) < 1):
                return None
            hit = current + u * ray
            support = self._surface_support(cluster, hit)
            if (
                self.config.boundary_mode == "scan-faithful"
                and float(support.max()) < support_threshold
            ):
                return None
            reverse_hits.append(hit)
            reverse_supports.append(support)
            current = hit

        path_vertices = torch.stack((receiver, *reverse_hits, source))
        segments = path_vertices[1:] - path_vertices[:-1]
        length = segments.norm(dim=-1).sum()
        if float(length) <= self.config.eps:
            return None
        arrival = segments[0] / segments[0].norm().clamp_min(self.config.eps)
        if self.config.boundary_mode == "scan-faithful":
            # Vertex order is receiver, hits (receiver side first), source;
            # clip each surface endpoint's own splat support so convex bodies
            # (pillars, spheres) do not occlude their own reflections.
            vertex_clips = [None] + [
                (sequence[index][2], sequence[index][4])
                for index in range(len(sequence) - 1, -1, -1)
            ] + [None]
            for index, (start, end) in enumerate(
                zip(path_vertices[:-1], path_vertices[1:])
            ):
                if not self._segment_is_clear(
                    start, end, vertex_clips[index], vertex_clips[index + 1],
                ):
                    return None
        reflection = torch.ones_like(self.bands)
        for _, _, _, material, _ in sequence:
            amplitude = material[:, 1].clamp_min(0).sqrt()
            if self.config.reflection_model == "signed":
                amplitude = -amplitude
            elif self.config.reflection_model != "energy":
                raise ValueError(
                    f"unknown reflection_model: {self.config.reflection_model!r}"
                )
            reflection = reflection * amplitude
        gain = reflection * torch.exp(-self.config.air_absorption * length)
        gain = gain / (4 * math.pi * length)
        if self.config.boundary_mode == "scan-faithful":
            for support in reverse_supports:
                gain = gain * (1 - torch.exp(-support.sum()))
        return length, arrival, gain, path_vertices

    def _diffuse_ray_chunk(self) -> int:
        """Rays per batch so [rays, gaussians] soft-hit tensors stay bounded."""
        return max(1, (1 << 22) // max(self.surface.centers.shape[0], 1))

    def _chunked_soft_hits(
        self, origins: Tensor, directions: Tensor,
        self_clip: tuple[Tensor, Tensor] | None = None,
    ):
        """soft_hit over ray chunks; returns the fields diffuse tracing needs.

        ``self_clip = (normals [R,3], local_sigma [R])`` marks each ray's own
        launch-surface splat support (anchored at the ray origin) as a
        self-intersection region to skip.
        """
        chunk = self._diffuse_ray_chunk()
        clip_sigma = self.config.self_occlusion_clip_sigma
        fields: tuple[list, ...] = ([], [], [], [], [], [], [])
        for start in range(0, origins.shape[0], chunk):
            o, d = origins[start:start + chunk], directions[start:start + chunk]
            mask = self.index.ray_candidates(o, d)
            regions = None
            if self_clip is not None:
                normals = self_clip[0][start:start + chunk]
                sigma = self_clip[1][start:start + chunk]
                regions = [(o, normals, clip_sigma * sigma, .5 * sigma)]
            hit = soft_hit(self.surface, o, d, self.config, mask, clip_regions=regions)
            values = (
                hit.valid, hit.distance, hit.position, hit.normal,
                hit.material, hit.cluster, hit.local_sigma,
            )
            for store, value in zip(fields, values):
                store.append(value)
        return tuple(torch.cat(store) for store in fields)

    def _chunked_occlusion(
        self, starts: Tensor, ends: Tensor, clusters: Tensor,
        self_clip: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        chunk = self._diffuse_ray_chunk()
        blocked = [
            segment_occluded(
                self.index, starts[start:start + chunk], ends[start:start + chunk],
                self.config, ignore_cluster=clusters[start:start + chunk],
                self_clip=None if self_clip is None else (
                    self_clip[0][start:start + chunk],
                    self_clip[1][start:start + chunk],
                ),
            )
            for start in range(0, starts.shape[0], chunk)
        ]
        return torch.cat(blocked)

    def _diffuse_paths(self, source: Tensor, receiver: Tensor):
        """Trace stochastic scattering rays and connect each bounce diffusely.

        Rays leave the source uniformly, hit the surface through `soft_hit`,
        and at every bounce send a Lambertian "diffuse rain" contribution to
        the receiver weighted by the diffuse energy split. The ray itself then
        continues with the reflected energy (specular + diffuse), choosing a
        mirror or cosine-sampled direction stochastically. Image sources cover
        purely specular chains, while every contribution recorded here ends in
        a diffuse connection, so the two path sets never double count.

        Energies follow the amplitude convention of `_reflection_path`
        (direct amplitude 1/(4π r), i.e. source power 1/(4π)); recorded band
        gains are the square roots of the received band energies.
        """
        cfg = self.config
        device, dtype = self.surface.device, self.surface.centers.dtype
        generator = torch.Generator().manual_seed(cfg.diffuse_ray_seed)
        count = cfg.diffuse_rays
        source = source.to(dtype)
        receiver = receiver.to(dtype)
        origins = source.expand(count, 3)
        directions = _uniform_sphere(count, generator, device, dtype)
        energy = torch.full(
            (count, self.bands.numel()), 1 / (4 * math.pi * count),
            device=device, dtype=dtype,
        )
        traveled = torch.zeros(count, device=device, dtype=dtype)
        vertex_history = torch.zeros(count, 0, 3, device=device, dtype=dtype)
        cluster_history = torch.zeros(count, 0, device=device, dtype=torch.long)
        self_clip = None  # (normal, local sigma) of each ray's launch surface
        contributions = []
        for bounce in range(1, cfg.diffuse_max_bounces + 1):
            alive, distance, position, normal, material, clusters, local_sigma = (
                self._chunked_soft_hits(origins, directions, self_clip=self_clip)
            )
            if not bool(alive.any()):
                break
            origins, directions = origins[alive], directions[alive]
            energy, traveled = energy[alive], traveled[alive]
            vertex_history = vertex_history[alive]
            cluster_history = cluster_history[alive]
            position, normal = position[alive], normal[alive]
            material, clusters = material[alive], clusters[alive]
            local_sigma = local_sigma[alive]
            traveled = traveled + distance[alive]
            energy = energy * torch.exp(-2 * cfg.air_absorption * distance[alive])[:, None]
            vertex_history = torch.cat((vertex_history, position[:, None]), 1)
            cluster_history = torch.cat((cluster_history, clusters[:, None]), 1)

            to_receiver = receiver - position
            r_recv = to_receiver.norm(dim=-1).clamp_min(cfg.eps)
            recv_dir = to_receiver / r_recv[:, None]
            cos_recv = (normal * recv_dir).sum(-1).clamp_min(0)
            rain = cos_recv / (math.pi * r_recv.square()) * torch.exp(-2 * cfg.air_absorption * r_recv)
            recv_energy = energy * material[:, :, 2] * rain[:, None]
            visible = (cos_recv > 0) & (recv_energy.amax(-1) > cfg.diffuse_energy_floor)
            if cfg.boundary_mode == "scan-faithful" and bool(visible.any()):
                blocked = self._chunked_occlusion(
                    position + 1e-3 * normal, receiver.expand_as(position),
                    clusters, self_clip=(normal, local_sigma),
                )
                visible &= ~blocked
            if bool(visible.any()):
                vertices = torch.cat((
                    receiver.expand(int(visible.sum()), 3)[:, None],
                    vertex_history[visible].flip(1),
                    source.expand(int(visible.sum()), 3)[:, None],
                ), 1)
                contributions.append((
                    traveled[visible] + r_recv[visible],
                    -recv_dir[visible],
                    recv_energy[visible].sqrt(),
                    bounce,
                    cluster_history[visible],
                    vertices,
                ))

            energy = energy * (material[:, :, 1] + material[:, :, 2])
            keep = energy.amax(-1) > cfg.diffuse_energy_floor
            if bounce == cfg.diffuse_max_bounces or not bool(keep.any()):
                break
            directions, energy, traveled = directions[keep], energy[keep], traveled[keep]
            position, normal, material = position[keep], normal[keep], material[keep]
            vertex_history = vertex_history[keep]
            cluster_history = cluster_history[keep]
            self_clip = (normal, local_sigma[keep])
            reflected = material[:, :, 1:3].mean(1)
            diffuse_share = reflected[:, 1] / reflected.sum(-1).clamp_min(cfg.eps)
            pick = torch.rand(position.shape[0], generator=generator)
            pick_diffuse = pick.to(device=device, dtype=dtype) < diffuse_share
            mirror = directions - 2 * (directions * normal).sum(-1, keepdim=True) * normal
            scattered = _cosine_hemisphere(normal, generator)
            directions = torch.where(pick_diffuse[:, None], scattered, mirror)
            origins = position + 1e-3 * normal
        return contributions

    def paths(
        self, source: Tensor, receiver: Tensor, max_order: int = 1,
        max_paths: int | None = None,
    ) -> AcousticPaths:
        """Enumerate direct + image-source specular paths, plus stochastic
        diffuse scattering paths when ``config.diffuse_enabled`` is set.
        ``max_paths`` caps only the deterministic image-source enumeration;
        diffuse contributions are appended afterwards and flagged in
        ``AcousticPaths.diffuse``.
        """
        if max_order < 0 or max_order > MAX_REFLECTION_ORDER:
            raise ValueError(
                f"max_order must be between 0 and {MAX_REFLECTION_ORDER}"
            )
        if max_paths is not None and max_paths < 1:
            raise ValueError("max_paths must include at least the direct path")
        source, receiver = source.to(self.surface.device), receiver.to(self.surface.device)
        lengths, directions, gains, orders, histories, vertices = [], [], [], [], [], []
        direct_vec = source - receiver
        direct_len = direct_vec.norm()
        direct_gain = torch.exp(-self.config.air_absorption * direct_len).expand_as(self.bands)
        direct_gain = direct_gain / (4 * math.pi * direct_len.clamp_min(self.config.eps))
        if (
            self.config.boundary_mode != "scan-faithful"
            or self._segment_is_clear(receiver, source)
        ):
            lengths.append(direct_len)
            directions.append(direct_vec / direct_len.clamp_min(self.config.eps))
            gains.append(direct_gain)
            orders.append(0)
            histories.append([])
            vertices.append(torch.stack((receiver, source)))

        planes = self._cluster_planes()
        num_planes = len(planes)
        plane_points = torch.stack([plane[1] for plane in planes])
        plane_normals = torch.stack([plane[2] for plane in planes])
        chunk = 1 << (22 if self.surface.device.type == "cuda" else 20)
        stop = max_paths is not None and len(lengths) >= max_paths
        for order in range(1, max_order + 1):
            if stop or (order > 1 and num_planes < 2):
                break
            total = num_planes * (num_planes - 1) ** (order - 1)
            for start_index in range(0, total, chunk):
                if stop:
                    break
                sequences = plane_sequences(
                    num_planes, order, start_index,
                    min(start_index + chunk, total), self.surface.device,
                )
                survivors = sequences[self._image_source_prefilter(
                    sequences, plane_points, plane_normals, source, receiver,
                )]
                for plane_ids in survivors.tolist():
                    sequence = [planes[index] for index in plane_ids]
                    result = self._reflection_path(sequence, source, receiver)
                    if result is None:
                        continue
                    length, arrival, gain, path_vertices = result
                    lengths.append(length)
                    directions.append(arrival)
                    gains.append(gain)
                    orders.append(order)
                    histories.append([int(plane[0]) for plane in sequence])
                    vertices.append(path_vertices)
                    if max_paths is not None and len(lengths) >= max_paths:
                        stop = True
                        break

        diffuse_flags = [False] * len(lengths)
        if self.config.diffuse_enabled:
            for batch in self._diffuse_paths(source, receiver):
                batch_lengths, batch_dirs, batch_gains, bounce, batch_clusters, batch_vertices = batch
                lengths.extend(batch_lengths.unbind(0))
                directions.extend(batch_dirs.unbind(0))
                gains.extend(batch_gains.unbind(0))
                orders.extend([bounce] * batch_lengths.numel())
                histories.extend(batch_clusters.tolist())
                vertices.extend(batch_vertices.unbind(0))
                diffuse_flags.extend([True] * batch_lengths.numel())

        if not lengths:
            raise RuntimeError("no geometrically valid acoustic paths found")
        length_t = torch.stack(lengths)
        history_width = max(1, max(len(history) for history in histories))
        history_tensor = torch.full(
            (len(histories), history_width), -1,
            device=self.surface.device, dtype=torch.long,
        )
        for index, history in enumerate(histories):
            if history:
                history_tensor[index, :len(history)] = torch.tensor(
                    history, device=self.surface.device,
                )
        vertex_width = max(path_vertices.shape[0] for path_vertices in vertices)
        padded_vertices = []
        for path_vertices in vertices:
            padding = path_vertices[-1:].expand(vertex_width - path_vertices.shape[0], -1)
            padded_vertices.append(torch.cat((path_vertices, padding)))
        return AcousticPaths(
            length_t, length_t / self.config.speed_of_sound, torch.stack(directions), torch.stack(gains),
            torch.tensor(orders, device=self.surface.device), history_tensor,
            torch.stack(padded_vertices),
            torch.tensor(diffuse_flags, device=self.surface.device, dtype=torch.bool),
        )

    def mono_rir(
        self, source: Tensor, receiver: Tensor, max_order: int = 1,
        max_paths: int | None = None,
    ) -> tuple[Tensor, AcousticPaths]:
        paths = self.paths(source, receiver, max_order, max_paths)
        return paths_to_rir(paths, self.bands, self.config)[0], paths

    def ambisonics_rir(self, source: Tensor, receiver: Tensor, order: int = 1, max_order: int = 1) -> Tensor:
        return ambisonics_rir(self.paths(source, receiver, max_order), self.bands, self.config, order)

    def array_rir(self, source: Tensor, receiver: Tensor, microphone_positions: Tensor, max_order: int = 1) -> Tensor:
        return microphone_array_rir(
            self.paths(source, receiver, max_order), self.bands,
            microphone_positions.to(self.surface.device, self.surface.centers.dtype), self.config,
        )

    def transfer_rir(
        self, source: Tensor, receiver: Tensor, transfer,
        max_order: int = 1, max_paths: int | None = None,
    ) -> tuple[Tensor, AcousticPaths]:
        """Multi-channel RIR through a receiver transfer function.

        ``transfer`` is a ``ReceiverTransferFunction`` (see
        ``acousticsim.core.receivers.make_receiver``): mono, parametric 2ch HRTF,
        geometric circular/linear arrays, or a measured HARK transfer
        function such as the 8ch tamago_rectf.
        """
        paths = self.paths(source, receiver, max_order, max_paths)
        return receiver_rir(paths, self.bands, transfer, self.config), paths


def crossfade_rir(old: Tensor, new: Tensor, samples: int) -> Tensor:
    if old.shape != new.shape:
        raise ValueError("RIR shapes must match")
    samples = min(samples, old.shape[-1])
    alpha = torch.ones_like(old)
    alpha[..., :samples] = torch.linspace(0, 1, samples, device=old.device, dtype=old.dtype)
    return old * (1 - alpha) + new * alpha
