"""Niantic SPZ (versions 1-4) loader for acoustic Gaussian surfaces.

SPZ stores visual 3D Gaussian parameters but no acoustic material labels.
This module decodes geometry/opacity/color and assigns configurable default
band material coefficients before surface alignment.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import gzip
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import torch

from .data import GaussianSurface

Tensor = torch.Tensor
NGSP_MAGIC = 0x5053474E
_V4_HEADER = struct.Struct("<IIIBBBBI12s")
_LEGACY_HEADER = struct.Struct("<IIIBBBB")


class SpzFormatError(ValueError):
    """Raised when an SPZ file is malformed or unsupported."""


@dataclass
class SpzCloud:
    positions: Tensor
    log_scales: Tensor
    rotations_xyzw: Tensor
    opacity: Tensor
    colors: Tensor
    spherical_harmonics: Tensor
    version: int
    sh_degree: int
    fractional_bits: int
    antialiased: bool
    skipped_extensions: bool = False

    @property
    def num_points(self) -> int:
        return self.positions.shape[0]

    def to_surface(
        self,
        bands: int = 6,
        material=(0.18, 0.72, 0.09, 0.01),
        min_opacity: float = 1 / 255,
        max_points: int | None = None,
        world_scale: float = 1.0,
        cluster_bins: int = 2,
    ) -> GaussianSurface:
        if cluster_bins < 1:
            raise ValueError("cluster_bins must be at least 1")
        keep = self.opacity >= min_opacity
        indices = torch.where(keep)[0]
        if max_points is not None and indices.numel() > max_points:
            scores = self.opacity[indices]
            indices = indices[torch.topk(scores, max_points, sorted=False).indices]
        if indices.numel() == 0:
            raise SpzFormatError("no Gaussians remain after opacity filtering")

        centers = self.positions[indices] * world_scale
        log_scales = self.log_scales[indices]
        rotations = _quaternion_to_matrix(self.rotations_xyzw[indices])
        variances3 = torch.exp(2 * log_scales) * world_scale**2
        order = variances3.argsort(dim=-1, descending=True)
        variances = torch.gather(variances3, 1, order[:, :2])
        basis = torch.gather(
            rotations, 2, order[:, None, :2].expand(-1, 3, 2)
        )
        normals = torch.gather(
            rotations, 2, order[:, None, 2:3].expand(-1, 3, 1)
        ).squeeze(-1)

        # Quaternion axes have an arbitrary sign for surface use. Orient them
        # away from the scene centroid so opposite room surfaces stay distinct.
        scene_center = centers.mean(0)
        outward = ((centers - scene_center) * normals).sum(-1, keepdim=True)
        normals = torch.where(outward < 0, -normals, normals)
        normal_axis = normals.abs().argmax(-1)
        normal_component = torch.gather(normals, 1, normal_axis[:, None]).squeeze(1)
        normal_cluster = normal_axis * 2 + (normal_component < 0).long()
        cluster = normal_cluster.clone()
        if cluster_bins > 1:
            spatial_bin = torch.zeros_like(normal_cluster)
            for normal_group in torch.unique(normal_cluster):
                mask = normal_cluster == normal_group
                axis = int(normal_group) // 2
                coordinate = centers[mask, axis]
                lower, upper = coordinate.amin(), coordinate.amax()
                normalized = (coordinate - lower) / (upper - lower).clamp_min(1e-8)
                spatial_bin[mask] = torch.floor(
                    normalized * cluster_bins
                ).long().clamp_max(cluster_bins - 1)
            cluster = normal_cluster * cluster_bins + spatial_bin

        sorted_var = torch.gather(variances3, 1, order)
        planarity = 1 - sorted_var[:, 2] / sorted_var[:, 1].clamp_min(1e-12)
        confidence = (self.opacity[indices] * planarity.clamp(0, 1)).clamp(0, 1)
        material_tensor = torch.as_tensor(
            material, device=centers.device, dtype=centers.dtype
        )
        if material_tensor.shape != (4,):
            raise ValueError("material must contain absorption/specular/diffuse/transmission")
        material_tensor = material_tensor / material_tensor.sum().clamp_min(1e-8)
        acoustic = material_tensor.expand(indices.numel(), bands, 4).clone()
        surface = GaussianSurface(
            centers=centers,
            basis=basis,
            variances=variances,
            normals=normals,
            confidence=confidence,
            material=acoustic,
            cluster=cluster,
        )
        surface.display_color = self.colors[indices].clamp(0, 1)
        return surface


def _zstd_decompress(data: bytes, expected_size: int) -> bytes:
    library = ctypes.util.find_library("zstd")
    if not library:
        raise SpzFormatError(
            "SPZ v4 requires libzstd; install the system zstd library"
        )
    zstd = ctypes.CDLL(library)
    zstd.ZSTD_decompress.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
    ]
    zstd.ZSTD_decompress.restype = ctypes.c_size_t
    zstd.ZSTD_isError.argtypes = [ctypes.c_size_t]
    zstd.ZSTD_isError.restype = ctypes.c_uint
    zstd.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
    zstd.ZSTD_getErrorName.restype = ctypes.c_char_p
    destination = ctypes.create_string_buffer(expected_size)
    source = ctypes.create_string_buffer(data)
    result = zstd.ZSTD_decompress(
        destination, expected_size, source, len(data)
    )
    if zstd.ZSTD_isError(result):
        message = zstd.ZSTD_getErrorName(result).decode("utf-8", "replace")
        raise SpzFormatError(f"ZSTD decompression failed: {message}")
    if result != expected_size:
        raise SpzFormatError(
            f"ZSTD stream size mismatch: expected {expected_size}, got {result}"
        )
    return destination.raw[:result]


def _stream_sizes(num_points: int, sh_degree: int, version: int) -> list[int]:
    sh_coefficients = ((sh_degree + 1) ** 2 - 1) * 3
    position_bytes = 6 if version == 1 else 9
    rotation_bytes = 4 if version >= 3 else 3
    sizes = [
        num_points * position_bytes,
        num_points,
        num_points * 3,
        num_points * 3,
        num_points * rotation_bytes,
    ]
    if sh_coefficients:
        sizes.append(num_points * sh_coefficients)
    return sizes


def _read_v4(data: bytes, max_input_points: int) -> tuple[dict, list[bytes]]:
    if len(data) < _V4_HEADER.size:
        raise SpzFormatError("SPZ v4 header is truncated")
    magic, version, count, degree, fractional, flags, streams, toc_offset, _ = (
        _V4_HEADER.unpack_from(data)
    )
    if magic != NGSP_MAGIC or version != 4:
        raise SpzFormatError("invalid SPZ v4 header")
    if not 0 < count <= max_input_points:
        raise SpzFormatError(f"invalid or excessive point count: {count}")
    if degree > 4:
        raise SpzFormatError(f"unsupported SH degree: {degree}")
    expected = _stream_sizes(count, degree, version)
    if streams != len(expected):
        raise SpzFormatError(
            f"attribute stream count mismatch: expected {len(expected)}, got {streams}"
        )
    toc_end = toc_offset + streams * 16
    if toc_offset < _V4_HEADER.size or toc_end > len(data):
        raise SpzFormatError("SPZ table of contents is out of bounds")
    offset = toc_end
    decoded: list[bytes] = []
    for index, expected_size in enumerate(expected):
        compressed_size, uncompressed_size = struct.unpack_from(
            "<QQ", data, toc_offset + index * 16
        )
        end = offset + compressed_size
        if end > len(data) or uncompressed_size != expected_size:
            raise SpzFormatError(f"invalid SPZ attribute stream {index}")
        decoded.append(_zstd_decompress(data[offset:end], expected_size))
        offset = end
    if offset != len(data):
        raise SpzFormatError("unexpected trailing bytes after SPZ streams")
    return {
        "version": version, "count": count, "degree": degree,
        "fractional": fractional, "flags": flags,
        "skipped_extensions": bool(flags & 0x2 and toc_offset > _V4_HEADER.size),
    }, decoded


def _read_legacy(data: bytes, max_input_points: int) -> tuple[dict, list[bytes]]:
    try:
        raw = gzip.decompress(data)
    except (gzip.BadGzipFile, EOFError) as error:
        raise SpzFormatError(f"invalid legacy SPZ gzip stream: {error}") from error
    if len(raw) < _LEGACY_HEADER.size:
        raise SpzFormatError("legacy SPZ header is truncated")
    magic, version, count, degree, fractional, flags, _ = _LEGACY_HEADER.unpack_from(raw)
    if magic != NGSP_MAGIC or version not in (1, 2, 3):
        raise SpzFormatError(f"unsupported legacy SPZ version: {version}")
    if not 0 < count <= max_input_points:
        raise SpzFormatError(f"invalid or excessive point count: {count}")
    max_degree = 3 if version < 3 else 4
    if degree > max_degree:
        raise SpzFormatError(f"unsupported SH degree {degree} for SPZ v{version}")
    sizes = _stream_sizes(count, degree, version)
    offset = _LEGACY_HEADER.size
    streams = []
    for size in sizes:
        end = offset + size
        if end > len(raw):
            raise SpzFormatError("legacy SPZ attribute data is truncated")
        streams.append(raw[offset:end])
        offset = end
    # Extensions may legally follow the known streams.
    return {
        "version": version, "count": count, "degree": degree,
        "fractional": fractional, "flags": flags,
        "skipped_extensions": bool(flags & 0x2 and offset < len(raw)),
    }, streams


def _uint8(data: bytes) -> Tensor:
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).clone()


def _decode_positions(data: bytes, count: int, fractional: int, version: int) -> Tensor:
    if version == 1:
        return torch.frombuffer(
            bytearray(data), dtype=torch.float16
        ).clone().float().reshape(count, 3)
    packed = _uint8(data).reshape(count * 3, 3).to(torch.int32)
    value = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
    value = torch.where(value & 0x800000 != 0, value - 0x1000000, value)
    return value.float().reshape(count, 3) / float(1 << fractional)


def _decode_rotations(data: bytes, count: int, version: int) -> Tensor:
    packed = _uint8(data)
    if version < 3:
        xyz = packed.reshape(count, 3).float() / 127.5 - 1.0
        w = torch.sqrt((1 - xyz.square().sum(-1, keepdim=True)).clamp_min(0))
        return torch.nn.functional.normalize(torch.cat((xyz, w), -1), dim=-1)
    b = packed.reshape(count, 4).to(torch.int64)
    value = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
    largest = (value >> 30) & 0x3
    fields = torch.stack(((value >> 20) & 0x3FF, (value >> 10) & 0x3FF, value & 0x3FF), -1)
    components = (fields & 0x1FF).float() / 511.0 * math.sqrt(0.5)
    components = torch.where(fields & 0x200 != 0, -components, components)
    quaternion = torch.zeros(count, 4)
    for component_index in range(4):
        before = (largest < component_index).long()
        source_index = component_index - before
        source_index = source_index.clamp(0, 2)
        selected = torch.gather(components, 1, source_index[:, None]).squeeze(1)
        quaternion[:, component_index] = torch.where(
            largest == component_index, torch.zeros_like(selected), selected
        )
    missing = torch.sqrt((1 - quaternion.square().sum(-1)).clamp_min(0))
    quaternion.scatter_(1, largest[:, None], missing[:, None])
    return torch.nn.functional.normalize(quaternion, dim=-1)


def _quaternion_to_matrix(quaternion: Tensor) -> Tensor:
    x, y, z, w = torch.nn.functional.normalize(quaternion, dim=-1).unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ), -1).reshape(-1, 3, 3)


def load_spz(
    source: str | Path | bytes,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    max_input_points: int = 50_000_000,
) -> SpzCloud:
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if data[:4] == b"NGSP":
        header, streams = _read_v4(data, max_input_points)
    elif data[:2] == b"\x1f\x8b":
        header, streams = _read_legacy(data, max_input_points)
    else:
        raise SpzFormatError("not an SPZ file (expected NGSP or gzip signature)")
    count, version = header["count"], header["version"]
    positions = _decode_positions(
        streams[0], count, header["fractional"], version
    )
    opacity = _uint8(streams[1]).float() / 255.0
    colors = _uint8(streams[2]).float().reshape(count, 3) / 255.0
    log_scales = _uint8(streams[3]).float().reshape(count, 3) / 16.0 - 10.0
    rotations = _decode_rotations(streams[4], count, version)
    sh_count = ((header["degree"] + 1) ** 2 - 1) * 3
    if sh_count:
        sh = (_uint8(streams[5]).float() - 128.0).reshape(count, -1, 3) / 128.0
    else:
        sh = torch.empty(count, 0, 3)
    return SpzCloud(
        positions.to(device=device, dtype=dtype),
        log_scales.to(device=device, dtype=dtype),
        rotations.to(device=device, dtype=dtype),
        opacity.to(device=device, dtype=dtype),
        colors.to(device=device, dtype=dtype),
        sh.to(device=device, dtype=dtype),
        version, header["degree"], header["fractional"],
        bool(header["flags"] & 0x1), header["skipped_extensions"],
    )


def load_spz_surface(
    source: str | Path | bytes,
    *,
    bands: int = 6,
    device: str | torch.device = "cpu",
    min_opacity: float = 1 / 255,
    max_points: int | None = None,
    world_scale: float = 1.0,
    cluster_bins: int = 2,
    material=(0.18, 0.72, 0.09, 0.01),
) -> GaussianSurface:
    return load_spz(source, device=device).to_surface(
        bands=bands, material=material, min_opacity=min_opacity,
        max_points=max_points, world_scale=world_scale,
        cluster_bins=cluster_bins,
    )
