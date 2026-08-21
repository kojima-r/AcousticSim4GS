import ctypes
import ctypes.util
import gzip
import struct
import unittest

import torch

from acousticsim.core.spz import NGSP_MAGIC, SpzFormatError, load_spz
from acousticsim.report.viewer import viewer_payload
from acousticsim.core.simulator import AcousticSimulator


def _fixture_streams():
    positions = [(0, 0, 0), (4096, 0, 0), (0, 4096, 0), (4096, 4096, 0)]
    position_bytes = bytearray()
    for point in positions:
        for value in point:
            encoded = value & 0xFFFFFF
            position_bytes.extend((encoded & 255, encoded >> 8 & 255, encoded >> 16 & 255))
    count = len(positions)
    identity_smallest_three = struct.pack("<I", 3 << 30)
    return [
        bytes(position_bytes),
        bytes([255] * count),
        bytes([255, 64, 32] * count),
        bytes([144, 144, 96] * count),
        identity_smallest_three * count,
    ]


def _zstd_compress(data: bytes) -> bytes:
    library = ctypes.util.find_library("zstd")
    if not library:
        raise unittest.SkipTest("libzstd unavailable")
    zstd = ctypes.CDLL(library)
    zstd.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    zstd.ZSTD_compressBound.restype = ctypes.c_size_t
    zstd.ZSTD_compress.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_int,
    ]
    zstd.ZSTD_compress.restype = ctypes.c_size_t
    zstd.ZSTD_isError.argtypes = [ctypes.c_size_t]
    zstd.ZSTD_isError.restype = ctypes.c_uint
    bound = zstd.ZSTD_compressBound(len(data))
    destination = ctypes.create_string_buffer(bound)
    source = ctypes.create_string_buffer(data)
    size = zstd.ZSTD_compress(destination, bound, source, len(data), 3)
    if zstd.ZSTD_isError(size):
        raise RuntimeError("test ZSTD compression failed")
    return destination.raw[:size]


def _legacy_fixture():
    streams = _fixture_streams()
    header = struct.pack("<IIIBBBB", NGSP_MAGIC, 3, 4, 0, 12, 0, 0)
    return gzip.compress(header + b"".join(streams))


def _v4_fixture():
    streams = _fixture_streams()
    compressed = [_zstd_compress(stream) for stream in streams]
    header = struct.pack(
        "<IIIBBBBI12s", NGSP_MAGIC, 4, 4, 0, 12, 0, 5, 32, bytes(12)
    )
    toc = b"".join(
        struct.pack("<QQ", len(chunk), len(stream))
        for chunk, stream in zip(compressed, streams)
    )
    return header + toc + b"".join(compressed)


class SpzTests(unittest.TestCase):
    def _check_cloud(self, data, version):
        cloud = load_spz(data)
        self.assertEqual(cloud.version, version)
        self.assertEqual(cloud.num_points, 4)
        self.assertTrue(torch.allclose(cloud.positions[1], torch.tensor([1., 0., 0.])))
        self.assertTrue(torch.allclose(cloud.rotations_xyzw[:, 3], torch.ones(4)))
        surface = cloud.to_surface(bands=2)
        self.assertEqual(surface.centers.shape, (4, 3))
        self.assertEqual(surface.material.shape, (4, 2, 4))
        self.assertTrue(torch.allclose(surface.normals.abs()[:, 2], torch.ones(4)))
        self.assertTrue(hasattr(surface, "display_color"))

    def test_legacy_v3(self):
        self._check_cloud(_legacy_fixture(), 3)

    def test_v4(self):
        self._check_cloud(_v4_fixture(), 4)

    def test_viewer_receives_spz_colors_and_paths(self):
        cloud = load_spz(_v4_fixture())
        surface = cloud.to_surface(bands=2)
        bands = torch.tensor([500., 1000.])
        source = torch.tensor([.2, .2, 1.])
        receiver = torch.tensor([.8, .8, 1.])
        paths = AcousticSimulator(surface, bands).paths(source, receiver, max_order=0)
        payload = viewer_payload(surface, paths, source, receiver, bands)
        self.assertTrue(torch.allclose(torch.tensor(payload["gaussians"]["colors"][0]), torch.tensor([1., 64/255, 32/255])))
        self.assertEqual(len(payload["paths"]), 1)

    def test_rejects_non_spz(self):
        with self.assertRaises(SpzFormatError):
            load_spz(b"not-spz")


if __name__ == "__main__":
    unittest.main()
