"""Room registry shared by the comparison experiments.

Maps room ids to procedural scene builders, plus the per-room
high-fidelity 3DGS settings used by the AcoustiX comparison.
"""

from __future__ import annotations

from .scenes import (
    baffle_room_gaussians, combined_shoebox_gaussians, cylinder_room_gaussians,
    shoebox_gaussians,
    sphere_gaussians,
)

ROOM_BUILDERS = {
    "rectangle": shoebox_gaussians,
    "combined-rectangles": combined_shoebox_gaussians,
    "cylinder-room": cylinder_room_gaussians,
    "baffle-room": baffle_room_gaussians,
    "sphere": sphere_gaussians,
}

# High-fidelity 3DGS setting per room, chosen so the path count is
# comparable to the AcoustiX standard run (max_depth 10; 1466/976/929 paths).
# Box rooms only need deeper image-source orders. The sphere is limited by
# its cluster-plane approximation, so its high-fidelity variant also refines
# the clustering (16x6 = 96 tangent planes instead of 8x3 = 24); enumeration
# cost grows as clusters*(clusters-1)^(order-1), which caps its order lower.
HIFI_SETTINGS = {
    "rectangle": {"max_order": 10},
    "combined-rectangles": {"max_order": 10},
    # 110 clusters (8 walls + 17 pillars x 6 sectors): enumeration cost
    # (110*109^(order-1)) caps the image-source order well below the box
    # rooms; order 4 already enumerates ~142M candidate sequences.
    "cylinder-room": {"max_order": 4},
    # 14 clusters (6 walls + 4 slats x 2 faces): order 7 enumerates ~67M
    # candidate sequences, comparable to the other rooms' budgets.
    "baffle-room": {"max_order": 7},
    "sphere": {
        "max_order": 4,
        "builder": {"azimuth_clusters": 16, "elevation_clusters": 6},
    },
}

