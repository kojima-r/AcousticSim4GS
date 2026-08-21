"""Run AcoustiX (Sionna RT) impulse responses for the three benchmark rooms.

Generates triangle meshes for the same geometries as
``acousticsim.core.scenes`` (rectangular 6x5x3 m room, L-shaped combined room,
radius-2 m sphere), builds AcoustiX-compatible Mitsuba XML scenes, runs the
AcoustiX ray tracer, and synthesizes impulse responses with the AcoustiX
sinc-kernel pipeline.

Run inside the AcoustiX conda environment (TensorFlow + modified Sionna):

    python tools/acoustix_rooms.py \
      --acoustix-dir /path/to/AcoustiX \
      --output acoustix-room-results.json

Each room is simulated twice:

* ``matched`` — conditions aligned with the 3DGS simulator for a clean
  comparison: materials assigned directly with the AcoustiX reflectivity->
  conductivity formula (no fuzzy database match, no +10 conductivity bias),
  measurement noise and random reflection sign flips disabled, sound speed
  343.0 m/s, per-sample attenuation matching exp(-1e-4 * distance),
  max_depth 3, 200k samples, no scattering/diffraction.
* ``standard`` — the stock AcoustiX ``basic_config.yml`` settings
  (max_depth 10, 50k samples, scattering on with keep prob 1e-5, additive
  noise 1e-3, random reflection signs, attn 1e-3, speed 343.8 m/s). Only the
  IR length is extended from the stock 0.1 s to 0.5 s so RT60 and spectra
  can be compared on the same analysis window.

Additionally, a receiver-distance sweep in the rectangular room records
times of flight for the distance/TOF plot: per reflection order 0..3
(matching the aligned max_depth 3) the earliest arrival is stored. Each
distance is measured at several receiver bearings from the source so the
plot shows repeated measurements per distance; ideal per-order arrival
times (image-source lattice for the box) are stored per bearing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

# Matches acousticsim.core.scenes: energy split [absorption, specular, diffuse,
# transmission] = [.18, .72, .09, .01] -> amplitude reflection sqrt(.72).
AMPLITUDE_REFLECTION = math.sqrt(.72)
SAMPLE_RATE = 48_000
IR_SECONDS = .5
AIR_ABSORPTION = 1e-4

MATCHED_SETTINGS = {
    "mode": "matched",
    "maxDepth": 3,
    "numSamples": 200_000,
    "scattering": False,
    "scatKeepProb": 1e-5,
    "noise": 0.,
    "randomSign": False,
    "speedOfSound": 343.,
    "attnPerSample": AIR_ABSORPTION * 343. / SAMPLE_RATE,
    "sampleRate": SAMPLE_RATE,
    "irSeconds": IR_SECONDS,
}

# basic_config.yml defaults; ir length extended from 4800 to SAMPLE_RATE/2.
STANDARD_SETTINGS = {
    "mode": "standard",
    "maxDepth": 10,
    "numSamples": 50_000,
    "scattering": True,
    "scatKeepProb": 1e-5,
    "noise": 1e-3,
    "randomSign": True,
    "speedOfSound": 343.8,
    "attnPerSample": 1e-3,
    "sampleRate": SAMPLE_RATE,
    "irSeconds": IR_SECONDS,
}

# Keep in sync with acousticsim.core.scenes.THIN_PILLAR_RADII.
THIN_PILLAR_RADII = tuple(round(0.15 - 0.01 * step, 2) for step in range(10))

THIN_PILLAR_ROOMS = tuple(
    {
        "id": f"thin-pillar-r{round(radius * 100):02d}",
        "label": f"2d-{index}) 細柱の森（{index}）r={radius:.2f}",
        "description": (
            f"L字室に円柱29本（半径{radius:.2f} m、千鳥配置、共通レイアウト）"
        ),
        "source": (1.2, 1.5, 1.4),
        "receiver": (5.4, 5.2, 1.2),
    }
    for index, radius in enumerate(THIN_PILLAR_RADII, 1)
)


ROOMS = (
    {
        "id": "rectangle",
        "label": "1) 長方形",
        "description": "6 × 5 × 3 m の単一直方体室",
        "source": (1.2, 1.5, 1.4),
        "receiver": (4.7, 3.6, 1.2),
    },
    {
        "id": "combined-rectangles",
        "label": "2) 長方形の組み合わせ",
        "description": "2つの直方体を3 m幅の開口で接続したL字室",
        "source": (1.2, 1.5, 1.4),
        "receiver": (4.8, 5.8, 1.2),
    },
    {
        "id": "cylinder-room",
        "label": "2b) 円柱付きL字室",
        "description": "L字室に床から天井までの円柱17本（半径0.20 m、千鳥配置）を立てた室",
        "source": (1.2, 1.5, 1.4),
        "receiver": (5.4, 5.2, 1.2),
    },
    *THIN_PILLAR_ROOMS,
    {
        "id": "baffle-room",
        "label": "2c) 薄板スクリーン付き長方形室",
        "description": "長方形室に厚さ0.06 mの薄板スラット4枚のスクリーンを立てた室（中央に0.4 m のギャップ）",
        # z を非対称にする（1.4/1.4 の完全対称配置では Sionna 0.18 が
        # max_depth>=2 で LoS をマスクする縮退があるため）。
        "source": (1.2, 1.6, 1.3),
        "receiver": (4.8, 3.4, 1.6),
    },
    {
        "id": "sphere",
        "label": "3) 球面",
        "description": "半径2 mの球面室",
        "source": (2.2, 3., 3.),
        "receiver": (3.8, 3.3, 3.1),
    },
)

TOF_ROOM_ID = "rectangle"
TOF_DISTANCES = (.5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5)
TOF_MAX_ORDER = MATCHED_SETTINGS["maxDepth"]
BOX_DIMENSIONS = (6., 5., 3.)
# Several bearings from the source; every TOF distance is measured once per
# bearing. All targets keep the farthest receiver (4.5 m) inside the box.
# Direct TOF must agree across bearings, first-reflection TOF differs.
TOF_DIRECTIONS = (
    {"label": "基準受音点方向（水平斜め）", "target": (4.7, 3.6, 1.2)},
    {"label": "x壁沿い・低め", "target": (5.9, 1.8, 1.5)},
    {"label": "斜め上・天井寄り", "target": (4.4, 4.4, 2.6)},
)

XML_TEMPLATE = '''<scene version="2.1.0">
    <integrator type="path" id="elm__0" name="elm__0">
        <integer name="max_depth" value="12"/>
    </integrator>
    <emitter type="point" id="elm__1" name="elm__1">
        <point name="position" x="0" y="0" z="10"/>
        <rgb value="79.577469 79.577469 79.577469" name="intensity"/>
    </emitter>
    <shape type="ply" id="elm__3" name="elm__3">
        <string name="filename" value="{ply_file}"/>
        <boolean name="face_normals" value="true"/>
        <ref id="mat-gswall" name="bsdf"/>
    </shape>
    <bsdf type="twosided" id="mat-gswall" name="mat-gswall">
        <bsdf type="diffuse" name="bsdf">
            <rgb value="0.8 0.8 0.8" name="reflectance"/>
        </bsdf>
    </bsdf>
</scene>'''


def box_mesh(dimensions):
    lx, ly, lz = dimensions
    v = np.array([
        [0, 0, 0], [lx, 0, 0], [lx, ly, 0], [0, ly, 0],
        [0, 0, lz], [lx, 0, lz], [lx, ly, lz], [0, ly, lz],
    ], dtype=np.float64)
    quads = (
        (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
        (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7),
    )
    faces = []
    for a, b, c, d in quads:
        faces += [(a, b, c), (a, c, d)]
    return v, np.array(faces, dtype=np.int64)


def l_room_mesh(height=3.):
    # Floor plan [0,6]x[0,4] joined to [3,6]x[4,7]; matches
    # acousticsim.core.scenes.combined_shoebox_gaussians.
    outline = np.array([
        [0, 0], [6, 0], [6, 7], [3, 7], [3, 4], [0, 4],
    ], dtype=np.float64)
    n = len(outline)
    floor = np.column_stack([outline, np.zeros(n)])
    ceiling = np.column_stack([outline, np.full(n, height)])
    vertices = np.vstack([floor, ceiling])
    faces = []
    # The L outline is star-shaped from vertex 1 (corner (6,0)).
    for a, b in [(i, i + 1) for i in range(2, n - 1)] + [(n - 1, 0)]:
        faces.append((1, a, b))
        faces.append((n + 1, n + a, n + b))
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))
    return vertices, np.array(faces, dtype=np.int64)


def sphere_mesh(radius=2., center=(3., 3., 3.), rings=48, segments=96):
    center = np.asarray(center, dtype=np.float64)
    vertices = [center + [0, 0, radius]]
    for ring in range(1, rings):
        theta = math.pi * ring / rings
        for segment in range(segments):
            phi = 2 * math.pi * segment / segments
            vertices.append(center + radius * np.array([
                math.sin(theta) * math.cos(phi),
                math.sin(theta) * math.sin(phi),
                math.cos(theta),
            ]))
    vertices.append(center + [0, 0, -radius])
    bottom = len(vertices) - 1
    faces = []
    for segment in range(segments):
        faces.append((0, 1 + segment, 1 + (segment + 1) % segments))
    for ring in range(rings - 2):
        row, next_row = 1 + ring * segments, 1 + (ring + 1) * segments
        for segment in range(segments):
            a = row + segment
            b = row + (segment + 1) % segments
            c = next_row + (segment + 1) % segments
            d = next_row + segment
            faces += [(a, b, c), (a, c, d)]
    last_row = 1 + (rings - 2) * segments
    for segment in range(segments):
        faces.append((
            bottom, last_row + (segment + 1) % segments, last_row + segment,
        ))
    return np.array(vertices), np.array(faces, dtype=np.int64)


# Keep in sync with acousticsim.core.scenes.CYLINDER_LAYOUT (this script runs in
# the torch-free acoustix environment and cannot import the package).
CYLINDERS = (
    (2.36, 0.80, .20), (3.14, 0.80, .20), (3.92, 0.80, .20), (4.70, 0.80, .20),
    (2.75, 1.58, .20), (3.53, 1.58, .20), (4.31, 1.58, .20), (5.09, 1.58, .20),
    (0.80, 2.36, .20), (3.92, 2.36, .20), (4.70, 2.36, .20),
    (1.19, 3.14, .20), (4.31, 3.14, .20), (5.09, 3.14, .20),
    (3.92, 5.48, .20), (4.31, 6.26, .20), (5.09, 6.26, .20),
)


# Keep in sync with acousticsim.core.scenes.BAFFLE_* (torch-free environment).
BAFFLE_PLANE_X = 3.0
BAFFLE_THICKNESS = 0.06
BAFFLES = ((0.3, 1.1), (1.5, 2.3), (2.7, 3.5), (3.9, 4.7))


def baffle_room_mesh(baffles=BAFFLES, plane_x=BAFFLE_PLANE_X,
                     thickness=BAFFLE_THICKNESS, height=3.):
    """Shoebox mesh plus thin slat boxes for the baffle screen."""
    vertices, faces = box_mesh((6., 5., 3.))
    vertex_list, face_list = [vertices], [faces]
    offset = len(vertices)
    quads = (
        (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
        (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7),
    )
    for y0, y1 in baffles:
        x0, x1 = plane_x - thickness / 2, plane_x + thickness / 2
        v = np.array([
            [x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0],
            [x0, y0, height], [x1, y0, height], [x1, y1, height], [x0, y1, height],
        ], dtype=np.float64)
        slab = []
        for a, b, c, d in quads:
            slab += [(offset + a, offset + b, offset + c),
                     (offset + a, offset + c, offset + d)]
        vertex_list.append(v)
        face_list.append(np.array(slab, dtype=np.int64))
        offset += 8
    return np.vstack(vertex_list), np.vstack(face_list)




def cylinder_room_mesh(cylinders=CYLINDERS, height=3., segments=64):
    """L-room mesh plus lateral tube meshes for the pillars."""
    vertices, faces = l_room_mesh(height)
    vertex_list, face_list = [vertices], [faces]
    offset = len(vertices)
    for cx, cy, radius in cylinders:
        angles = 2 * math.pi * np.arange(segments) / segments
        ring = np.column_stack([
            cx + radius * np.cos(angles), cy + radius * np.sin(angles),
        ])
        bottom = np.column_stack([ring, np.zeros(segments)])
        top = np.column_stack([ring, np.full(segments, height)])
        vertex_list.append(np.vstack([bottom, top]))
        tube = []
        for i in range(segments):
            j = (i + 1) % segments
            a, b = offset + i, offset + j
            c, d = offset + segments + j, offset + segments + i
            tube += [(a, b, c), (a, c, d)]
        face_list.append(np.array(tube, dtype=np.int64))
        offset += 2 * segments
    return np.vstack(vertex_list), np.vstack(face_list)


# Keep in sync with acousticsim.core.scenes.THIN_PILLAR_POSITIONS / _RADII.
THIN_PILLAR_POSITIONS = (
    (0.70, 0.70), (1.44, 0.70), (2.18, 0.70), (2.92, 0.70), (3.66, 0.70),
    (4.40, 0.70), (5.14, 0.70),
    (1.81, 1.44), (2.55, 1.44), (3.29, 1.44), (4.03, 1.44), (4.77, 1.44),
    (5.51, 1.44),
    (0.70, 2.18), (2.92, 2.18), (3.66, 2.18), (4.40, 2.18), (5.14, 2.18),
    (1.07, 2.92), (1.81, 2.92), (4.03, 2.92), (4.77, 2.92), (5.51, 2.92),
    (5.51, 4.40),
    (3.66, 5.14), (4.40, 5.14),
    (4.03, 5.88), (4.77, 5.88), (5.51, 5.88),
)


def thin_pillar_mesh(radius):
    cylinders = tuple((x, y, radius) for x, y in THIN_PILLAR_POSITIONS)
    return cylinder_room_mesh(cylinders, segments=32)


MESH_BUILDERS = {
    "rectangle": lambda: box_mesh(BOX_DIMENSIONS),
    "combined-rectangles": l_room_mesh,
    "cylinder-room": cylinder_room_mesh,
    **{
        f"thin-pillar-r{round(radius * 100):02d}":
            (lambda radius=radius: thin_pillar_mesh(radius))
        for radius in THIN_PILLAR_RADII
    },
    "baffle-room": baffle_room_mesh,
    "sphere": sphere_mesh,
}


def write_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = [
        "ply", "format ascii 1.0",
        f"element vertex {len(vertices)}",
        "property float x", "property float y", "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices", "end_header",
    ]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
    lines += [f"3 {a} {b} {c}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_scenes(scene_dir: Path) -> dict[str, Path]:
    scene_dir.mkdir(parents=True, exist_ok=True)
    xml_paths = {}
    for room in ROOMS:
        vertices, faces = MESH_BUILDERS[room["id"]]()
        ply_path = scene_dir / f"{room['id']}.ply"
        write_ply(ply_path, vertices, faces)
        xml_path = scene_dir / f"{room['id']}.xml"
        xml_path.write_text(
            XML_TEMPLATE.format(ply_file=ply_path.resolve()), encoding="utf-8",
        )
        xml_paths[room["id"]] = xml_path
        print(f"{room['id']}: {len(vertices)} vertices, {len(faces)} faces -> {xml_path}")
    return xml_paths


def acoustix_conductivity(scene, amplitude_reflection: float) -> float:
    """AcoustiX reflectivity -> conductivity mapping (simu_utils, no +10 bias)."""
    from sionna import DIELECTRIC_PERMITTIVITY_VACUUM
    imag_eta = (math.log(2 / (1 - amplitude_reflection) - 1) / 2) ** 2
    return float(
        imag_eta * 2 * math.pi * scene.frequency.numpy()
        * DIELECTRIC_PERMITTIVITY_VACUUM
    )


def compute_room_paths(xml_path: Path, source, rx_positions, settings) -> list[dict]:
    """Ray trace one room; returns per-receiver sorted distances/amplitudes."""
    from sionna import SPEED_OF_LIGHT
    from sionna.rt import (
        LambertianPattern, PlanarArray, RadioMaterial, Receiver, Transmitter,
        load_scene,
    )

    scene = load_scene(str(xml_path))
    scene.frequency = 17.9e9
    scene.synthetic_array = True
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=.1, horizontal_spacing=.1,
        pattern="iso", polarization="V",
    )
    scene.rx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=.1, horizontal_spacing=.1,
        pattern="iso", polarization="cross",
    )
    scene.add(Transmitter(name="tx", position=list(source)))
    for index, position in enumerate(rx_positions):
        scene.add(Receiver(
            name=f"rx-{index}", position=list(position), orientation=[0, 0, 0],
        ))

    material = RadioMaterial(
        "gswall",
        relative_permittivity=1.,
        conductivity=acoustix_conductivity(scene, AMPLITUDE_REFLECTION),
        scattering_coefficient=.6 if settings["scattering"] else 0.,
        scattering_pattern=LambertianPattern(),
    )
    scene.add(material)
    for name in scene.objects:
        scene.get(name).radio_material = material

    paths = scene.compute_paths(
        max_depth=settings["maxDepth"],
        num_samples=settings["numSamples"],
        los=True,
        reflection=True,
        diffraction=False,
        scattering=settings["scattering"],
        scat_keep_prob=settings["scatKeepProb"],
        scat_random_phases=False,
    )
    paths.normalize_delays = False

    mask = paths.mask.numpy()[0]
    tau = paths.tau.numpy()[0]
    amplitude_all = np.real(paths.a.numpy()[0])
    # objects: [max_depth, num_rx, num_tx, max_num_paths], -1-padded ->
    # the number of valid entries per path is its reflection order.
    bounces_all = (paths.objects.numpy() >= 0).sum(0)
    # [max_depth, num_rx, num_tx, max_num_paths, 3] reflection vertices; a
    # specular point landing exactly on a shared edge of two coplanar
    # triangles is reported once per triangle -> deduplicate identical
    # (delay, vertex-sequence) paths (commuting reflection pairs share the
    # delay but not the vertices, so they are kept).
    vertices_all = paths.vertices.numpy()
    results = []
    for index in range(len(rx_positions)):
        rx_tau = tau[index, 0]
        valid = np.where(mask[index, 0] & np.isfinite(rx_tau) & (rx_tau > 0))[0]
        seen, keep = set(), []
        for path_index in valid:
            key = (
                round(float(rx_tau[path_index]) * SPEED_OF_LIGHT, 6),
                tuple(np.round(
                    vertices_all[:, index, 0, path_index, :].ravel(), 5,
                ).tolist()),
            )
            if key in seen:
                continue
            seen.add(key)
            keep.append(path_index)
        if len(keep) != len(valid):
            print(f"  受音点{index}: 三角形共有エッジ上の重複経路 "
                  f"{len(valid) - len(keep)} 本を除去")
        valid = np.array(keep, dtype=np.int64)
        distances = rx_tau[valid] * SPEED_OF_LIGHT
        amplitude = amplitude_all[index, :, 0, 0, :, 0]
        amplitude = (
            np.sqrt((amplitude ** 2).sum(0)) * np.sign(amplitude[0])
        )[valid]
        bounces = bounces_all[index, 0][valid]
        order = np.argsort(distances)
        results.append({
            "distances": distances[order],
            "amplitudes": amplitude[order],
            "orders": bounces[order],
        })
    return results


def synthesize_ir(distances, amplitudes, settings, rng) -> np.ndarray:
    """AcoustiX IR synthesis (simu_utils.ir_simulation) with mode switches."""
    try:
        from simu_utils import ir_kernel
    except ImportError:
        # AcoustiX repository unavailable: reproduce simu_utils.ir_kernel
        # (sinc mode) locally; only Sionna itself is required for tracing.
        def ir_kernel(x, frequency=100, decay=3, kernal_type="sinc"):
            argument = frequency * np.pi * x
            return np.where(x == 0, 1., np.sin(argument) / (decay * argument))

    fs = settings["sampleRate"]
    speed = settings["speedOfSound"]
    ir_len = int(round(fs * settings["irSeconds"]))
    x = np.linspace(-10, 10, ir_len * 2)
    template = ir_kernel(x, frequency=40, decay=.25)[ir_len:]
    template = template / np.max(template)
    spectrum = np.zeros(ir_len, dtype=np.complex128)
    shift = distances / speed * fs
    keep = (shift > 0) & (shift < ir_len)
    shift, gains = shift[keep], np.abs(amplitudes[keep]) * 1000
    for index, (delay, gain) in enumerate(zip(shift, gains)):
        if index == 0:
            delay = np.ceil(delay)
        elif settings["randomSign"]:
            gain = gain * rng.choice([-1., 1.])
        spectrum += gain * np.exp(
            -2j * np.pi / ir_len * np.arange(ir_len) * delay
        ) * np.exp(-delay * settings["attnPerSample"])
    ir = np.real(np.fft.ifft(spectrum * np.fft.fft(template[:ir_len])))
    if settings["noise"]:
        ir = ir + settings["noise"] * rng.standard_normal(ir_len)
    return ir


def _mode_payload(traced: dict, settings, rng) -> dict:
    distances = traced["distances"]
    ir = synthesize_ir(distances, traced["amplitudes"], settings, rng)
    return {
        "paths": len(distances),
        "arrivalTimesMs": (distances / settings["speedOfSound"] * 1000).tolist(),
        "amplitudes": traced["amplitudes"].tolist(),
        "ir": ir.tolist(),
    }


def _order_arrivals_ms(distances, orders, speed, max_order) -> list[float | None]:
    """Earliest arrival time (ms) per reflection order 0..max_order."""
    times = distances / speed * 1000
    arrivals = []
    for order in range(max_order + 1):
        selected = times[orders == order]
        arrivals.append(round(float(selected.min()), 4) if len(selected) else None)
    return arrivals


def _ideal_order_arrivals_ms(source, receiver, dimensions, speed, max_order):
    """Earliest image-source arrival (ms) per order 0..max_order in a box.

    Shoebox lattice: per axis the images sit at 2*m*L + s (|2m| wall hits)
    and 2*m*L - s (|2m - 1| wall hits); a path's order is the sum over axes.
    """
    axis_images = []
    for axis in range(3):
        options = []
        for m in range(-max_order, max_order + 1):
            for sign, count in ((1, abs(2 * m)), (-1, abs(2 * m - 1))):
                if count <= max_order:
                    options.append(
                        (2 * m * dimensions[axis] + sign * source[axis], count)
                    )
        axis_images.append(options)
    best = [math.inf] * (max_order + 1)
    for (x, cx), (y, cy), (z, cz) in itertools.product(*axis_images):
        total = cx + cy + cz
        if total <= max_order:
            distance = float(np.linalg.norm(np.array([x, y, z]) - receiver))
            best[total] = min(best[total], distance)
    return [round(b / speed * 1000, 4) for b in best]


def tof_sweep(room: dict, xml_path: Path) -> dict:
    source = np.asarray(room["source"], dtype=np.float64)
    directions = []
    for spec in TOF_DIRECTIONS:
        unit = np.asarray(spec["target"], dtype=np.float64) - source
        unit /= np.linalg.norm(unit)
        directions.append({"label": spec["label"], "unit": unit})
    positions = [
        source + distance * direction["unit"]
        for direction in directions
        for distance in TOF_DISTANCES
    ]
    traced = compute_room_paths(xml_path, room["source"], positions, MATCHED_SETTINGS)
    speed = MATCHED_SETTINGS["speedOfSound"]
    orders_ms = [
        [[None] * len(TOF_DISTANCES) for _ in directions]
        for _ in range(TOF_MAX_ORDER + 1)
    ]
    ideal_ms = [
        [[None] * len(TOF_DISTANCES) for _ in directions]
        for _ in range(TOF_MAX_ORDER + 1)
    ]
    for d_index, direction in enumerate(directions):
        for r_index, distance in enumerate(TOF_DISTANCES):
            result = traced[d_index * len(TOF_DISTANCES) + r_index]
            arrivals = _order_arrivals_ms(
                result["distances"], result["orders"], speed, TOF_MAX_ORDER,
            )
            receiver = source + distance * direction["unit"]
            ideal = _ideal_order_arrivals_ms(
                source, receiver, BOX_DIMENSIONS, speed, TOF_MAX_ORDER,
            )
            for order in range(TOF_MAX_ORDER + 1):
                orders_ms[order][d_index][r_index] = arrivals[order]
                ideal_ms[order][d_index][r_index] = ideal[order]
    print(
        f"TOF sweep ({room['id']}): {len(directions)} bearings x "
        f"{len(TOF_DISTANCES)} distances = {len(positions)} receivers, "
        f"orders 0-{TOF_MAX_ORDER}"
    )
    return {
        "roomId": room["id"],
        "roomLabel": room["label"],
        "source": list(room["source"]),
        "directions": [
            {"label": d["label"], "unit": d["unit"].tolist()} for d in directions
        ],
        "distancesM": list(TOF_DISTANCES),
        "speedOfSound": speed,
        "maxOrder": TOF_MAX_ORDER,
        "ordersMs": orders_ms,
        "idealOrdersMs": ideal_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustix-dir", default=None,
                        help="AcoustiX repo (optional; only for simu_utils.ir_kernel)")
    parser.add_argument("--scene-dir", default=None,
                        help="where to write ply/xml (default <acoustix-dir>/scene/gs-rooms)")
    parser.add_argument("--num-samples", type=int, default=200_000,
                        help="ray samples for the matched mode")
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="results/acoustix-room-results.json")
    args = parser.parse_args()

    acoustix_dir = Path(args.acoustix_dir).resolve() if args.acoustix_dir else None
    scene_dir = (
        Path(args.scene_dir) if args.scene_dir
        else (acoustix_dir / "scene" / "gs-rooms" if acoustix_dir
              else Path("results") / "acoustix-scenes")
    )
    xml_paths = generate_scenes(scene_dir)
    if args.geometry_only:
        return

    if acoustix_dir is not None:
        sys.path.insert(0, str(acoustix_dir))
    matched_settings = {**MATCHED_SETTINGS, "numSamples": args.num_samples}
    rng = np.random.default_rng(args.seed)
    rooms = []
    for room in ROOMS:
        xml_path = xml_paths[room["id"]]
        entry = {
            **{k: room[k] for k in ("id", "label", "description")},
            "source": list(room["source"]),
            "receiver": list(room["receiver"]),
        }
        for key, settings in (("matched", matched_settings), ("standard", STANDARD_SETTINGS)):
            traced = compute_room_paths(
                xml_path, room["source"], [room["receiver"]], settings,
            )[0]
            entry[key] = _mode_payload(traced, settings, rng)
            print(
                f"{room['id']} [{key}]: {entry[key]['paths']} paths, "
                f"direct {min(entry[key]['arrivalTimesMs']):.2f} ms"
            )
        rooms.append(entry)

    sweep_room = next(room for room in ROOMS if room["id"] == TOF_ROOM_ID)
    sweep = tof_sweep(sweep_room, xml_paths[TOF_ROOM_ID])

    bundle = {
        "schemaVersion": 4,
        "engine": "AcoustiX (Sionna RT)",
        "config": {
            "matched": matched_settings,
            "standard": STANDARD_SETTINGS,
            "sampleRate": SAMPLE_RATE,
            "irSeconds": IR_SECONDS,
            "amplitudeReflection": AMPLITUDE_REFLECTION,
            "airAbsorption": AIR_ABSORPTION,
        },
        "rooms": rooms,
        "tofSweep": sweep,
    }
    output = Path(args.output)
    output.write_text(json.dumps(bundle), encoding="utf-8")
    print(f"AcoustiX results -> {output}")


if __name__ == "__main__":
    main()
