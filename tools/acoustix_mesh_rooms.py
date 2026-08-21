"""Run AcoustiX (Sionna RT) on meshes reconstructed from 3D Gaussian splats.

Reads a manifest written by ``python -m acousticsim.report.mesh_comparison
--export-meshes`` (scene id/label, PLY path, source, receiver), builds a
Mitsuba XML per scene, ray traces it with the aligned ("matched") AcoustiX
settings from ``acoustix_rooms.py`` and synthesizes the impulse responses.

Runs inside the dedicated ``acoustix`` conda environment (modified Sionna);
unlike ``acoustix_rooms.py`` it does not need the AcoustiX repository —
the IR template kernel (``simu_utils.ir_kernel``, a one-sided wide sinc) is
reproduced locally.

    conda run -n acoustix python tools/acoustix_mesh_rooms.py \
      --manifest results/mesh-scenes/manifest.json --output results/acoustix-mesh-results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from acoustix_rooms import (
    MATCHED_SETTINGS, XML_TEMPLATE, _order_arrivals_ms, compute_room_paths,
)


def ir_kernel(x: np.ndarray, frequency: float = 40., decay: float = .25) -> np.ndarray:
    """AcoustiX simu_utils.ir_kernel (sinc mode), reproduced locally."""
    argument = frequency * np.pi * x
    return np.where(x == 0, 1., np.sin(argument) / (decay * argument))


def synthesize_ir(distances, amplitudes, settings) -> np.ndarray:
    """AcoustiX matched-mode IR synthesis (no noise, no random signs)."""
    fs = settings["sampleRate"]
    ir_len = int(round(fs * settings["irSeconds"]))
    x = np.linspace(-10, 10, ir_len * 2)
    template = ir_kernel(x)[ir_len:]
    template = template / np.max(template)
    spectrum = np.zeros(ir_len, dtype=np.complex128)
    shift = distances / settings["speedOfSound"] * fs
    keep = (shift > 0) & (shift < ir_len)
    shift, gains = shift[keep], np.abs(amplitudes[keep]) * 1000
    for index, (delay, gain) in enumerate(zip(shift, gains)):
        if index == 0:
            delay = np.ceil(delay)
        spectrum += gain * np.exp(
            -2j * np.pi / ir_len * np.arange(ir_len) * delay
        ) * np.exp(-delay * settings["attnPerSample"])
    return np.real(np.fft.ifft(spectrum * np.fft.fft(template[:ir_len])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True,
                        help="mesh manifest from acousticsim.report.mesh_comparison --export-meshes")
    parser.add_argument("--num-samples", type=int,
                        default=MATCHED_SETTINGS["numSamples"])
    parser.add_argument("--output", default="results/acoustix-mesh-results.json")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    settings = {**MATCHED_SETTINGS, "numSamples": args.num_samples}
    scenes = []
    for scene in manifest["scenes"]:
        ply_path = Path(scene["ply"]).resolve()
        xml_path = ply_path.with_suffix(".xml")
        xml_path.write_text(
            XML_TEMPLATE.format(ply_file=ply_path), encoding="utf-8",
        )
        traced = compute_room_paths(
            xml_path, scene["source"], [scene["receiver"]], settings,
        )[0]
        ir = synthesize_ir(traced["distances"], traced["amplitudes"], settings)
        arrivals = (
            traced["distances"] / settings["speedOfSound"] * 1000
        ).tolist()
        scenes.append({
            "id": scene["id"],
            "label": scene["label"],
            "source": list(scene["source"]),
            "receiver": list(scene["receiver"]),
            "paths": len(traced["distances"]),
            "arrivalTimesMs": arrivals,
            "amplitudes": traced["amplitudes"].tolist(),
            "orderArrivalsMs": _order_arrivals_ms(
                traced["distances"], traced["orders"],
                settings["speedOfSound"], settings["maxDepth"],
            ),
            "ir": ir.tolist(),
        })
        direct = f"{min(arrivals):.2f} ms" if arrivals else "—（経路なし）"
        print(f"{scene['id']}: {len(traced['distances'])} paths, direct {direct}")

    bundle = {
        "schemaVersion": 1,
        "engine": "AcoustiX (Sionna RT) on reconstructed meshes",
        "config": settings,
        "meshManifest": manifest["config"],
        "scenes": scenes,
    }
    Path(args.output).write_text(json.dumps(bundle), encoding="utf-8")
    print(f"AcoustiX mesh results -> {args.output}")


if __name__ == "__main__":
    main()
