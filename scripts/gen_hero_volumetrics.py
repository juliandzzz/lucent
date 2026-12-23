"""Prepare Šibenik for volumetric lighting. Run with python3 and NumPy.

The source PLY merges masonry, window panes and ornament into one mesh.
Only the planar glazing is removed. Keep the leadwork as real occluders.

CC0 sky and masonry:
https://polyhaven.com/a/kloppenheim_06_puresky (2K HDR)
https://polyhaven.com/a/stone_wall_04 (1K diffuse JPG)
"""

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/meshes/sibenik.ply"
OUT = ROOT / "assets/hero_volumetrics"


def main() -> None:
    with SOURCE.open("rb") as stream:
        header, marker, _ = stream.read(1024).partition(b"end_header\n")
        if not marker or b"format binary_little_endian" not in header:
            raise ValueError("Expected the Blender Šibenik binary PLY")
        stream.seek(len(header) + len(marker))
        vertices = np.fromfile(stream, "<f4", 74055 * 8).reshape(-1, 8)
        faces = np.fromfile(stream, [("n", "u1"), ("idx", "<u4", (3,))])
        if len(faces) != 75284 or not np.all(faces["n"] == 3):
            raise ValueError("Unexpected Šibenik topology")

    # Match the scene transform: the original nave is Z-up and 10° off-axis.
    angle = np.deg2rad(10)
    c, s = np.cos(angle), np.sin(angle)
    aligned = vertices[:, :3] @ [[c, 0, -s], [-s, 0, -c], [0, 1, 0]]
    indices = faces["idx"]
    triangles = aligned[indices]
    x, y, z = triangles.mean(axis=1).T
    constant_uv = np.ptp(vertices[indices, 6:], axis=1).max(axis=1) < 1e-4
    clerestory = np.abs(np.abs(z) - 4.013) < 0.001
    rose = np.abs(x + 19.761) < 0.001
    glass = constant_uv & (clerestory | rose)
    if glass.sum() != 2105:
        raise ValueError("Window planes no longer match the source mesh")

    # Assign the repeating blocks to the broad wall planes and barrel vault,
    # not across the sculpted arcades, window mullions or ribs.
    gable = np.abs(x + 19.511) < 0.001
    sides = np.abs(np.abs(z) - 3.683) < 0.001
    aisles = np.abs(np.abs(z) - 8.197) < 0.001
    vault = (y > 0.32) & (np.abs(z) < 3.7) & (x < 3.6) & (x > -19.5)
    masonry = gable | sides | aisles | vault

    OUT.mkdir(parents=True, exist_ok=True)
    for name, mask in [("sibenik_open", masonry), ("sibenik_carvings", ~masonry)]:
        subset = faces[mask & ~glass]
        ids, inverse = np.unique(subset["idx"], return_inverse=True)
        subset["idx"] = inverse.reshape(-1, 3)
        preamble = header.replace(b"vertex 74055", f"vertex {len(ids)}".encode())
        preamble = preamble.replace(b"face 75284", f"face {len(subset)}".encode())
        with (OUT / f"{name}.ply").open("wb") as stream:
            stream.write(preamble + marker)
            vertices[ids].tofile(stream)
            subset.tofile(stream)


if __name__ == "__main__":
    main()
