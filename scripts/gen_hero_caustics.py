"""Generate the caustic still life and pool assets with Blender --background --python."""

from math import cos, sin, tau
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/hero_caustics"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ROOT / "renders/hero_caustics").mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # The profile runs from the underside up to the lip and back down the bowl.
    goblet = [
        (0, 0.023),
        (0.32, 0.023),
        (0.48, 0.002),
        (0.512, 0.002),
        (0.528, 0.019),
        (0.525, 0.045),
        (0.503, 0.056),
        (0.35, 0.065),
        (0.158, 0.098),
        (0.09, 0.142),
        (0.055, 0.212),
        (0.043, 0.33),
        (0.038, 0.67),
        (0.042, 0.885),
        (0.051, 0.956),
        (0.084, 1.022),
        (0.162, 1.064),
        (0.325, 1.112),
        (0.465, 1.187),
        (0.58, 1.307),
        (0.647, 1.476),
        (0.666, 1.646),
        (0.638, 1.866),
        (0.577, 2.107),
        (0.495, 2.367),
        (0.489, 2.418),
        (0.492, 2.434),
        (0.484, 2.442),
        (0.469, 2.439),
        (0.466, 2.426),
        (0.472, 2.374),
        (0.54, 2.1),
        (0.598, 1.864),
        (0.628, 1.642),
        (0.6, 1.497),
        (0.525, 1.371),
        (0.4, 1.317),
        (0.29, 1.295),
        (0.15, 1.288),
        (0, 1.28),
    ]
    lathe("goblet", goblet, closed=False)
    bangle = [
        (0.503 + 0.173 * cos(i * tau / 32), 0.19 + 0.189 * sin(i * tau / 32))
        for i in range(32)
    ]
    lathe("bangle", bangle, closed=True)
    brilliant()
    water()
    handrail()
    stone_texture()
    tile_texture()


def export(name, vertices, faces, *, smooth=True, closed=True):
    if closed:
        # Each directed edge must have a unique, oppositely wound partner.
        edges = {(a, b) for f in faces for a, b in zip(f, f[1:] + f[:1])}
        assert len(edges) == sum(map(len, faces)), name
        assert all((b, a) in edges for a, b in edges), name
    if not smooth:
        # PLY stores just one normal per vertex; separate the facets at their seams.
        flat_vertices, flat_faces = [], []
        for face in faces:
            start = len(flat_vertices)
            flat_vertices.extend(vertices[i] for i in face)
            flat_faces.append(tuple(range(start, start + len(face))))
        vertices, faces = flat_vertices, flat_faces
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    assert not mesh.validate(), name
    mesh.update()
    if closed:
        volume = sum(p.center.dot(p.normal) * p.area for p in mesh.polygons) / 3
        assert volume > 0, (name, volume)
    for face in mesh.polygons:
        face.use_smooth = smooth
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.select_set(True)
    status = bpy.ops.wm.ply_export(
        filepath=str(ASSETS / f"{name}.ply"),
        export_selected_objects=True,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
        export_normals=True,
        export_uv=False,
        export_triangulated_mesh=True,
        ascii_format=False,
    )
    assert "FINISHED" in status
    obj.select_set(False)


def lathe(name, profile, *, closed):
    # Chaikin corner cutting keeps the inner wall inside the outer one at the rim.
    for _ in range(3):
        pairs = zip(profile, profile[1:] + (profile[:1] if closed else []))
        curve = [
            ((1 - t) * r + t * s, (1 - t) * z + t * h)
            for (r, z), (s, h) in pairs
            for t in (0.25, 0.75)
        ]
        profile = curve if closed else [profile[0], *curve, profile[-1]]
    steps = 192
    verts, rows, faces = [], [], []
    for radius, z in profile:
        if not radius:
            rows.append([len(verts)] * steps)
            verts.append((0, 0, z))
        else:
            rows.append(list(range(len(verts), len(verts) + steps)))
            verts.extend(
                (radius * cos(tau * i / steps), radius * sin(tau * i / steps), z)
                for i in range(steps)
            )
    for a, b in zip(rows, rows[1:] + (rows[:1] if closed else [])):
        for i in range(steps):
            faces.append(tuple(dict.fromkeys((a[i - 1], a[i], b[i], b[i - 1]))))
    export(name, verts, faces)


def brilliant():
    steps = 10
    vertices, faces = [], []
    for radius, z, offset in [
        (0.042, 0.002, 0),
        (0.332, 0.218, 0.5),
        (0.599, 0.433, 0),
        (0.6, 0.467, 0),
        (0.502, 0.588, 0.5),
        (0.318, 0.673, 0),
    ]:
        for i in range(steps):
            t = (i + offset) * tau / steps
            vertices.append((radius * cos(t), radius * sin(t), z))
    faces.append(tuple(reversed(range(steps))))
    faces.append(tuple(range(steps * 5, steps * 6)))
    for layer in range(5):
        for i in range(steps):
            a = steps * layer + i
            b = steps * layer + (i + 1) % steps
            c, d = b + steps, a + steps
            if layer == 2:
                faces.append((a, b, c, d))
            elif layer in (0, 3):
                faces.extend([(a, b, d), (b, c, d)])
            else:
                faces.extend([(a, b, c), (a, c, d)])
    export("brilliant", vertices, faces, smooth=False)


def handrail():
    # Sweep a round tube through the elbow from the pool wall to the surface.
    path = [(0, 0, 0), (0.14, 0, 0)]
    for i in range(1, 21):
        angle = i * tau / 80
        path.append((0.14 + 0.16 * sin(angle), 0.16 * (1 - cos(angle)), angle))
    path.append((0.30, 2.12, tau / 4))
    vertices, faces = [], []
    segments = 32
    for j, (x, z, angle) in enumerate(path):
        for i in range(segments):
            a = i * tau / segments
            d = 0.037 * sin(a)
            vertices.append((x - d * sin(angle), 0.037 * cos(a), z + d * cos(angle)))
            if j:
                p = (j - 1) * segments + i
                q = (j - 1) * segments + (i + 1) % segments
                faces.append((p, q, q + segments, p + segments))
    export("rail", vertices, faces, closed=False)


def water():
    n = 128
    waves = [
        (0.034, 0.98, 0.15),
        (0.028, 0.87, 1.71),
        (0.018, 0.65, 0.91),
        (0.016, 0.63, 2.33),
        (0.009, 0.49, 2.82),
        (0.005, 0.42, 1.14),
        (0.012, 0.69, 3.78),
        (0.022, 1.1, 4.65),
    ]
    vertices, faces = [], []
    for j in range(n + 1):
        for i in range(n + 1):
            x, y = 6.4 * (i / n - 0.5), 6.4 * (j / n - 0.5)
            z = sum(
                h * sin(tau * (x * cos(a) + y * sin(a)) / w + 3 * a)
                for h, w, a in waves
            )
            vertices.append((x, y, z))
            if i and j:
                k = len(vertices) - 1
                faces.append((k - n - 2, k - n - 1, k, k - 1))
    export("ripples", vertices, faces, closed=False)


def texture(name, rgb):
    h, w, _ = rgb.shape
    image = bpy.data.images.new(name, width=w, height=h, alpha=False)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0, 1)
    image.pixels.foreach_set(rgba.ravel())
    image.filepath_raw = str(ASSETS / f"{name}.png")
    image.file_format = "PNG"
    image.save()


def stone_texture():
    n = 1536
    rng = np.random.default_rng(42)
    y, x = np.mgrid[:n, :n] / n

    def noise(scale):
        field = rng.normal(size=(scale, scale))

        def weights(t):
            a = t * scale
            i = a.astype(int)
            f = a - i
            return i, (i + 1) % scale, f * f * (3 - 2 * f)

        i, ii, fx = weights(x)
        j, jj, fy = weights(y)
        return (1 - fy) * ((1 - fx) * field[j, i] + fx * field[j, ii]) + fy * (
            (1 - fx) * field[jj, i] + fx * field[jj, ii]
        )

    grain = sum(noise(3 * 2**i) * 0.59**i for i in range(9))
    vein = np.abs(np.sin(tau * (2 * x - 3 * y + 0.20 * grain)))
    value = 0.58 + grain * 0.039 + 0.014 * noise(440) + rng.normal(0, 0.016, x.shape)
    value -= 0.078 * np.exp(-vein * 19) + 0.049 * np.exp(-vein * 140)
    texture("travertine", value[..., None] * [1.08, 0.993, 0.887])


def tile_texture():
    rng = np.random.default_rng(75)
    n = 1024
    y, x = np.mgrid[:n, :n]
    cell = 64
    edge = np.minimum.reduce(
        [x % cell, y % cell, cell - 1 - x % cell, cell - 1 - y % cell]
    )
    variation = rng.uniform(0.87, 1.06, (16, 16))[y // cell, x // cell]
    color = variation[..., None] * [0.43, 0.76, 0.82]
    color[edge < 3] *= 0.86
    color[edge < 1] = [0.15, 0.34, 0.41]
    color += rng.normal(0, 0.012, (n, n, 1))
    texture("lagoon", color)


if __name__ == "__main__":
    main()
