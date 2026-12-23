"""Bake Nikon still-life citrus (Python 3, NumPy, Pillow and SciPy).

Run `python3 scripts/gen_mandarins.py` from the checkout. Mesh coordinates are
in equatorial radii; all parts share a table-level origin. UVs below are image
coordinates, including the sign of the green normal channel in Metal.
"""

from pathlib import Path

import numpy as np
from numpy import cos, exp, pi, sin
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parents[1] / "assets/hero_optics"
TILE = 640
GUTTER = 5
TILT = np.deg2rad(-17)
UP = np.array([0.0, 1.0, 0.0])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    parts, bottom = make_body()
    write_ply("body", parts)
    make_foliage(bottom)
    peel_maps()
    leaf_maps()


def make_foliage(bottom):
    joint = make_crown(bottom)
    # Headings are local to the fruit, before its Y rotation in the scene.
    blade("left", joint, -14, 1.53, -32, 0.14)
    blade("right", joint, 172, 1.45, 54, -0.07)
    blade("back", joint, 183, 1.22, 38, 0.07)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def noise(p, frequency, seed):
    field = np.random.default_rng(seed).standard_normal((48, 48, 48)).astype(np.float32)
    return map_coordinates(
        field, np.moveaxis(p * frequency, -1, 0), mode="grid-wrap", order=3
    )


def grid(cols, rows):
    return np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))


def patch(p, uv):
    rows, cols = p.shape[:2]
    i = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
    triangles = i[:, None, None] + np.array([[0, 1, cols], [1, cols + 1, cols]])
    return p.reshape(-1, 3), uv.reshape(-1, 2), triangles.reshape(-1, 3)


def write_ply(name, parts):
    xyz, uv, faces = zip(*parts)
    p = np.concatenate(xyz)
    st = np.concatenate(uv)
    st[:, 1] = 1 - st[:, 1]  # mesh_loader flips PLY V on import.
    offsets = np.cumsum([0] + [len(points) for points in xyz[:-1]])
    tri = np.concatenate([t + offset for t, offset in zip(faces, offsets)])
    # Weld the shading normals across UV chart boundaries, not the UVs.
    _, shared = np.unique(p.round(8), axis=0, return_inverse=True)
    shared = shared.ravel()
    a, b, c = p[tri].transpose(1, 0, 2)
    face_normal = np.cross(b - a, c - a)
    normal = np.zeros_like(p)
    for corner in tri.T:
        np.add.at(normal, shared[corner], face_normal)
    vertices = np.column_stack((p, unit(normal[shared]), st)).astype("<f4")
    assert np.isfinite(vertices).all() and np.all(
        np.linalg.norm(face_normal, axis=1) > 1e-12
    )
    u, v, w = st[tri].transpose(1, 0, 2)
    assert np.all(np.abs(np.linalg.det(np.stack([v - u, w - u], axis=1))) > 1e-12)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(p)}"]
    header.extend(
        f"property float {k}" for k in ["x", "y", "z", "nx", "ny", "nz", "u", "v"]
    )
    header.extend(
        [
            f"element face {len(tri)}",
            "property list uchar int vertex_indices",
            "end_header",
            "",
        ]
    )
    records = np.empty(len(tri), dtype=[("count", "u1"), ("indices", "<i4", 3)])
    records["count"] = 3
    records["indices"] = tri
    with (OUT / f"mandarin_{name}.ply").open("wb") as f:
        f.write("\n".join(header).encode("ascii"))
        vertices.tofile(f)
        records.tofile(f)


def direction(face, u, v):
    # Six equiangular cubemap charts: no poles, no collapsed triangles.
    x = np.tan((u - 0.5) * pi / 2)
    y = np.tan((v - 0.5) * pi / 2)
    s = 1 if face < 3 else -1
    return np.roll(
        unit(np.stack((x * s, y, np.full_like(x, s)), -1)), face % 3, axis=-1
    )


def shape(d):
    x, y, z = np.moveaxis(d, -1, 0)
    r = np.hypot(x, z)
    a = np.arctan2(z, x)
    flutes = cos(10 * a + 1.35 * sin(3 * a + 0.5) + 0.64 * y)
    grooves = ((1 - flutes) * 0.5) ** 3
    shoulder = exp(-(((r - 0.27) / 0.23) ** 2)) * np.minimum(1, r * 10)
    radial = (
        1
        + 0.071 * y * y
        + 0.011 * sin(3 * a + y)
        + 0.006 * cos(5 * a - 1.8 * y)
        + (0.005 + 0.009 * y * y) * flutes
        + 0.016 * y * cos(a + 0.8)
    )
    pit = 0.123 * exp(-((r / 0.215) ** 2)) + 0.046 * exp(-((r / 0.075) ** 2))
    navel = 0.078 * exp(-((r / 0.28) ** 2)) + 0.06 * exp(-((r / 0.08) ** 2))
    h = (
        0.86 * y * (1 + 0.09 * r * r)
        + np.where(y > 0, -pit, navel)
        - 0.024 * y * grooves * shoulder
    )
    h += 0.009 * sin(3 * a + 0.7) * r * y + 0.014 * x * z
    p = np.stack((radial * x * 1.013, h, radial * z * 0.987), -1)
    ripple = (
        0.0038 * noise(d, 5, 120)
        + 0.0019 * noise(d, 15, 121)
        + 0.00092 * noise(d, 37, 122)
    )
    return p + d * ripple[..., None]


def tilt(p):
    return p @ np.array(
        [[1.0, 0, 0], [0, cos(TILT), sin(TILT)], [0, -sin(TILT), cos(TILT)]]
    )


def make_body():
    u, v = grid(113, 113)
    parts = []
    for face in range(6):
        p = tilt(shape(direction(face, u, v)))
        uv = (
            np.stack((u, v), -1) * (1 - 2 * GUTTER / TILE)
            + GUTTER / TILE
            + [face % 3, face // 3]
        ) / [3, 2]
        parts.append(patch(p, uv))
    bottom = min(p[:, 1].min() for p, _, _ in parts)
    for p, _, _ in parts:
        p[:, 1] -= bottom
    return parts, bottom


def make_crown(bottom):
    # Sepals and stem share a scalloped ring at the fleshy receptacle.
    u, t = grid(161, 65)
    a = -2 * pi * u
    node = exp(-(((t - 0.75 - 0.019 * sin(2 * a)) / 0.067) ** 2))
    collar = (1 + 0.057 * cos(5 * a + 0.28 * sin(3 * a))) * exp(-((t / 0.158) ** 2))
    radius = 0.024 - 0.007 * t + 0.033 * collar + 0.011 * node
    ridges = (
        0.064 * sin(7 * a - 3 * t)
        + 0.038 * sin(13 * a + 5 * t)
        + 0.04 * sin(3 * a + 17 * t)
    )
    radius *= 1 + ridges * np.minimum(t * 7, 1)
    radius += 0.0011 * noise(np.stack((cos(a), sin(a), t * 6), -1), 2.4, 48)
    offset = np.stack((cos(a), np.zeros_like(a), sin(a)), -1)
    p = stalk_axis(t) + radius[..., None] * offset
    # Cut obliquely just beyond the leaf node. Keep a jagged raised bark rim.
    p[..., 1] += t**12 * (
        0.005 * cos(a + 0.4) + 0.0013 * sin(5 * a) + 0.0007 * cos(13 * a)
    )
    stem = patch(tilt(p) - bottom * UP, np.stack((u, 0.48 + 0.395 * t), -1))
    sepals = calyx(p[0, ::-1], bottom)
    snip = cut_end(p[-1], bottom)
    write_ply("crown", [sepals, stem, *snip])
    crown_maps()
    return tilt(stalk_axis(0.75)) - bottom * UP


def stalk_axis(t):
    bend = np.maximum(0, (t - 0.73) / 0.27) ** 1.5
    return np.stack(
        (
            0.028 * t - 0.014 * sin(2 * pi * t) - 0.007 * bend,
            0.752 + 0.247 * t,
            0.072 * t + 0.016 * bend,
        ),
        -1,
    )


def calyx(base, bottom):
    u, v = grid(len(base), 41)
    a = 2 * pi * u
    phase = 5 * a + 0.47 * sin(2 * a) + 0.36 * v + 0.14 * sin(3 * a + 4 * v)
    ridge = (1 - np.sqrt(0.502 - 0.498 * cos(phase))) ** 1.25
    length = (0.108 + 0.118 * ridge) * (
        1 + 0.17 * sin(3 * a + 0.4) + 0.025 * sin(23 * a)
    )
    r = 0.053 + (length - 0.053) * v
    d = np.stack((r * cos(a), np.sqrt(1 - r * r), r * sin(a)), -1)
    p = shape(d)
    curl = (0.5 + 0.5 * cos(2 * a - 0.52)) ** 3 * ridge
    p[..., 1] += (
        0.009
        + 0.027 * ridge * sin(pi * v)
        + 0.019 * exp(-((v / 0.33) ** 2))
        + 0.004 * sin(26 * a + 3 * v) * v
        + 0.023 * curl * v**5
        - 0.018 * (1 - curl) * v**10
    )
    p += (base - p[0])[None, :, :] * (1 - v[..., None]) ** 4
    # Turn the thin desiccated edges under the lifted tips.
    p = np.concatenate(
        (
            p,
            p[-1:] - UP * 0.004,
            p[-6:-5] - UP * (0.012 + 0.036 * curl[-1:])[..., None],
        )
    )
    u, v = grid(len(base), len(p))
    return patch(tilt(p) - bottom * UP, np.stack((u, 0.01 + 0.44 * v), -1))


def cut_end(edge, bottom):
    u, v = grid(len(edge), 9)
    center = stalk_axis(1.0)
    radius = 1 - 0.9 * v
    p = center + radius[..., None] * (edge - center)
    p[..., 1] -= 0.004 * (1 - exp(-((v / 0.38) ** 2)))
    p = tilt(p) - bottom * UP
    uv = [0.5, 0.94] + 0.043 * radius[..., None] * np.stack(
        (cos(2 * pi * u), -sin(2 * pi * u)), -1
    )
    wall = patch(p, uv)
    points = np.vstack([p[-1, :-1], tilt(center - 0.004 * UP) - bottom * UP])
    st = np.vstack([uv[-1, :-1], [0.5, 0.94]])
    i = np.arange(len(points) - 1)
    cap = np.stack((i, (i + 1) % len(i), np.full_like(i, len(i))), -1)
    return wall, (points, st, cap)


def crown_maps():
    # Separate charts for the sepals, stalk and pith. Keep noise periodic in U.
    u, v = grid(512, 512)
    a = 2 * pi * u
    p = np.stack((cos(a), sin(a), v), -1)
    grain = noise(p * [1, 1, 7], 9, 51)
    fleck = noise(p * [1, 1, 9], 19, 52)
    fiber = noise(p * [1, 1, 0.65], 8, 53) + 0.36 * sin(29 * a + 5 * v)
    t = np.clip((v - 0.48) / 0.395, 0, 1)
    wood = np.clip(
        1.12 * t
        + 0.096 * fiber
        + 0.06 * grain
        - 0.64 * exp(-(((t - 0.75) / 0.089) ** 2)),
        0,
        1,
    )
    stem = [0.174, 0.241, 0.039] + wood[..., None] * np.array([0.007, -0.131, -0.016])
    stem *= (1 + 0.105 * fiber + 0.064 * grain + 0.073 * fleck)[..., None]
    dry = np.clip((v - 0.325) * 9 + 0.13 * grain + 0.09 * fiber, 0, 1)
    sepal = [0.117, 0.202, 0.024] + dry[..., None] * np.array([0.111, -0.093, -0.002])
    sepal *= (
        0.97
        + 0.09 * fiber
        + 0.13 * grain
        + 0.08 * fleck
        + 0.16 * cos(5 * a + 0.39 * sin(2 * a))
    )[..., None]
    color = np.where((v < 0.465)[..., None], sepal, stem)
    # Match the two sides of the common ring before blending into the dry tips.
    collar = np.minimum(abs(v - 0.01) / 0.13, abs(v - 0.48) / 0.048).clip(0, 1)
    color = [0.154, 0.225, 0.032] + collar[..., None] * (color - [0.154, 0.225, 0.032])
    rough = (
        np.where(v < 0.465, 0.46 + 0.19 * dry, 0.45 + 0.36 * wood)
        + 0.035 * grain
        + 0.023 * fleck
    )
    relief = np.where(
        v < 0.465,
        0.00022 * grain + 0.00008 * fleck,
        0.00027 * fiber + 0.00008 * grain + 0.000044 * fleck,
    )
    # The cut sits within the bark ring, with darker tissue at the rim.
    end = v > 0.89
    r = np.hypot(u - 0.5, v - 0.94) / 0.043
    pith = np.clip((0.83 - r) * 11 + 0.11 * fleck, 0, 1)
    color[end] = (
        [0.121, 0.072, 0.016] + pith[..., None] * np.array([0.132, 0.115, 0.045])
    )[end]
    color[end] *= (1 + 0.11 * grain + 0.10 * fleck)[end, None]
    rough[end] = 0.81 + 0.03 * grain[end]
    relief[end] = 0.00019 * fleck[end]
    surface = np.stack((0.17 * u, 0.56 * v, np.zeros_like(u)), -1)
    save_color("citrus_crown_diff", color)
    save("citrus_crown_nor", normals(relief, surface))
    save("citrus_crown_rough", rough.clip(0.37, 0.87))


def blade(name, joint, heading, length, roll, rise):
    angle = np.deg2rad(heading)
    forward = np.array([cos(angle), 0, sin(angle)])
    side = np.cross(UP, forward)

    # Petiole and midrib share the same arched centreline.
    def spine(s):
        h = 0.28 * sin(2.94 * s) + rise * s - 0.17 * s * s
        return (
            joint
            + (s * length)[..., None] * forward
            + h[..., None] * UP
            + (0.105 * sin(3.55 * s))[..., None] * side
        )

    u, v = grid(41, 41)
    a = -2 * pi * u
    s = 0.153 * v
    # Broaden the axil into the node, then taper into a pair of narrow wings.
    arch = 0.012 * sin(pi * v) * np.maximum(0, 1 - 1.2 * v) ** 2
    center = spine(s) + (arch - 0.012 * exp(-((v / 0.19) ** 2)))[..., None] * UP
    radius = 0.014 + 0.010 * exp(-((v / 0.25) ** 2)) - 0.013 * v**4
    wing = 0.010 * exp(-(((v - 0.59) / 0.21) ** 2)) * sin(a) ** 6
    twist = np.deg2rad(roll) * v + 0.19 * sin(3 * v)
    across = cos(twist)[..., None] * side + sin(twist)[..., None] * UP
    p = (
        center
        + (radius * cos(a))[..., None] * np.cross(forward, across)
        + ((radius + wing) * sin(a))[..., None] * across
    )
    # Sample the olive shoulder of the midrib before joining its light centre.
    st = np.stack((0.035 + 0.08 * v, 0.5 + (0.013 - 0.004 * u) * (1 - 0.89 * v**2)), -1)
    petiole = patch(p, st)
    u, v = grid(129, 49)
    s = 0.132 + 0.868 * u
    t = v * 2 - 1
    width = 0.002 + 0.215 * length * sin(pi * u) ** 0.82 * (1.22 - 0.48 * u)
    width *= 1 + 0.048 * sin(12 * u + 2 * t) + 0.009 * sin(37 * pi * u + t)
    lateral = t * width
    twist = np.deg2rad(roll) * (1.21 - 0.6 * u) + 0.23 * sin(5.2 * u + 0.36)
    axis = cos(twist)[..., None] * side + sin(twist)[..., None] * UP
    normal = np.cross(forward, axis)
    fold = width * (
        0.33 * np.sqrt(t * t + 0.002)
        - 0.25 * t * t
        + (0.113 * sin(11 * u + 1.6 * t) + 0.055 * sin(25 * u + 2 * t)) * t**4
    )
    p = spine(s) + lateral[..., None] * axis + fold[..., None] * normal
    leaf = patch(p, np.stack((0.025 + 0.95 * u, 0.5 + lateral / length * 2), -1))
    write_ply("leaf_" + name, [petiole, leaf])


def save_color(name, color):
    c = np.clip(color, 0, 1)
    srgb = np.where(c < 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    save(name, srgb)


def save(name, values):
    Image.fromarray(np.rint(values.clip(0, 1) * 255).astype(np.uint8)).save(
        OUT / f"{name}.png"
    )


def normals(height, p):
    # Solve grad(h) in the shader’s orthonormalized (dpdu, dpdv) basis.
    # PLY V has already been flipped on import, so +Y points down the image.
    dv, du = np.gradient(p, axis=(0, 1))
    hv, hu = np.gradient(height)
    x = unit(du)
    shear = np.sum(x * dv, axis=-1)
    dhx = hu / np.linalg.norm(du, axis=-1)
    dhy = (hv - shear * dhx) / np.linalg.norm(dv - shear[..., None] * x, axis=-1)
    return 0.5 + 0.5 * unit(np.stack((-dhx, -dhy, np.ones_like(height)), -1))


def peel_maps():
    # Jittered equal-area gland centres with variable radius and depth. Evaluate
    # the same continuous field in each padded chart, including over the edges.
    rng = np.random.default_rng(744)
    count = 16800
    i = np.arange(count)
    y = (2 * i + 1) / count - 1
    a = i * (pi * (3 - np.sqrt(5)))
    r = np.sqrt(1 - y * y)
    centres = unit(
        np.stack((r * cos(a), y, r * sin(a)), -1) + rng.normal(0, 0.006, (count, 3))
    )
    glands = cKDTree(centres)
    radius = rng.uniform(0.0041, 0.0097, count)
    depth = radius * rng.uniform(0.125, 0.26, count)
    uv = (np.arange(TILE) + 0.5 - GUTTER) / (TILE - 2 * GUTTER)
    u, v = np.meshgrid(uv, uv)
    color = np.empty((2 * TILE, 3 * TILE, 3), dtype=np.float32)
    normal = np.empty_like(color)
    rough = np.empty(color.shape[:2], dtype=np.float32)
    for face in range(6):
        left, top = face % 3 * TILE, face // 3 * TILE
        area = np.s_[top : top + TILE, left : left + TILE]
        d = direction(face, u, v)
        dist, index = glands.query(d, k=3)
        q = dist / radius[index]
        well = exp(-q * q)
        rim = exp(-(((q - 1.42) / 0.55) ** 2))
        pore = well.sum(axis=-1)
        meso = noise(d, 24, 42)
        fine = noise(d, 66, 94)
        bump = 0.00083 * meso + 0.00035 * fine + 0.00011 * noise(d, 134, 97)
        height = bump + np.sum(depth[index] * (0.16 * rim - well), axis=-1)
        normal[area] = normals(height, d)
        mottle = np.tanh(
            0.7 * noise(d, 3.8, 18) + 0.35 * noise(d, 10, 58) + 0.14 * meso
        )
        pit = exp(-(((1 - d[..., 1]) / 0.043) ** 1.35))
        red = 0.95 + 0.045 * mottle - 0.38 * pit - 0.019 * pore
        green = 0.241 + 0.031 * mottle + 0.17 * pit - 0.009 * pore + 0.005 * fine
        blue = 0.009 + 0.002 * mottle + 0.018 * pit
        color[area] = np.stack((red, green, blue), -1)
        rough[area] = (
            0.225 + 0.025 * meso + 0.018 * fine + 0.067 * pore + 0.026 * mottle
        )
    save_color("citrus_peel_diff", color)
    save("citrus_peel_nor", normal)
    save("citrus_peel_rough", rough.clip(0.16, 0.42))


def leaf_maps():
    u, v = grid(1024, 512)
    x = (u - 0.025) / 0.95
    y = (v - 0.5) * 0.5
    p = np.stack((x, y, np.zeros_like(x)), -1)
    pigment = noise(p, 8, 91)
    grain = noise(p, 94, 19)
    veins = np.zeros_like(x)
    capillaries = np.zeros_like(x)
    rib = exp(-((y / (0.0067 - 0.0048 * x)) ** 2))
    # Secondary veins curve towards the tip; stagger the two sides.
    rng = np.random.default_rng(5)
    for side in (-1, 1):
        t = side * y
        for base in np.linspace(0.035, 0.87, 10) + rng.uniform(-0.031, 0.031, 10):
            slope = rng.uniform(0.48, 0.92) + 0.34 * base
            span = 0.095 + 0.114 * sin(pi * base)
            diff = x - base - slope * t - 2.8 * t * t - 0.0036 * pigment - 0.001 * grain
            strength = np.clip(1 - t / span, 0, 1) * (t > 0)
            veins += strength * exp(-((diff / (0.004 - 0.0015 * base)) ** 2))
            for split in (0.031, 0.073, 0.116):
                fork = diff + (t - split) * rng.uniform(0.5, 1.3) - 0.001 * grain
                capillaries += strength * (t > split) * exp(-((fork / 0.002) ** 2))
    fleck = noise(p, 39, 101)
    pattern = 0.78 + 0.121 * pigment + 0.065 * fleck + 0.044 * grain + 0.22 * x
    pigment_rgb = pattern[..., None] * [0.051, 0.184, 0.015]
    highlight = (0.75 * rib + 0.32 * veins + 0.21 * capillaries)[..., None]
    save_color("citrus_leaf_diff", pigment_rgb + highlight * [0.285, 0.296, 0.057])
    height = (
        0.00135 * rib
        - 0.00059 * veins
        - 0.0002 * capillaries
        + 0.00064 * fleck
        + 0.000195 * grain
    )
    save("citrus_leaf_nor", normals(height, p))
    save(
        "citrus_leaf_rough",
        (0.26 + 0.034 * fleck + 0.022 * grain + 0.095 * rib + 0.055 * veins).clip(
            0.14, 0.41
        ),
    )


if __name__ == "__main__":
    main()
