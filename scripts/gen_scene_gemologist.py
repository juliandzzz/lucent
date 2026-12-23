# /// script
# requires-python = '>=3.11'
# dependencies = ['numpy==2.5.5', 'pillow==13.0.0']
# ///
"""Last appraisal • regenerate with `uv run scripts/gen_scene_gemologist.py`.

Dimensions are millimetres (+Y up, +Z near); world distances in JSON are metres.
Uses macOS Georgia for the report. The loose brilliant is cut here; the set
stone in the ring uses the repository’s Blender brilliant.
"""

import json
from math import cos, pi, radians, sin, tan
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "assets/scene_gemologist"
SCANS = ROOT / "assets/scans_wood"
PREFIX = "../assets/scene_gemologist/"
STONE = "../assets/hero_caustics/brilliant.ply"
BED = 9
TRAY = (-34, 0, 24)
YAW = 10
PAPER = (93, 0, 75)
PAPER_YAW = -12
COASTER = (55, 0, -68)
CASE = (-61, 0, -48)
CASE_YAW = -17
DIAMETER = 14.2
TABLE = 0.56
CROWN = tan(radians(34.5))
PAVILION = tan(radians(40.75))
GIRDLE = 0.077  # fraction of radius, before scalloping
DEPTH = (1 - TABLE) * CROWN + GIRDLE + PAVILION


def main():
    DIR.mkdir(exist_ok=True)
    scene = Atelier()
    palette(scene)
    room(scene)
    hero = sorting_tray(scene)
    report(scene)
    jewel_case(scene)
    whisky(scene)
    eye = np.array([-162, 520, 760])
    target = np.array([-17, 17, 11])
    direction = (target - eye) / np.linalg.norm(target - eye)
    focus = float((hero - eye) @ direction)
    print("Hero world (mm)", hero * [-1, 1, 1], "focus (mm)", focus)
    assert focus >= 850
    # Lucent uses a +Z camera frame: -X is screen right for this view.
    for obj in scene.objects:
        for trs in obj.get("instances", [obj.get("transform")]):
            trs["translate"][0] *= -1
            if "rotate_deg" in trs:
                x, y, z = trs["rotate_deg"]
                trs["rotate_deg"] = [x, -y, -z]
    for light in scene.lights:
        light["direction"][0] *= -1
    data = {
        "render": {
            "width": 1280,
            "height": 800,
            "spp": 128,
            "max_depth": 16,
            "sampler": "halton",
            "integrator": "adaptive",
            "firefly_clamp": 6.5,
        },
        "postprocess": {
            "denoise": True,
            "denoise_blend": 1.0,
            "tonemap": "aces",
            "exposure": 2.85,
            "bloom": True,
            "bloom_threshold": 1.5,
            "bloom_intensity": 0.055,
            "vignette": 0.145,
        },
        "camera": {
            "type": "realistic",
            "preset": "nikkor_z_85_f12",
            "eye": metres(eye * [-1, 1, 1]),
            "target": metres(target * [-1, 1, 1]),
            "sensor_width": 19.6,
            "focus_distance": focus / 1000,
            "f_number": 4.5,
            "aperture_blades": 11,
            "spectral_lens": False,
            "ghost_intensity": 0.15,
        },
        "environment": {"type": "constant", "color": [0.018, 0.023, 0.033]},
        "lights": scene.lights,
        "media": scene.media,
        "textures": scene.textures,
        "materials": scene.materials,
        "objects": scene.objects,
    }
    out = ROOT / "scenes/hero_gemologist_atelier.json"
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def metres(point):
    return (np.asarray(point) / 1000).tolist()


def place(origin, yaw, local):
    x, y, z = local
    a = radians(yaw)
    return np.asarray(origin) + [cos(a) * x + sin(a) * z, y, cos(a) * z - sin(a) * x]


class Atelier:
    def __init__(self):
        self.lights = []
        self.media = {}
        self.textures = {}
        self.materials = {}
        self.objects = []

    def texture(self, name, values, kind="image", *, clamp=False):
        Image.fromarray(np.uint8(np.clip(values, 0, 255))).save(
            DIR / (name + ".png"), compress_level=3
        )
        spec = {
            "type": "image" if kind == "rough" else kind,
            "file": PREFIX + name + ".png",
        }
        if kind == "rough":
            spec["linear"] = True
        if clamp:
            spec["border"] = "clamp"
        self.textures[name] = spec

    def relief(self, name, height, roughness, *, clamp=False):
        # Height is in texel units. V grows upward on the exported mesh.
        dy, dx = np.gradient(height)
        normal = np.stack([-dx, dy, np.ones_like(dx)], axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        self.texture(name + "_nor", 128 + normal * 127, "normal", clamp=clamp)
        self.texture(name + "_rough", 255 * roughness, "rough", clamp=clamp)

    def add(self, kind, mat, p, scale, rot=(0, 0, 0), **params):
        assert mat in self.materials
        trs = {"translate": metres(p), "scale": metres(scale), "rotate_deg": rot}
        self.objects.append(dict(type=kind, material=mat, transform=trs, **params))

    def mesh(self, name, mat, p, rot=(0, 0, 0), **params):
        self.add("mesh", mat, p, 1, rot, file=PREFIX + name + ".ply", **params)

    def surface(
        self,
        name,
        mat,
        p,
        profile,
        yaw=0,
        *,
        tilt=0,
        n=128,
        form=None,
        unwrap=None,
        faceted=False,
        **params,
    ):
        """Sweep a bottom-to-top section; contour functions describe constant-height cuts."""
        t = np.arange(n) * 2 * pi / n
        rows = []
        for radius, h in profile:
            if form is None:
                x, z = radius * np.cos(t), -radius * np.sin(t)
            else:
                x, z = form(radius, h, t)
            rows.append(np.column_stack((x, np.full(len(x), h), z)))
        rings(name, rows, faceted, unwrap)
        self.mesh(name, mat, p, (tilt, yaw, 0), **params)


def veneer_uv(rows):
    """Use the outside wall length for all rings so the grain wraps the bevels."""

    def distance(path):
        return np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]

    u = max(map(distance, rows), key=lambda path: path[-1])
    v = distance(np.asarray(rows)[1:-1, 0])
    # Map the complete bevel and inner return between the two hidden caps.
    return np.stack(
        np.meshgrid(u / u[-1], np.r_[0, v / (u[-1] / 8), 1]), axis=-1
    ).reshape(-1, 2)


def rings(name, rows, faceted=False, unwrap=None):
    n = len(rows[0])
    starts = np.arange(n)
    uv = None
    if unwrap:
        # Duplicate the UV seam, not the vertex normals.
        rows = [np.vstack([row, row[0]]) for row in rows]
        uv = unwrap(rows)
        n += 1
    ends = (starts + 1) % n
    faces = []
    for j in range(len(rows) - 1):
        a = starts + j * n
        b = ends + j * n
        faces.extend(
            [np.stack([a, b, b + n], axis=1), np.stack([a, b + n, a + n], axis=1)]
        )
    p = np.concatenate(rows)
    f = np.concatenate(faces)
    v0, v1, v2 = p[f].transpose(1, 0, 2)
    valid = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1) > 1e-10
    ply(name, p, f[valid], uv=uv, faceted=faceted)


def ply(name, p, f, *, uv=None, faceted=False):
    p = p.copy()
    p[:, 0] *= -1
    f = f[:, ::-1]
    a, b, c = p[f].transpose(1, 0, 2)
    norm = np.cross(b - a, c - a)
    assert np.isfinite(p).all() and np.all(np.linalg.norm(norm, axis=1) > 1e-10)
    if faceted:
        if uv is not None:
            uv = uv[f.ravel()]
        p = p[f.ravel()]
        f = np.arange(len(p)).reshape(-1, 3)
        ns = np.repeat(norm, 3, axis=0)
    else:
        _, weld = np.unique(p.round(6), axis=0, return_inverse=True)
        ns = np.zeros_like(p, dtype=float)
        for column in f.T:
            np.add.at(ns, weld.ravel()[column], norm)
        ns = ns[weld.ravel()]
    ns = ns / np.linalg.norm(ns, axis=1, keepdims=True)
    assert np.isfinite(ns).all()
    if uv is None:
        uv = p[:, [0, 2]] / 85 + 0.5
    uv[:, 1] = 1 - uv[:, 1]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(p)}"]
    header.extend(
        f"property float {k}" for k in ["x", "y", "z", "nx", "ny", "nz", "u", "v"]
    )
    header.extend(
        [
            f"element face {len(f)}",
            "property list uchar uint vertex_indices",
            "end_header",
            "",
        ]
    )
    records = np.empty(len(f), dtype=[("count", "u1"), ("indices", "<u4", 3)])
    records["count"] = 3
    records["indices"] = f
    with (DIR / (name + ".ply")).open("wb") as stream:
        stream.write("\n".join(header).encode("ascii"))
        np.column_stack((p, ns, uv)).astype("<f4").tofile(stream)
        records.tofile(stream)


def rounded(x, z):
    """Quarter-circle corners on a fixed x,z centre rectangle."""

    def contour(r, h, t):
        if r == 0:
            return np.zeros_like(t), np.zeros_like(t)
        u = np.concatenate(
            [np.linspace(k * pi / 2, (k + 1) * pi / 2, len(t) // 4) for k in range(4)]
        )
        dx = np.repeat([x, -x, -x, x], len(t) // 4)
        dz = np.repeat([-z, -z, z, z], len(t) // 4)
        return dx + r * np.cos(u), dz - r * np.sin(u)

    return contour


def band(r, h, w):
    return [(r + w * cos(u), h + w * sin(u)) for u in np.linspace(0, 2 * pi, 13)]


def noise(rng, shape, h, w):
    image = Image.fromarray(rng.standard_normal((h, w), dtype=np.float32))
    return np.asarray(image.resize(shape[::-1], Image.Resampling.BICUBIC))


def streaks(rng, shape, count, length, *, spread=pi, width=1):
    image = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(image)
    for x, y in rng.random((count, 2)) * shape[::-1]:
        angle = rng.uniform(-spread, spread)
        d = rng.exponential(length)
        draw.line(
            (x, y, x + d * cos(angle), y + d * sin(angle)),
            fill=int(rng.integers(60, 256)),
            width=width,
        )
    return np.asarray(image, dtype=np.float32) / 255


def scan_map(board, channel, strip=None):
    """Poly Haven CC0. Convert its GL normals to Lucent’s top-left UV frame."""
    with Image.open(SCANS / board / (channel + ".png")) as image:
        assert image.size == (4096, 4096)
        if strip:
            # This board runs vertically. Swap its tangent axes with its texels.
            image = image.crop(strip).transpose(Image.Transpose.TRANSPOSE)
        if channel == "rough":
            return np.asarray(image.getchannel(0))
        if channel == "disp":
            assert image.mode == "I;16"
            return np.asarray(image, dtype=np.float32) / 65535.0
        pixels = np.array(image.convert("RGB"))
    if channel == "nor_gl":
        # mesh_loader flips PLY V, and surface_frame follows increasing image row.
        pixels[..., 1] = 255 - pixels[..., 1]
        if strip:
            pixels = pixels[..., [1, 0, 2]]
    return pixels


def walnut(s):
    board = "wood_table_worn"
    color = scan_map(board, "diff").astype(np.float32)
    color *= [1.035, 1.075, 1.19]
    s.texture("heartwood", color, clamp=True)
    s.texture("wood_nor", scan_map(board, "nor_gl"), "normal", clamp=True)
    s.texture("wood_rough", scan_map(board, "rough"), "rough", clamp=True)


def tray_finish(s):
    # One uninterrupted strip, cut across a cathedral in the polished board.
    board = "wood_table_001"
    strip = (2016, 435, 2272, 2483)
    color = scan_map(board, "diff", strip).astype(np.float32)
    # A thin walnut toner softens the scan’s near-black open grain.
    color *= [0.87, 0.99, 1.12]
    color += [22, 15, 11]
    s.texture("veneer", color, clamp=True)
    s.texture("lip_nor", scan_map(board, "nor_gl", strip), "normal", clamp=True)
    s.texture("lip_rough", scan_map(board, "rough", strip), "rough", clamp=True)


def palette(s):
    walnut(s)
    tray_finish(s)
    rng = np.random.default_rng(72)
    shape = (1024, 1024)
    grain = noise(rng, shape, *shape)
    nap = (
        0.23 * grain
        + 0.09 * noise(rng, shape, 500, 860)
        + 0.071 * noise(rng, shape, 44, 32)
    )
    lint = streaks(rng, shape, 520, 3.2)
    s.texture(
        "midnight", (1 + nap[..., None]) * [32, 45, 62] + lint[..., None] * [86, 74, 49]
    )
    s.texture(
        "pile",
        np.stack(
            [
                128 + grain * 25,
                128 + noise(rng, shape, *shape) * 25,
                np.full_like(grain, 246),
            ],
            axis=-1,
        ),
        "normal",
    )
    scratches = streaks(rng, shape, 3950, 19, spread=0.39) + streaks(
        rng, shape, 1300, 9
    )
    patina = 0.052 * noise(rng, shape, 14, 11) + 0.028 * noise(rng, shape, 72, 81)
    s.relief(
        "brass",
        0.019 * grain - 0.107 * scratches,
        np.clip(0.241 + patina + 0.25 * scratches + 0.018 * grain, 0.105, 0.59),
    )
    s.materials.update(
        wood={
            "type": "principled",
            "albedo": "heartwood",
            "roughness": "wood_rough",
            "specular": 0.37,
        },
        walnut_lip={"type": "principled", "albedo": "veneer", "roughness": "lip_rough"},
        charcoal={
            "type": "fabric",
            "albedo": "midnight",
            "roughness": 0.85,
            "sheen_weight": 0.64,
            "sheen_roughness": 0.29,
            "sheen_color": [0.105, 0.17, 0.285],
            "translucency": 0.0,
            "yarn_specular": 0.0,
        },
        seal={
            "type": "fabric",
            "albedo": [0.104, 0.013, 0.024],
            "roughness": 0.85,
            "sheen_weight": 0.67,
            "sheen_roughness": 0.32,
            "sheen_color": [0.355, 0.089, 0.143],
            "translucency": 0.0,
            "yarn_specular": 0.0,
        },
        hide={
            "type": "micrograin",
            "coverage": 0.46,
            "albedo": [0.085, 0.024, 0.011],
            "roughness": 0.72,
            "substrate_albedo": [0.055, 0.009, 0.006],
            "substrate_roughness": 0.47,
        },
        ebony={"type": "principled", "albedo": [0.01, 0.009, 0.008], "roughness": 0.33},
        brass={
            "type": "rough_conductor",
            "albedo": [0.90, 0.57, 0.214],
            "roughness": "brass_rough",
            "anisotropy": 0.34,
        },
        gold={
            "type": "rough_conductor",
            "albedo": [0.98, 0.72, 0.321],
            "roughness": 0.112,
        },
        aged={
            "type": "rough_conductor",
            "albedo": [0.49, 0.247, 0.067],
            "roughness": 0.31,
            "anisotropy": 0.52,
        },
        diamond={
            "type": "dielectric",
            "ior": 2.417,
            "abbe_vd": 55.3,
            "albedo": [1, 1, 1],
        },
        emerald={"type": "dielectric", "ior": 1.58, "albedo": [1, 1, 1]},
        garnet={"type": "dielectric", "ior": 1.77, "albedo": [1, 1, 1]},
        loupe={
            "type": "wave_optics",
            "albedo": [0.955, 0.99, 1],
            "ior": 1.58,
            "transmission": 0.97,
            "particle_radius_um": 9,
            "packing_fraction": 0.23,
            "polydispersity": 0.14,
            "haze": 0.105,
            "roughness": 0.006,
        },
        paper={
            "type": "principled",
            "albedo": "appraisal",
            "roughness": "paper_rough",
            "specular": 0.28,
        },
        silk={"type": "diffuse", "albedo": [0.62, 0.49, 0.35], "roughness": 0.95},
        linen={"type": "diffuse", "albedo": [0.83, 0.84, 0.86]},
        water={"type": "dielectric", "ior": 1.333},
        glass={"type": "dielectric", "ior": 1.52},
        wet={"type": "dielectric", "ior": 1.355 / 1.52},
        whisky={"type": "dielectric", "ior": 1.355},
        light={"type": "emissive"},
        air={"type": "medium_boundary"},
        plaster={"type": "diffuse", "albedo": [0.26, 0.205, 0.152], "roughness": 0.9},
    )


def support_clearance(x, z):
    """Distance from the tray, case, coaster and paper in their local frames (mm)."""

    def rectangle(origin, yaw, half_width, half_depth, radius=0):
        a = radians(yaw)
        u = (x - origin[0]) * cos(a) - (z - origin[2]) * sin(a)
        v = (z - origin[2]) * cos(a) + (x - origin[0]) * sin(a)
        return (
            np.hypot(
                np.maximum(abs(u) - half_width, 0), np.maximum(abs(v) - half_depth, 0)
            )
            - radius
        )

    return np.minimum.reduce(
        [
            rectangle(TRAY, YAW, 43, 26, 10),
            rectangle(CASE, CASE_YAW, 23, 21, 9),
            np.hypot(x - COASTER[0], z - COASTER[2]) - 47.35,
            rectangle(PAPER, PAPER_YAW, 73, 76),
        ]
    )


def workbench(s):
    # The scan covers 550 mm. Keep all visible surfaces in a single capture;
    # use a coarse flat apron beyond the field of view, not a tiled heightfield.
    relief = scan_map("wood_table_worn", "disp")
    size = len(relief)
    pitch = 550 / size
    origin = np.array([2578, 1334])
    # Filter each 6×3 block to its centre (denser across the grain). The
    # sample centres are UVs after PLY export and the loader’s V flip.
    x0, z0 = 1392, 326
    sx, sz = 6, 3
    block = relief[z0:2510, x0:3552]
    nz, nx = block.shape[0] // sz, block.shape[1] // sx
    height = block.reshape(nz, sz, nx, sx).mean(axis=(1, 3))
    col = x0 + (np.arange(nx) + 0.5) * sx
    row = z0 + (np.arange(nz) + 0.5) * sz
    x, z = np.meshgrid((col - origin[0]) * pitch, (row - origin[1]) * pitch)
    # Reserve one whole triangle diagonal around each support; then ease
    # into the measured surface so no edge of a prop crosses a raised texel.
    clearance = support_clearance(x, z)
    weight = np.clip((clearance - pitch * np.hypot(sx, sz)) / 2.4, 0, 1)
    weight = weight**2 * (3 - 2 * weight)
    height -= np.average(height, weights=weight)
    height = np.clip(height * (0.145 / height.std()), -0.5, 0.5) * weight
    assert 0.7 <= np.ptp(height) <= 1.2 and not height[clearance <= 0].any()
    x, z = np.meshgrid(np.r_[-620, x[0], 620], np.r_[-203, z[:, 0], 350])
    y = np.pad(height, 1)
    desk = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    uv = (desk[:, [0, 2]] / pitch + origin) / size
    ply("bench", desk, grid_faces(x.shape[1], x.shape[0]), uv=uv)
    s.mesh("bench", "wood", (0, 0, 0), normal_map="wood_nor")


def room(s):
    workbench(s)

    # Rear return window: lime jambs separate two sunlit banks of narrow timber slats.
    s.add("cube", "plaster", (-170, 230, -306), (191, 730, 18))
    s.add("cube", "plaster", (352, 230, -306), (255, 730, 18))
    s.add("cube", "wood", (-63, 213, -292), (21, 650, 32))
    s.add("cube", "wood", (63, 213, -292), (21, 650, 32))
    for j in range(19):
        s.add("cube", "wood", (56, -95 + 26 * j, -312), (322, 2.6, 26), (19, 0, -5))
    s.add("rectangle", "light", (36, 20, -434), (207, 170, 1), emission=[7.5, 5.8, 3.6])

    s.add("cube", "ebony", (310, 180, 55), (16, 460, 420))
    s.add("cube", "ebony", (0, 590, 130), (1170, 16, 740))
    s.add("cube", "ebony", (0, 75, 1160), (780, 680, 14))
    s.media["airlight"] = {
        "type": "homogeneous",
        "sigma_a": [0.002, 0.004, 0.008],
        "sigma_s": [0.014, 0.013, 0.012],
        "g": 0.38,
    }
    s.add("cube", "air", (0, 202, -38), (800, 410, 660), interior_medium="airlight")
    sun = np.array([-0.87, 0.66, -0.49])
    s.lights.append(
        {"type": "directional", "direction": sun.tolist(), "radiance": [34, 24, 14]}
    )
    # Blind normal points toward the bench. Align an opening, not a slat, with the stone.
    yaw = 50
    normal = place((0, 0, 0), yaw, (0, 0, 1))
    distance = 420
    mark = np.array([-22, 15, 23])
    center = mark[1] + sun[1] * (-distance - normal @ mark) / (normal @ sun)
    for j in range(-9, 12):
        h = center + 41 * (j + 0.5)
        s.add(
            "cube", "wood", -distance * normal + [0, h, 0], (1250, 2, 46), (11, yaw, 0)
        )
    for u in (-288, -44, 224):
        s.add(
            "cube",
            "hide",
            place(-distance * normal, yaw, (u, center, 24)),
            (4, 900, 1),
            (0, yaw, 0),
        )
    # Cool inspection strip on camera left. On the right a pale return
    # catches the slatted sunlight; it does not emit any light itself.
    s.add(
        "rectangle",
        "light",
        (-155, 215, 136),
        (92, 25, 1),
        (49, 130, 0),
        emission=[44, 49, 57],
    )
    s.add("cube", "linen", (176, 113, 130), (153, 222, 2), (-19, -120, 0))
    rng = np.random.default_rng(991)
    motes = []
    for p in rng.uniform([-205, 22, -202], [165, 178, 24], (110, 3)):
        radius = float(rng.uniform(0.022, 0.126))
        motes.append({"translate": metres(p), "scale": radius / 1000})
    s.objects.append({"type": "sphere", "material": "plaster", "instances": motes})


def grid_faces(nx, nz):
    # U runs along +X and V toward the viewer (+Z).
    i = np.arange(nx * nz).reshape(nz, nx)[:-1, :-1].ravel()
    return np.vstack(
        [
            np.column_stack([i, i + nx, i + 1]),
            np.column_stack([i + 1, i + nx, i + nx + 1]),
        ]
    )


def cut_brilliant():
    """57 facets. Intersect the upper/lower half planes with a 64-sided girdle."""

    def ring(n, radius, height, phase=0):
        angle = (np.arange(n) + phase) * 2 * pi / n
        return np.column_stack(
            (radius * np.cos(angle), np.full(n, height), -radius * np.sin(angle))
        )

    def scallops(inner, base):
        # Each half meets the girdle across 4 chords. All four must be
        # coplanar with the adjoining star point, not just their endpoints.
        rim = ring(64, 1, base)
        for start in range(0, 64, 4):
            a, b = rim[start], rim[(start + 4) % 64]
            normal = np.cross(b - a, inner[start // 8] - a)
            border = rim[start + 1 : start + 4]
            border[:, 1] -= (border - a) @ normal / normal[1]
        return rim

    projection = cos(pi / 8)
    table = ring(8, TABLE, CROWN * (1 - TABLE))
    star = ring(8, 0.805, CROWN * (1 - 0.805 * projection), 0.5)
    lower = ring(8, 0.245, PAVILION * (0.245 * projection - 1) - GIRDLE, 0.5)
    culet = [[0, -PAVILION - GIRDLE, 0]]
    top, bottom = scallops(star, 0), scallops(lower, -GIRDLE)
    assert np.min(top[:, 1] - bottom[:, 1]) > 0.02
    points = np.vstack((table, star, lower, culet, top, bottom)) * (DIAMETER / 2)
    faces = []

    def facet(*loop):
        for i in range(1, len(loop) - 1):
            face = [loop[0], loop[i], loop[i + 1]]
            a, b, c = points[face]
            if np.dot(a, np.cross(b - a, c - a)) < 0:
                face.reverse()
            faces.append(face)

    facet(*range(8))
    for i in range(8):
        j, k = (i - 1) % 8, (i + 1) % 8
        facet(i, k, 8 + i)
        facet(i, 8 + i, 25 + i * 8, 8 + j)
        facet(24, 16 + i, 89 + i * 8, 16 + j)
        for step in (0, 4):
            arc = (8 * i + step + np.arange(5)) % 64
            facet(8 + i, *(25 + arc))
            facet(16 + i, *(89 + arc))
    for i in range(64):
        j = (i + 1) % 64
        facet(25 + i, 25 + j, 89 + j, 89 + i)
    # A sealed, consistently wound volume is critical for TIR chains.
    triangles = np.asarray(faces)
    edges = np.vstack([triangles[:, [i, (i + 1) % 3]] for i in range(3)])
    assert len(set(map(tuple, edges))) == len(edges)
    assert set(map(tuple, edges)) == set(map(tuple, edges[:, ::-1]))
    ply("brilliant", points, triangles, faceted=True)
    return points


def pad_height(x, z):
    # The loose stone compresses the nap along its lower pavilion facet.
    return BED - 0.48 * np.exp(-(((x - 12) / 3.8) ** 2) - ((z + 1) / 6) ** 2)


def velvet_pad(s):
    x, z = np.meshgrid(np.linspace(-46.8, 46.8, 221), np.linspace(-29.8, 29.8, 141))
    # Round just the four corner squares without collapsing perimeter vertices.
    dx, dz = x - x.clip(-43, 43), z - z.clip(-26, 26)
    x += dx * (np.sqrt(1 - 0.5 * (dz / 3.8) ** 2) - 1)
    z += dz * (np.sqrt(1 - 0.5 * (dx / 3.8) ** 2) - 1)
    edge = np.hypot(np.maximum(abs(x) - 43, 0), np.maximum(abs(z) - 26, 0))
    y = pad_height(x, z) - 0.58 * np.maximum(edge - 2, 0) ** 2
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    ply("liner", points, grid_faces(x.shape[1], x.shape[0]))
    s.mesh(
        "liner", "charcoal", TRAY, (0, YAW, 0), normal_map="pile", normal_strength=0.85
    )


def sorting_tray(s):
    form = rounded(43, 26)
    s.surface(
        "tray",
        "walnut_lip",
        TRAY,
        [
            (0, 0),
            (8.4, 0),
            (9, 0),
            (10, 0.6),
            (10.85, 1.8),
            (11, 3),
            (11, 14),
            (10.9, 15),
            (10.1, 15.9),
            (9.3, 16),
            (5.4, 16),
            (4.5, 15.9),
            (4, 15),
            (4, 5.5),
            (3.8, 5),
            (0, 5),
        ],
        YAW,
        form=form,
        unwrap=veneer_uv,
        normal_map="lip_nor",
    )
    for name, r, h in [("trim", 10.99, 4), ("rim", 7, 16)]:
        s.surface(name, "brass", TRAY, band(r, h, 0.38), YAW, form=form)
    velvet_pad(s)
    s.surface("piping", "charcoal", TRAY, band(3.28, 8.89, 0.59), YAW, form=form)

    def local(x, z):
        return place(TRAY, YAW, (x, BED, z))

    folding_loupe(s, local(-23, 2))
    points = cut_brilliant()
    tilt, yaw = 43, -4
    t, a = radians(tilt), radians(yaw - YAW)
    x, y, z = points.T
    forward = z * cos(t) + y * sin(t)
    x_pad = 12 + x * cos(a) + forward * sin(a)
    z_pad = 1 + forward * cos(a) - x * sin(a)
    heights = y * cos(t) - z * sin(t)
    lift = np.max(pad_height(x_pad, z_pad) - heights)
    p = place(TRAY, YAW, (12, lift - 0.09, 1))
    s.mesh("brilliant", "diamond", p, (tilt, yaw, 0))
    top = points[:, 1].max()
    hero = place(p, yaw, (0, top * cos(t), top * sin(t)))
    for name, x, z, w, d, yaw, absorption in [
        ("emerald", -0.3, 11, 5.3, 3.8, 27, [294, 14, 76]),
        ("garnet", 13, 15, 3.8, 2.85, -18, [14, 489, 251]),
    ]:
        # Truncated pavilion and narrow concentric terraces of a step cut.
        rows = []
        shape = np.array(
            [
                [1, -0.57],
                [0.71, -1],
                [-0.71, -1],
                [-1, -0.57],
                [-1, 0.57],
                [-0.71, 1],
                [0.71, 1],
                [1, 0.57],
            ]
        )
        for radius, height in [
            (0, 0),
            (0.38, 0),
            (0.69, 0.33),
            (1, 0.73),
            (1, 0.79),
            (0.89, 0.94),
            (0.75, 1.055),
            (0.59, 1.11),
            (0, 1.11),
        ]:
            rows.append(
                np.column_stack(
                    (
                        shape[:, 0] * w * radius,
                        np.full(8, height * d),
                        shape[:, 1] * d * radius,
                    )
                )
            )
        rings(name, rows, True)
        s.media[name] = {
            "type": "homogeneous",
            "sigma_a": absorption,
            "sigma_s": [0, 0, 0],
        }
        s.mesh(
            name,
            name,
            local(x, z) - [0, 0.055, 0],
            (0, yaw, 0),
            interior_medium=name,
            exterior_medium="airlight",
        )
    return hero


def engraving(s):
    # Lay type along the front arc of the brass plate, in its local planar UVs.
    strip = Image.new("RGB", (2200, 140), (186, 137, 72))
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 97)
    draw = ImageDraw.Draw(strip)
    draw.text(
        (1100, 70),
        "8 ×   •   L A U R E N T   •   Ø 25",
        font=font,
        fill=(38, 24, 12),
        anchor="mm",
    )
    size = 1024
    v, u = (np.mgrid[:size, :size] / size - 0.5) * 85
    # PLY export reflects local X in the left-handed scene frame.
    x = np.rint(1100 - 24.65 * np.arctan2(u, v) * 50).astype(int)
    y = np.rint(70 + (np.hypot(u, v) - 24.65) * 50).astype(int)
    face = np.asarray(strip)[np.clip(y, 0, 139), np.clip(x, 0, 2199)]
    s.texture("engraving", face)
    s.materials["signed"] = {
        "type": "rough_conductor",
        "albedo": "engraving",
        "roughness": "brass_rough",
        "anisotropy": 0.32,
    }


def folding_loupe(s, p):
    first = len(s.objects)
    engraving(s)

    def knurl(r, h, t):
        if 3.9 <= h <= 13.1:
            r = r + 0.59 * np.maximum(
                0, (np.cos(t * 112 + h * 2.9) + np.cos(t * 112 - h * 2.9)) * 0.5
            )
        return r * np.cos(t), -r * np.sin(t)

    body = [
        (22, 0),
        (26.3, 0),
        (26.8, 0.15),
        (27, 0.6),
        (27, 1),
        (26.85, 1.25),
        (26.9, 1.6),
        (27.5, 1.95),
        (27.5, 2.7),
        (27.4, 3.2),
        (27.05, 3.7),
    ]
    body.extend((27, h) for h in np.linspace(4, 13, 51))
    body.extend(
        [
            (27.05, 13.3),
            (27.5, 13.7),
            (27.5, 14.4),
            (27.4, 14.9),
            (27, 15),
            (22, 15),
            (21.9, 14.7),
            (21.9, 13),
            (22, 12.7),
            (22, 5),
            (21.9, 4.7),
            (21.9, 0.45),
            (22, 0),
        ]
    )
    s.surface("knurl", "brass", p, body, n=448, form=knurl, normal_map="brass_nor")
    for name, h in [("lip", 14.8), ("heel", 2.45)]:
        s.surface(name, "gold", p, band(27.5, h, 0.24))
    s.surface(
        "retainer",
        "ebony",
        p,
        [
            (20.5, 11.7),
            (21.88, 11.7),
            (21.88, 15.3),
            (21.65, 15.57),
            (21, 15.57),
            (20.58, 15.26),
            (20.5, 11.7),
        ],
    )

    # Folding finger tang: the swing pivot projects beyond the barrel.
    def tang(r, h, t):
        length = np.maximum(-np.sin(-t), 0) ** 5 * max(0, (r - 22) / 5) * 12
        return r * np.cos(t), -r * np.sin(t) - length

    s.surface(
        "tang",
        "signed",
        p,
        [
            (22, 15),
            (26.5, 15),
            (27, 15.28),
            (27, 16.58),
            (26.65, 16.94),
            (26.4, 17),
            (22.45, 17),
            (22, 16.62),
            (22, 15),
        ],
        YAW,
        form=tang,
        normal_map="brass_nor",
    )
    s.surface("bead", "gold", p, band(22.82, 17, 0.19))
    screw = place(p, YAW, (0, 0, -33))
    s.surface(
        "stud",
        "gold",
        screw,
        [
            (0, 13),
            (3, 13),
            (3, 15),
            (2.3, 15),
            (2.3, 17),
            (3.8, 17),
            (4, 17.33),
            (3.9, 18.3),
            (3.4, 18.78),
            (2, 18.92),
            (0, 18.92),
        ],
    )
    s.add("cube", "ebony", screw + [0, 18.92, 0], (4.5, 0.04, 0.57), (0, -18, 0))
    profile = [(r, 2.4 + 4.35 * (r / 22) ** 2) for r in np.linspace(0, 22, 32)]
    profile.extend((r, 15.8 - 4.9 * (r / 22) ** 2) for r in np.linspace(22, 0, 32))
    s.surface("triplet", "loupe", p, profile)
    # Scale the whole 40 mm barrel design to a pocket 25 mm clear aperture.
    for obj in s.objects[first:]:
        trs = obj["transform"]
        trs["scale"] = (np.asarray(trs["scale"]) * 0.625).tolist()
        base = np.asarray(metres(p))
        trs["translate"] = (base + (trs["translate"] - base) * 0.625).tolist()


def grading_sheet(s):
    rng = np.random.default_rng(744)
    image = Image.new("RGB", (2044, 2128), "#e6d9bb")
    draw = ImageDraw.Draw(image)
    ink = "#253337"
    red = "#8a3920"
    muted = "#786746"

    def text(x, y, label, size, color=ink, face=""):
        font = ImageFont.truetype(
            f"/System/Library/Fonts/Supplemental/Georgia{face}.ttf", size
        )
        draw.text((x, y), label, font=font, fill=color, anchor="mm")

    for inset, width in [(37, 4), (48, 1)]:
        draw.rectangle(
            (inset, inset, image.width - inset, image.height - inset),
            outline=muted,
            width=width,
        )
    text(515, 142, "ATELIER  •  DE  TAILLE", 68, face=" Bold")
    text(
        509,
        234,
        "B R I L L I A N T    /    É T U D E    D E    P R O P O R T I O N S",
        24,
        red,
    )
    draw.line((84, 289, 1950, 289), fill=ink, width=4)
    draw.line((84, 299, 1950, 299), fill=muted, width=2)
    text(1480, 180, "Nº  074   –   18     /     ANVERS", 49, red, " Italic")

    def points(x, y, r, count, offset=0):
        return [
            (
                x + cos((i + offset) * 2 * pi / count) * r,
                y + sin((i + offset) * 2 * pi / count) * r,
            )
            for i in range(count)
        ]

    for k, cx in enumerate([483, 1242]):
        cy = 654
        for r in (305, 322):
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=muted, width=2)
        for i in range(72):
            draw.line(
                (
                    points(cx, cy, 322, 72)[i],
                    points(cx, cy, 343 if i % 3 == 0 else 331, 72)[i],
                ),
                fill=muted,
                width=3,
            )
        for i in range(-340, 345, 20):
            draw.line((cx + i, cy, cx + i + 8, cy), fill=red, width=2)
            draw.line((cx, cy + i, cx, cy + i + 8), fill=red, width=2)
        girdle = points(cx, cy, 300, 32)
        crown = points(cx, cy, 300 * (0.805 if not k else 0.245), 8, 0.5)
        table = points(cx, cy, 300 * TABLE if not k else 0, 8)
        for i in range(8):
            for j in (0, 2, 4):
                draw.line((crown[i], girdle[(4 * i + j) % 32]), fill=ink, width=6)
            for j in (0, 1):
                draw.line((crown[i], table[(i + j) % 8]), fill=ink, width=6)
        draw.polygon(girdle, outline=ink, width=7)
        draw.polygon(table, outline=ink, width=7)
        text(cx, 1106, ["I.   Couronne", "II.   Pavillon"][k], 46, face=" Italic")
    for i, label in enumerate(
        ["DIAMÈTRE", "PROFONDEUR", "SYMÉTRIE", "PURETÉ", "COULEUR"]
    ):
        x = 254 + i * 380
        text(x, 1345, label, 34)
        text(
            x,
            1460,
            [
                f"{DIAMETER:.2f} mm".replace(".", ","),
                f"{DEPTH * 50:.1f} %".replace(".", ","),
                "Excellente",
                "VVS 1",
                "D",
            ][i],
            62,
            red,
            " Italic",
        )
        draw.line((x - 164, 1532, x + 164, 1532), fill=muted, width=2)
    text(579, 1835, "Maison  Laurent   /   Diamantaires", 58, ink, " Italic")
    # Printed metric scale (14 px per mm) and a graphite inspection tick.
    for i in range(31):
        u = 110 + i * 14
        draw.line((u, 1196, u, 1196 + (35 if i % 5 == 0 else 17)), fill=muted, width=2)
    text(586, 1210, "mm", 29, muted)
    tick = np.array(
        [(111, 461), (125, 486), (137, 504), (150, 473), (171, 431), (199, 390)]
    )
    for i in range(5):
        stroke = tick + rng.normal(0, 1.65, tick.shape)
        draw.line(
            [tuple(p) for p in stroke],
            fill=(90 + i * 7, 86 + i * 6, 79 + i * 5),
            width=3,
        )
    # Tooth, sizing and oxidation share a surface field, including the oily
    # smudge where the reader lifts the corner with a thumb.
    shape = (image.height, image.width)
    y, x = np.indices(shape, dtype=np.float32)
    edge = np.minimum.reduce([x, y, image.width - x, image.height - y])
    cloud = noise(rng, shape, 27, 24) + 0.46 * noise(rng, shape, 145, 128)
    age = np.exp(-edge / 54) * np.clip(1 + 0.31 * cloud, 0, 1.8)
    thumb = np.exp(-(((x - 86) / 86) ** 2) - ((y - 348) / 127) ** 2)
    thumb *= 1 + 0.28 * np.cos(0.94 * np.hypot(x - 137, y - 333) + cloud)
    fibre = streaks(rng, shape, 135000, 6)
    tooth = (
        noise(rng, shape, *shape) + 0.68 * noise(rng, shape, 1190, 989) + 1.45 * fibre
    )
    crease = np.exp(-(((x + y - 224) / 6) ** 2))
    values = np.asarray(image.filter(ImageFilter.GaussianBlur(0.72)), dtype=np.float32)
    values += (4.7 * tooth + 3.1 * cloud - 24 * thumb - 19 * crease)[..., None]
    values -= age[..., None] * [13, 21, 33]
    s.texture("appraisal", values, clamp=True)
    s.relief(
        "paper",
        0.089 * tooth + 0.15 * fibre - 0.35 * crease,
        np.clip(0.73 + 0.052 * tooth - 0.22 * thumb + 0.04 * cloud, 0.38, 0.96),
        clamp=True,
    )


def report(s):
    grading_sheet(s)
    x, z = np.meshgrid(np.linspace(-73, 73, 147), np.linspace(-76, 76, 153))
    u, v = x + 73, z + 76
    fold = u + v - 16
    height = (0.53 + 0.31 * np.sin(v * 0.058)) * np.exp(-u / 4.3)
    height += 0.43 * np.exp(-v / 7) + 0.56 * np.exp(-(152 - v) / 4.1)
    height += 0.48 * np.exp(-(146 - u) / 7.5)
    height += 1.36 * (np.minimum(0, fold) / 16) ** 2 + 0.17 * np.exp(
        -((fold / 0.88) ** 2)
    )
    thickness = 0.31
    assert 0 < height.min() and height.max() < 2.5
    back = np.column_stack((x.ravel(), height.ravel(), z.ravel()))
    vertices = np.vstack((back + [0, thickness, 0], back))
    count = len(back)
    top = grid_faces(x.shape[1], x.shape[0])
    indices = np.arange(count).reshape(x.shape)
    edge = np.r_[
        indices[:-1, 0], indices[-1, :-1], indices[:0:-1, -1], indices[0, :0:-1]
    ]
    end = np.roll(edge, -1)
    faces = np.vstack(
        (
            top,
            top[:, ::-1] + count,
            np.column_stack((edge, edge + count, end)),
            np.column_stack((end, edge + count, end + count)),
        )
    )
    ply("certificate", vertices, faces, uv=vertices[:, [0, 2]] / [146, 152] + 0.5)
    s.mesh("certificate", "paper", PAPER, (0, PAPER_YAW, 0), normal_map="paper_nor")
    tweezers(s, thickness)


def tweezers(s, paper_height):
    # The tips project over the tray. Weight is carried by the lip and the
    # joined end of the handle on the document, rather than by the jaws.
    yaw = -17
    # Lower edge of the outer arm meets the rounded shoulder of the rail
    # at 35.8 mm from its tip. Its heel is the second point of contact.
    a = np.arcsin((15.9 - paper_height) / (127 - 35.8))
    tilt = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])
    tip = np.array([-9, paper_height + 127 * sin(a), 26])
    for sign, side in [(1, "outer"), (-1, "inner")]:
        sections = [
            (0, 2.56, 0.5, 0.5),
            (0.6, 2.6, 0.7, 0.75),
            (9, 3.37, 1.1, 1.56),
            (27, 5.1, 1.35, 4.4),
            (38, 5.36, 1.4, 5.9),
        ]
        for i in range(39):
            for delta, gauge in [(0, 1.42), (0.43, 1.68), (0.73, 1.66), (1.2, 1.42)]:
                x = 39 + i * 1.35 + delta
                sections.append((x, 5.36 - 0.048 * (x - 39), gauge, 6.2))
        sections.extend(
            [
                (96, 2.47, 1.42, 6.2),
                (116, 0.97, 1.54, 6.2),
                (122, 0.85, 1.69, 6.2),
                (126, 0.85, 1.69, 5.8),
                (127, 0.85, 1.69, 5),
            ]
        )
        rows = []
        for x, m, w, h in sections:
            y = np.array([0, 0, 0.08, h - 0.08, h, h, h - 0.08, 0.08])
            z = m * sign + np.array(
                [
                    -w / 2 + 0.07,
                    w / 2 - 0.07,
                    w / 2,
                    w / 2,
                    w / 2 - 0.07,
                    -w / 2 + 0.07,
                    -w / 2,
                    -w / 2,
                ]
            )
            rows.append(np.column_stack((np.full(8, x), y, z)))
        rows = (
            [np.repeat(row.mean(0)[None, :], 8, axis=0) for row in rows[:1]]
            + rows
            + [np.repeat(rows[-1].mean(0)[None, :], 8, axis=0)]
        )
        rings("forceps_" + side, [row[::-1] @ tilt for row in rows], True)
        s.mesh("forceps_" + side, "brass", tip, (0, yaw, 0), normal_map="brass_nor")
    for x in (118, 123):
        s.add(
            "sphere",
            "gold",
            place(tip, yaw, np.array([x, 3, 0]) @ tilt),
            (1.7, 1.7, 2.05),
        )


def jewel_case(s):

    yaw = CASE_YAW
    p = CASE
    base = rounded(23, 21)
    s.surface(
        "case",
        "seal",
        p,
        [
            (0, 0),
            (7, 0),
            (9, 1),
            (10, 2),
            (11, 6),
            (11, 20),
            (10.8, 22),
            (10, 23),
            (8, 23.5),
            (0, 23.5),
        ],
        yaw,
        form=base,
        normal_map="pile",
    )
    s.surface("case_trim", "brass", p, band(11, 20.2, 0.51), yaw, form=base)
    s.surface(
        "cushion",
        "silk",
        p,
        [(0, 23.5), (6, 23.5), (6.4, 24), (5.5, 25.9), (4, 26.8), (0, 27)],
        yaw,
        form=base,
    )
    hinge = place(p, yaw, (0, 23.5, -31))
    angle = 64
    lid = (
        hinge
        + [0, 31 * sin(radians(angle)), 0]
        + place((0, 0, 0), yaw, (0, 0, 31 * cos(radians(angle))))
    )
    s.surface(
        "lid",
        "seal",
        lid,
        [(0, 0), (10, 0), (11, 1), (11, 10), (10, 15), (8, 17), (5, 18), (0, 18.5)],
        yaw,
        tilt=-angle,
        form=base,
        normal_map="pile",
    )
    s.surface(
        "silk",
        "silk",
        lid,
        [(0, -2.5), (4, -2.25), (6, -1.7), (6.5, 0), (0, 0)],
        yaw,
        tilt=-angle,
        form=base,
    )
    s.surface("lid_trim", "gold", lid, band(8.7, 0, 0.45), yaw, tilt=-angle, form=base)
    s.add("sphere", "brass", place(p, yaw, (0, 16, 31.8)), (4.3, 3, 1.3), (0, yaw, 0))
    seat = place(p, yaw, (0, 35.8, 4))
    s.surface(
        "wedding_band",
        "gold",
        seat,
        [
            (9.25, -2),
            (10, -2),
            (10.56, -1.66),
            (10.64, 0),
            (10.56, 1.66),
            (10, 2),
            (9.25, 2),
            (9.1, 1.66),
            (9.1, -1.66),
            (9.25, -2),
        ],
        yaw,
        tilt=90,
    )
    # The band sinks into the cushion slot; four claws carry the smaller
    # solitaire above the band so no metal cuts through its pavilion.
    s.add("mesh", "diamond", seat + [0, 10.77, 0], 6.3, (0, yaw, 0), file=STONE)
    for x in (-3.22, 3.22):
        for z in (-1.69, 1.69):
            s.add("sphere", "gold", place(seat, yaw, (x, 12, z)), (0.62, 2.64, 0.62))


def whisky(s):
    p = COASTER
    s.surface(
        "coaster",
        "hide",
        p,
        [
            (0, 0),
            (46, 0),
            (47, 0.35),
            (47.35, 1),
            (47.35, 3.2),
            (46.9, 3.8),
            (45, 4),
            (0, 4),
        ],
        normal_map="pile",
        normal_strength=0.55,
    )
    for r in [43, 45]:
        s.surface("welt" + str(r), "aged", p, band(r, 4, 0.21))
    foot = np.array(p) + [0, 4, 0]
    s.media["malt"] = {
        "type": "homogeneous",
        "sigma_a": [1.15, 20, 73],
        "sigma_s": [0.12, 0.08, 0.04],
        "g": 0.32,
    }

    # Fluting is restricted to the exterior; dry and wetted sections and the
    # meniscus end on the same circular contact line, with no overlapping glass.
    def flutes(r, h, t):
        if 5 <= h <= 62 and r > 36:
            cut = (0.5 + 0.5 * np.cos(20 * t)) ** 0.61
            r = r - 1.6 * cut * min(1, (h - 5) / 8, (62 - h) / 26)
        return r * np.cos(t), -r * np.sin(t)

    dry = [
        (0, 1),
        (24, 1),
        (29, 0.65),
        (30, 0),
        (34, 0),
        (35, 0.12),
        (36, 0.6),
        (37, 1.65),
        (37.4, 3.8),
        (37.5, 5),
        (37.5, 7),
        (37.5, 11),
        (37.5, 14),
        (37.6, 36),
        (37.72, 44),
        (37.92, 56),
        (38, 62),
        (38, 65),
        (38, 75),
        (37.96, 75.6),
        (37.68, 76),
        (37.1, 76.4),
        (36.55, 76.4),
        (35.95, 76.1),
        (35.64, 75.6),
        (35.5, 75),
        (35.45, 72),
        (35, 61),
        (34.5, 48),
        (34, 39),
    ]
    wet = [
        (0, 11.5),
        (27, 11.5),
        (29, 11.6),
        (30.75, 12.05),
        (32.4, 13.3),
        (32.9, 14.4),
        (33.2, 16.3),
        (33.25, 19),
        (34, 39),
    ]
    pool = [
        (34 - d, 39 - 1.55 * (1 - np.exp(-d / 1.17)))
        for d in (0, 0.12, 0.33, 0.68, 1.1, 1.6, 2.1, 3.2, 5, 8, 12, 22, 34)
    ]
    s.surface("fluted_crystal", "glass", foot, dry, n=320, form=flutes)
    s.surface("wetted", "wet", foot, wet, n=320, interior_medium="malt")
    s.surface("meniscus", "whisky", foot, pool, n=320, interior_medium="malt")
    # Fine beads collect just above the cold liquid, following the flutes.
    rng = np.random.default_rng(59)
    beads = []
    for angle, h in rng.uniform([-2.8, -0.5], [30, 48], (104, 2)):
        radius = rng.uniform(0.074, 0.32)
        x, z = flutes(37.6 + (h - 36) * 0.015, h, angle)
        beads.append(
            {
                "translate": metres(foot + [x, h, z]),
                "scale": metres([radius, radius * 1.26, radius]),
            }
        )
    s.objects.append({"type": "sphere", "material": "water", "instances": beads})


if __name__ == "__main__":
    main()
