"""Morning Conservatory. Run `uv run scripts/gen_scene_conservatory.py` to rebuild.

Model in millimetres, with +Y up, +Z near, and the bench at Y = 0.
The fruit models and their cubemap textures come from assets/hero_optics.
"""
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0"]
# ///

import json
from math import acos, atan2, cos, degrees, exp, pi, radians, sin, tau
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "assets/scene_conservatory"
OPTICS = ROOT / "assets/hero_optics"
UP = np.array([0.0, 1.0, 0.0])
SAUCER = np.array([139, 0, 17])
CLOCHE = np.array([-66, 0, 9])
JAR = np.array([-148, 0, 103])
FRUIT = np.array([43, 0, 78])
BOARD_ANGLE = 9
FRONT = 172
PITCH = 91
WOOD = ROOT / "assets/scans_wood/weathered_brown_planks"
ATLAS = 2048
TIMBER = 1800 * ATLAS / 4096
APRON = 38


def build():
    DIR.mkdir(exist_ok=True)
    scene = Garden()
    palette(scene)
    greenhouse(scene)
    bench_name = "potting_bench"
    scene.mesh(
        f"scene_conservatory/{bench_name}",
        "oak",
        rot=[0, BOARD_ANGLE, 0],
        normal_map="oak_nor",
    )
    plumes(scene)
    atomizer(scene)
    cloche(scene)
    cutting(scene)
    fruit_face = harvest(scene)
    bench(bench_name, scene.contacts)
    eye = np.array([53.0, 437.0, 1335.0])
    target = np.array([-3.0, 99.0, 0.0])
    print(f"Focal point: {fruit_face} mm")
    focus = float((fruit_face - eye) @ unit(target - eye)) / 1000
    data = {
        "render": {
            "width": 1280,
            "height": 800,
            "spp": 128,
            "max_depth": 16,
            "sampler": "halton",
            "integrator": "adaptive",
            "firefly_clamp": 8.5,
        },
        "camera": {
            "type": "realistic",
            "preset": "nikkor_z_85_f12",
            "eye": metres(eye),
            "target": metres(target),
            "sensor_width": 36,
            "focus_distance": focus,
            "f_number": 2.2,
            "aperture_blades": 11,
            "spectral_lens": False,
        },
        "postprocess": {
            "denoise": True,
            "denoise_blend": 1.0,
            "exposure": 1.67,
            "tonemap": "aces",
            "bloom": True,
            "bloom_threshold": 1.35,
            "bloom_intensity": 0.055,
            "vignette": 0.12,
        },
        "environment": {
            "type": "physical_sky",
            "sun_direction": [0.96, 0.54, -0.376],
            "sun_angular_radius_deg": 0.63,
            "sun_radiance": [35000, 41400, 52300],
            "turbidity": 2.1,
            "ground_albedo": [0.354, 0.413, 0.399],
        },
        "lights": [
            {
                "type": "directional",
                "direction": [0.96, 0.54, -0.376],
                "radiance": [10.9, 8.7, 5.1],
            }
        ],
        "textures": scene.textures,
        "materials": scene.materials,
        "media": scene.media,
        "objects": scene.objects,
    }
    # One strand or transform per line keeps the generated file diffable.
    chunks = []
    for obj in data["objects"]:
        for key in ("curves", "instances"):
            if key in obj:
                chunks.append(
                    "[\n"
                    + ",\n".join(
                        json.dumps(c, separators=(",", ":"), allow_nan=False)
                        for c in obj[key]
                    )
                    + "\n]"
                )
                obj[key] = "@array"
    payload = json.dumps(data, indent=2, allow_nan=False)
    for chunk in chunks:
        payload = payload.replace('"@array"', chunk, 1)
    (ROOT / "scenes/hero_morning_conservatory.json").write_text(payload + "\n")
    print(f"{len(scene.objects)} objects; focus {focus:.9f} m")


def metres(v):
    return (np.asarray(v) / 1000).round(8).tolist()


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def transform(pos, scale=1, rot=(0, 0, 0)):
    return {"translate": metres(pos), "scale": metres(scale), "rotate_deg": rot}


class Garden:
    def __init__(self):
        self.objects = []
        self.textures = {}
        self.materials = {}
        self.media = {}
        self.contacts = []

    def add(self, kind, mat, pos=(0, 0, 0), scale=1, rot=(0, 0, 0), **params):
        assert mat in self.materials, mat
        self.objects.append(
            dict(
                type=kind, material=mat, transform=transform(pos, scale, rot), **params
            )
        )

    def texture(self, name, file, scale=(1, 1)):
        self.textures[name] = {
            "type": "normal" if name.endswith("_nor") else "image",
            "file": "../" + str(file.relative_to(ROOT)),
            "linear": not name.endswith("_diff"),
            "scale": scale,
        }

    def mesh(self, model, mat, *args, **params):
        self.add("mesh", mat, *args, file=f"../assets/{model}.ply", **params)

    def lathe(self, name, mat, pos, profile, rot=(0, 0, 0), n=128, **params):
        """Sweep the section from underside to crown; drop degenerate pole faces."""
        a = np.linspace(0, tau, n + 1)
        r, y = np.array(profile, float).T[:, :, None]
        xyz = np.stack(np.broadcast_arrays(r * np.cos(a), y, -r * np.sin(a)), axis=-1)
        h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
        v = h / h[-1]
        if mat == "clay":
            # Align the mineral line to the water table on both vessel shapes.
            v = 0.96 * y[:, 0] / y.max() + 0.04 * v
            # Small wheel wobble and an uneven fired lip, with the foot kept level.
            wobble = 1 + 0.008 * np.cos(3 * a) + 0.004 * np.sin(7 * a)
            xyz[..., [0, 2]] *= wobble[:, None]
            xyz[..., 1] += (y / y.max()) ** 3 * (
                0.56 * np.sin(4 * a) + 0.19 * np.cos(13 * a)
            )
        elif name == "dais":
            # Cut the plinth from the unstained far end of the wood atlas.
            v = 0.02 + 0.23 * v
        uv = np.stack(np.meshgrid(a / tau, 1 - v), -1)
        grid = Surface()
        grid.patch(xyz, uv)
        self.mesh(grid.write(name), mat, pos, 1, rot, **params)


class Surface:
    def __init__(self):
        self.points = []
        self.faces = []
        self.uv = []
        self.count = 0

    def patch(self, points, uv=None):
        rows, cols = points.shape[:2]
        idx = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel() + self.count
        faces = idx[:, None] + [[0, 1, 1 + cols, 0, 1 + cols, cols]]
        self.faces.append(faces.reshape(-1, 3))
        self.points.append(points.reshape(-1, 3))
        if uv is not None:
            self.uv.append(uv.reshape(-1, 2))
        self.count += rows * cols

    def write(self, name):
        p = np.concatenate(self.points)
        f = np.concatenate(self.faces)
        a, b, c = p[f].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        good = np.linalg.norm(area, axis=1) > 1e-10
        f, area = f[good], area[good]
        _, weld = np.unique(p.round(6), axis=0, return_inverse=True)
        weld = weld.ravel()
        normals = np.zeros_like(p)
        for column in f.T:
            np.add.at(normals, weld[column], area)
        data = np.column_stack(
            [p, unit(normals[weld]), *([np.concatenate(self.uv)] if self.uv else [])]
        ).astype("<f4")
        assert np.isfinite(data).all(), name
        fields = ["x", "y", "z", "nx", "ny", "nz", "u", "v"][: data.shape[1]]
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(data)}",
            *("property float " + field for field in fields),
            f"element face {len(f)}",
            "property list uchar int vertex_indices",
            "end_header",
            "",
        ]
        tri = np.empty(len(f), dtype=[("size", "u1"), ("indices", "<i4", 3)])
        tri["size"], tri["indices"] = 3, f
        with (DIR / f"{name}.ply").open("wb") as stream:
            stream.write("\n".join(header).encode("ascii"))
            data.tofile(stream)
            tri.tofile(stream)
        return "scene_conservatory/" + name


def strand(points, r0, r1):
    return {"p": metres(points), "r0": metres(r0), "r1": metres(r1)}


def align_y(n):
    nx, ny, nz = unit(np.asarray(n, float))
    rx = degrees(acos(float(np.clip(ny, -1.0, 1.0))))
    ry = degrees(atan2(float(nx), float(nz)))
    return [round(rx, 4), round(ry, 4), 0.0]


def ring(r, y, t):
    return [(r + t * cos(a), y + t * sin(a)) for a in np.linspace(0, tau, 17)]


def palette(g):
    g.materials.update(
        air={"type": "medium_boundary"},
        iron={
            "type": "principled",
            "albedo": [0.022, 0.052, 0.044],
            "roughness": 0.38,
            "metallic": 0.56,
        },
        brass={
            "type": "rough_conductor",
            "albedo": [0.89, 0.56, 0.206],
            "roughness": 0.2,
        },
        bronze={
            "type": "rough_conductor",
            "albedo": [0.47, 0.24, 0.093],
            "roughness": 0.32,
        },
        glaze={
            "type": "principled",
            "albedo": [0.166, 0.35, 0.3],
            "roughness": 0.21,
            "specular": 0.64,
        },
        amber={"type": "dielectric", "ior": 1.51, "albedo": [0.99, 0.84, 0.59]},
        clear={"type": "dielectric", "ior": 1.50, "albedo": [0.983, 0.997, 0.99]},
        wetted={"type": "dielectric", "ior": 1.333 / 1.5},
        water={"type": "dielectric", "ior": 1.333},
        mist={
            "type": "wave_optics",
            "albedo": [0.987, 1, 0.993],
            "transmission": 0.999,
            "ior": 1.333,
            "particle_radius_um": 6.3,
            "packing_fraction": 0.27,
            "polydispersity": 0.07,
            "haze": 0.021,
            "roughness": 0.006,
        },
        twig={"type": "diffuse", "albedo": [0.159, 0.21, 0.045]},
        root={"type": "diffuse", "albedo": [0.63, 0.43, 0.207]},
        chaff={
            "type": "hair",
            "albedo": [0.93, 0.735, 0.42],
            "beta_m": 0.33,
            "beta_n": 0.35,
        },
        blonde={
            "type": "hair",
            "albedo": [0.99, 0.92, 0.72],
            "beta_m": 0.23,
            "beta_n": 0.29,
        },
        fern={"type": "principled", "albedo": [0.158, 0.44, 0.038], "roughness": 0.44},
        lime={"type": "principled", "albedo": [0.422, 0.643, 0.088], "roughness": 0.42},
        jade={"type": "principled", "albedo": [0.027, 0.179, 0.064], "roughness": 0.34},
        loam={"type": "diffuse", "albedo": [0.061, 0.026, 0.008]},
        sky={"type": "diffuse", "albedo": [0.47, 0.51, 0.55]},
    )
    for name in ("peel", "crown", "leaf", "oak", "clay", "china", "patina"):
        for mode in ("diff", "nor", "rough"):
            key = f"{name}_{mode}"
            file = (
                DIR / f"{key}.png"
                if name in {"oak", "clay", "china", "patina"}
                else OPTICS / f"citrus_{key}.png"
            )
            g.texture(key, file)
        g.materials[name] = {
            "type": "principled",
            "albedo": name + "_diff",
            "roughness": name + "_rough",
            "specular": 0.55,
        }
    g.materials["patina"]["metallic"] = 0.58
    workshop_maps()


def noise(rng, size, cols, rows):
    grid = rng.normal(size=(rows, cols)).astype("f")
    return np.asarray(
        Image.fromarray(grid).resize((size, size), Image.Resampling.BICUBIC)
    )


def maps(key, base, height, rough):
    dv, du = np.gradient(height)
    normal = unit(np.stack([-du, -dv, np.ones_like(du)], -1))
    save_maps(key, base, normal, rough)


def save_maps(key, base, normal, rough):
    for mode, v in [("diff", base), ("rough", rough), ("nor", normal * 0.5 + 0.5)]:
        assert np.isfinite(v).all(), key
        Image.fromarray((v * 255).clip(0, 255).astype("uint8")).save(
            DIR / f"{key}_{mode}.png"
        )


def scanned_planks(channel, mode):
    """Rip 91 mm boards from Poly Haven weathered_brown_planks (CC0), 1:1 texels."""
    # (column on the bench centreline, row at the front of the plank). The
    # first extends down the chipped front edge. No photographed seam sits
    # in the middle of a 3D board; the scan wraps only outside the camera.
    strips = [
        (3370, 3055),
        (2760, 845),
        (1570, 2095),
        (660, 1440),
        (3010, 3340),
        (2190, 188),
        (2720, 1143),
    ]
    with Image.open(WOOD / f"{channel}.png") as im:
        assert im.size == (4096, 4096)
        scan = np.asarray(im.convert(mode))
    pixels = np.arange(ATLAS)
    depth = (pixels + 0.5) * TIMBER / ATLAS - APRON
    board = np.floor(depth / PITCH).astype(int).clip(0, len(strips) - 1)
    cx, top = np.asarray(strips)[board].T
    col = (pixels[None, :] - ATLAS // 2 + cx[:, None]) % scan.shape[1]
    row = top + pixels - np.rint((APRON + board * PITCH) * ATLAS / TIMBER).astype(int)
    return scan[row[:, None], col]


def timber_maps():
    relief = scanned_planks("disp", "L")
    wood = scanned_planks("diff", "RGB").astype("f") / 255
    rough = scanned_planks("rough", "L").astype("f") / 255
    normal = scanned_planks("nor_gl", "RGB").astype("f") / 127.5 - 1
    # PLY V is flipped on import. Metal aligns the bitangent with increasing
    # image rows, whereas the scan uses the OpenGL +Y (up) convention.
    normal[..., 1] *= -1
    dv, du = np.gradient(relief.astype("f"))
    assert np.mean(du * normal[..., 0]) < 0 and np.mean(dv * normal[..., 1]) < 0

    # Register the old vessel prints in world space. Only the irregular tide
    # line uses noise; capillary streaks follow the photographed fibre relief.
    coord = (np.arange(ATLAS, dtype="f") + 0.5) * TIMBER / ATLAS
    x, z = np.meshgrid(coord - TIMBER / 2, FRONT + APRON - coord)
    rng = np.random.default_rng(451)
    wash = noise(rng, ATLAS, 23, 35) + 0.52 * noise(rng, ATLAS, 75, 118)
    fibre = (normal[..., 1] * 6).clip(-2, 2)
    fine = (rough - 0.57) * 9
    edge = (FRONT - z) % PITCH
    grime = np.exp(-np.minimum(edge, PITCH - edge) / 3.2)
    stain = np.zeros_like(x)
    salt = np.zeros_like(x)
    wet = np.zeros_like(x)
    a = radians(BOARD_ANGLE)
    for center, radius, dx, dz in [
        (SAUCER, 49, 17, 13),
        (JAR, 33, 18, 11),
        (CLOCHE, 73, 4, 6),
    ]:
        cx, _, cz = center
        wx = x * cos(a) + z * sin(a) - cx
        wz = z * cos(a) - x * sin(a) - cz
        # Water wicks along checks; an older offset print dries to a broken tide line.
        d = np.hypot(wx - dx, wz - dz) - radius + 0.49 * wash + 0.19 * fibre
        bloom = np.exp(-abs(d) / 1.35) + 0.42 * np.exp(-abs(d - 2.4) / 0.62)
        salt += bloom * (0.68 + 0.39 * wash + 0.31 * fine).clip(0, 1)
        stain += 0.22 * (1 - d / 3).clip(0, 1) + 0.37 * np.exp(-abs(d - 4) / 3)
        rim = np.hypot(wx, wz) - radius - 5 - 4.7 * wash - 1.3 * fibre
        wet += (1 - rim / 3).clip(0, 1)
        stain += 0.59 * (1 - rim / 9).clip(0, 1)
    wet = wet.clip(0, 1)
    salt *= 1 - 0.87 * wet
    wood *= (1 - 0.34 * stain.clip(0, 1) - 0.086 * wet - 0.36 * grime)[..., None]
    wood += salt[..., None] * [0.42, 0.45, 0.48]
    dv, du = np.gradient(0.13 * salt)
    normal[..., 0] -= du
    normal[..., 1] -= dv
    rough = (rough * (1 - 0.69 * wet) + 0.14 * salt).clip(0.13, 1)
    save_maps("oak", wood, unit(normal), rough)
    return relief


def workshop_maps():
    rng = np.random.default_rng(1098)

    def field(cols, rows):
        return noise(rng, 512, cols, rows)

    dust = field(512, 512)
    slip = field(21, 11) + 0.69 * field(65, 49) + 0.44 * field(240, 110)
    pits = (dust - 1.6).clip(0, 2)
    h = np.arange(512)[:, None] / 512
    line = h - 0.34 + 0.055 * field(13, 5) + 0.021 * slip
    wet = (0.5 - 8 * line).clip(0, 1)
    salts = np.exp(-abs(line) * 12) + 0.68 * np.exp(-abs(h - 0.926 + slip * 0.019) * 30)
    crust = ((0.84 * salts + 0.29 * slip + 0.15 * dust - 0.15) * 1.47).clip(0, 1)
    clay = [0.694, 0.377, 0.242] * (1 - 0.27 * wet[..., None])
    clay += (0.038 * slip + 0.045 * dust - 0.11 * pits)[..., None]
    maps(
        "clay",
        clay + (np.array([0.89, 0.847, 0.748]) - clay) * crust[..., None],
        0.12 * dust + 0.09 * slip - 0.23 * pits + 0.23 * crust,
        0.74 + 0.085 * dust - 0.32 * wet + 0.16 * crust,
    )
    tarnish = (0.53 * slip + 0.17 * dust - 0.21).clip(0, 1)
    maps(
        "patina",
        [0.64, 0.44, 0.229] + tarnish[..., None] * [-0.45, 0.02, 0.145],
        0.075 * dust + 0.19 * tarnish,
        0.35 + 0.46 * tarnish + 0.061 * dust,
    )
    maps(
        "china",
        [0.65, 0.711, 0.622]
        + (0.034 * slip + 0.013 * dust - 0.39 * pits**2)[:, :, None],
        0.017 * dust + 0.11 * slip - 0.12 * pits,
        0.24 + 0.034 * slip + 0.04 * pits,
    )


def greenhouse(g):
    g.media["airlight"] = {
        "type": "homogeneous",
        "sigma_s": [0.055, 0.055, 0.051],
        "sigma_a": [0.002, 0.003, 0.008],
        "g": 0.38,
    }
    g.add("cube", "air", [0, 421, -310], [2600, 990, 1230], interior_medium="airlight")
    lo = [-6, 0.015, -10]
    hi = [6, 1.3, -2]
    g.media["cumulus"] = {
        "type": "procedural_cloudscape",
        "cloud_genus": "cumulus",
        "coverage": 0.47,
        "wind_shear": 0.16,
        "noise_scale": 1.5,
        "noise_threshold": 0.43,
        "macro_resolution": [32, 8, 24],
        "bounds_min": lo,
        "bounds_max": hi,
        "sigma_s": [3.5] * 3,
        "sigma_a": [0.006] * 3,
        "seed": 361,
    }
    g.add(
        "cube", "air", [0, 657.5, -6000], [12000, 1285, 8000], interior_medium="cumulus"
    )
    # Tall glazing bars with a rolled central bead and diagonal bracing.
    for x in range(-748, 900, 252):
        g.add("cube", "iron", [x, 390, -678], [28, 1700, 30])
        g.add("cube", "bronze", [x, 390, -661], [6, 1700, 5])
        g.add("cube", "clear", [x + 126, 390, -681], [224, 1700, 4])
        g.add("cube", "iron", [x + 63, 117, -661], [13, 232, 10], [0, 0, -33])
        g.add("cube", "iron", [x - 63, 117, -661], [13, 232, 10], [0, 0, 33])
    g.add("cube", "iron", [0, 294, -680], [2300, 24, 44])
    for i in range(-4, 5):
        g.add("cube", "iron", [740, 400, 210 * i + 10], [36, 1600, 26])
        g.add("cube", "iron", [0, 574, 210 * i + 10], [1750, 26, 25], [0, 0, 5])
    for i in range(-3, 4):
        g.add("cube", "iron", [176 * i, 517 + 15 * i, 0], [24, 31, 1900], [0, 0, 5])
    # Warm shafts through an open sash, with cooler reflection strips in the opposite windows.
    g.add(
        "rectangle",
        "sky",
        [-557, 397, -318],
        [108, 76, 1],
        [32, 57, 0],
        emission=[52, 64, 69],
    )
    g.add(
        "rectangle",
        "sky",
        [525, 298, 238],
        [61, 183, 1],
        [20, -115, 0],
        emission=[35, 29, 21],
    )
    # Muntins interrupt the reflection of the high sash on both curved vessels.
    sash = Surface()
    for u in [(-1, -0.07), (0.014, 1)]:
        for v in [(-1, 0.19), (0.255, 1)]:
            sash.patch(np.array([[[x, y, 0] for x in u] for y in v], float))
    g.mesh(
        sash.write("sash"),
        "sky",
        [-455, 321, 384],
        [95, 148, 1],
        [31, 128, 0],
        emission=[18, 22, 24],
    )
    g.add(
        "rectangle",
        "sky",
        [20, 485, 232],
        [86, 34, 1],
        [70, 180, 0],
        emission=[36, 34, 30],
    )
    rng = Random(81)
    leaves = Surface()
    for x, z in [
        (-315, -456),
        (363, -524),
        (399, -581),
        (-693, -1520),
        (70, -1590),
        (-410, -1830),
        (680, -1950),
    ]:
        for i in range(13):
            a = i * 2.39
            width = rng.uniform(48, 133)
            tip = np.array(
                [x + width * cos(a), rng.uniform(105, 466), z + width * sin(a)]
            )
            for j in range(11):
                t = j / 12
                center = tip * t + np.array([x, -110, z]) * (1 - t)
                v = a + j * 2.39
                blade(
                    leaves,
                    center,
                    [76 * cos(v), rng.uniform(-48, 47), 76 * sin(v)],
                    rng.uniform(12, 26),
                    0.65 * sin(v),
                    17,
                )
    g.mesh(leaves.write("canopy"), "jade")
    flecks = Surface()
    for _ in range(42):
        cx = rng.uniform(-510, 510)
        cy = rng.uniform(30, 337)
        cz = rng.uniform(-1682, -1015)
        r = rng.uniform(3, 10)
        flecks.patch(
            np.array([[[cx + u * r, cy + v * r, cz] for u in (-1, 1)] for v in (-1, 1)])
        )
    g.mesh(flecks.write("sunflecks"), "sky", emission=[12, 10, 6])


def blade(surface, base, delta, width, tilt, bow):
    d = unit(np.array(delta))
    side = unit(np.cross(UP, d))
    axis = side * cos(tilt) + np.cross(d, side) * sin(tilt)
    normal = np.cross(d, axis)
    t, u = np.meshgrid(np.linspace(0, 1, 13), np.linspace(-1, 1, 7))
    arch = np.sin(pi * t)
    w = width * (0.008 + arch**0.77 * (0.84 + 0.32 * t))
    fold = w * (
        0.28 * np.abs(u) + 0.137 * u * np.cos(t * 6) + 0.06 * u**3 * np.sin(19 * t)
    )
    p = (
        base
        + t[..., None] * np.asarray(delta)
        + (w * u)[..., None] * axis
        + fold[..., None] * normal
        + (bow * arch)[..., None] * UP
    )
    surface.patch(p)


def bench_height(contacts):
    # The scan resolves fibres finer than the triangles. Only band-limit the
    # geometry; the colour, normals and roughness retain every source texel.
    height = Image.fromarray(timber_maps()).filter(ImageFilter.GaussianBlur(2))
    relief = np.asarray(height, dtype="f")
    # Keep the Y=0 datum over each contact patch, allowing a triangle of
    # clearance and a smooth transition into the surrounding measured relief.
    mask = Image.new("L", height.size, 255)
    pen = ImageDraw.Draw(mask)
    a = radians(BOARD_ANGLE)
    for x, z, radius in contacts:
        u = (x * cos(a) - z * sin(a) + TIMBER / 2) * ATLAS / TIMBER
        v = (FRONT + APRON - x * sin(a) - z * cos(a)) * ATLAS / TIMBER
        r = (radius + 3.2) * ATLAS / TIMBER
        pen.ellipse((u - r, v - r, u + r, v + r), fill=0)
    blend = np.asarray(mask.filter(ImageFilter.GaussianBlur(2.6)), dtype="f")
    return relief, ((blend - 48) / 207).clip(0, 1)


def board_sample(image, uv):
    # Same texel centres and PLY V conversion as the Metal texture lookup.
    x = uv[..., 0] * ATLAS - 0.5
    y = (1 - uv[..., 1]) * ATLAS - 0.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    s, t = x - i, y - j
    i %= ATLAS
    k = (i + 1) % ATLAS
    return (1 - t) * ((1 - s) * image[j, i] + s * image[j, k]) + t * (
        (1 - s) * image[j + 1, i] + s * image[j + 1, k]
    )


def bench(name, contacts):
    relief, blend = bench_height(contacts)
    section = Surface()
    rng = np.random.default_rng(42)
    x = np.linspace(-565, 565, 566)
    for j in range(7):
        z = FRONT - PITCH * j
        # A few long torn chips in addition to the smaller nicks along the arris.
        chip = rng.exponential(0.28, len(x))
        for _ in range(17):
            center = rng.uniform(-350, 350)
            chip += rng.uniform(0.7, 3.8) * (
                1 - abs(x - center) / rng.uniform(4, 24)
            ).clip(0, 1)
        near = z - chip * 0.43
        far = z - PITCH + 2.4 + rng.normal(0, 0.26, len(x))
        edge = [
            (z, -33),
            (z, -6),
            (near, -1.87 - 0.7 * chip),
            (near - 0.43, -0.51 - 0.44 * chip),
            *(
                (depth, 0)
                for depth in np.linspace(
                    near - 1.74 - chip, far + 1.45, 145 if j < 2 else 55
                )
            ),
            (far + 0.32, -0.55),
            (far, -1.54),
            (far, -33),
            (z, -33),
        ]
        points = np.array(
            [np.stack(np.broadcast_arrays(x, y, depth), -1) for depth, y in edge]
        )
        uv = points[..., [0, 2]] / TIMBER + [0.5, 1 - (FRONT + APRON) / TIMBER]
        # Unwrap the exposed front edge, rather than stretching one row of grain.
        uv[:4, :, 1] -= points[:4, :, 1] / TIMBER
        face = uv[4:-4]
        h = board_sample(relief, face)
        # Approximately 1.8 mm peak-to-valley, plus a shallow cup across the grain.
        cup = 0.21 * np.linspace(-1, 1, len(face))[:, None] ** 2
        offset = ((h - np.median(h)) * 0.046).clip(-0.91, 0.91) + cup
        offset *= board_sample(blend, face)
        points[4:-4, :, 1] = offset
        points[2:4, :, 1] += offset[0]
        points[-4:-2, :, 1] += offset[-1]
        section.patch(points, uv)
    section.write(name)


def spills(g):
    rng = Random(774)
    g.materials.update(
        peat={"type": "diffuse", "albedo": [0.023, 0.012, 0.007]},
        litter={"type": "diffuse", "albedo": [0.27, 0.117, 0.026]},
    )
    grains = {"peat": [], "loam": [], "litter": []}
    flakes, pools = Surface(), Surface()
    drops = []
    angle = radians(BOARD_ANGLE)

    def supported(x, z, r):
        row = FRONT - (x * sin(angle) + z * cos(angle))
        return (
            row > 0
            and 4 + r < row % PITCH < PITCH - 5 - r
            and all(
                (x - cx) ** 2 + (z - cz) ** 2 > (radius + r) ** 2
                for (cx, _, cz), radius in [
                    (FRUIT, 38),
                    (SAUCER, 49),
                    (CLOCHE, 72),
                    (JAR, 32),
                ]
            )
        )

    # Soil spills in clumps, with a scattering of fine particles beyond the main fall.
    for cx, cz, count in [
        (92, 63, 54),
        (191, 44, 49),
        (154, 82, 61),
        (-16, 77, 68),
        (-97, 88, 34),
        (-131, 43, 26),
    ]:
        for _ in range(count):
            sigma = rng.uniform(3, 26)
            x, z = rng.gauss(cx, sigma), rng.gauss(cz, sigma * 0.67)
            r = 0.31 + 1.85 * rng.random() ** 3
            if supported(x, z, r):
                g.contacts.append((x, z, r * 1.6))
                mat = rng.choices(list(grains), weights=[6, 3, 1])[0]
                grains[mat].append(
                    transform(
                        [x, 0, z],
                        [r * 1.28, r * rng.uniform(0.44, 1.4), r * 0.73],
                        [0, rng.uniform(0, 180), 0],
                    )
                )
    # Also break the perfectly smooth soil silhouette inside the cloche.
    for _ in range(103):
        a, r = rng.uniform(0, tau), rng.uniform(4, 24)
        p = CLOCHE + [r * cos(a), 59 + 4 * (1 - (r / 26) ** 2) ** 0.5, r * sin(a)]
        grains[rng.choice(["loam", "peat"])].append(transform(p, rng.uniform(0.4, 1.9)))
    for mat, instances in grains.items():
        grit = Surface()
        points = []
        for h, width in [(-0.15, 0.78), (0.32, 1), (0.79, 0.54), (1, 0)]:
            ring_points = []
            for i in range(7):
                a, r = tau * i / 7 + 0.31 * h, width * rng.uniform(0.55, 1.19)
                ring_points.append(
                    [r * cos(a), h + r * rng.uniform(-0.19, 0.19), -r * sin(a)]
                )
            points.append(ring_points + ring_points[:1])
        grit.patch(np.array(points))
        g.mesh(grit.write("crumb_" + mat), mat, scale=1000, instances=instances)
    for x, z, length, yaw in [
        (183, 85, 8, 2.7),
        (94, 88, 6, 0.9),
        (-77, 107, 9, 0.52),
        (146, 79, 4, 1.2),
        (-124, 54, 6, 2.3),
        (-11, 114, 7, 2.9),
    ]:
        g.contacts.append((x, z, length * 1.1))
        t, w = np.meshgrid(np.linspace(0, 1, 10), np.linspace(-1, 1, 5))
        v = (0.17 + 0.61 * np.sin(pi * t)) * w * (0.21 + 0.04 * np.sin(33 * t))
        y = 0.24 * (1 - t) ** 3 + 0.43 * v * w + 0.33 * t**6
        flakes.patch(
            [x, 0, z]
            + length
            * np.stack(
                [t * cos(yaw) + v * sin(yaw), y - y.min(), t * sin(yaw) - v * cos(yaw)],
                -1,
            )
        )
    g.mesh(flakes.write("dry_flakes"), "litter")
    for x, z, length, width in [
        (-65, 103, 13, 5),
        (-119, 131, 14, 5),
        (-106, 118, 5, 3),
        (118, 72, 7, 3),
    ]:
        g.contacts.append((x, z, length * 1.25))
        a = np.linspace(0, tau, 73)
        radius = (
            1
            + 0.102 * np.sin(3 * a + x)
            + 0.058 * np.cos(7 * a + z)
            + 0.038 * np.sin(11 * a)
        )
        rim = np.stack(
            [
                radius * length * np.cos(a),
                np.zeros_like(a),
                -radius * width * np.sin(a),
            ],
            -1,
        )
        pools.patch(
            np.array(
                [
                    [x, h, z] + r * rim
                    for r, h in [(1, -0.017), (0.96, 0.19), (0.79, 0.29), (0, 0.31)]
                ]
            )
        )
    g.mesh(pools.write("seepage"), "water")
    for _ in range(231):
        center, radius = rng.choice([(CLOCHE, 74), (JAR, 34), (SAUCER, 53)])
        a = rng.uniform(0, pi)
        d = radius + rng.expovariate(1 / 18)
        x, _, z = center + [d * cos(a), 0, d * sin(a)]
        r = 0.46 + 2.34 * rng.random() ** 3
        if supported(x, z, r):
            g.contacts.append((x, z, r * 1.32))
            drops.append(
                transform(
                    [x, -0.02, z], [1.32 * r, 0.74 * r, r], [0, rng.uniform(0, 180), 0]
                )
            )
    return drops


def plumes(g):
    pos = [174, 0, -106]
    g.contacts.append((pos[0], pos[2], 36))
    g.lathe(
        "pitcher",
        "china",
        pos,
        [
            (0, 0),
            (32, 0),
            (34, 1),
            (34, 4),
            (40, 7),
            (47, 15),
            (49, 31),
            (47, 57),
            (41, 78),
            (31, 88),
            (23, 94),
            (20, 105),
            (20, 116),
            (23, 119),
            (23, 122),
            (22, 124),
            (17, 124),
            (16, 123),
            (16, 95),
            (20, 79),
            (32, 33),
            (28, 8),
            (0, 8),
        ],
        normal_map="china_nor",
    )
    for y, r in [(102, 21), (111, 20), (114, 20)]:
        g.lathe(f"glaze_{y}", "glaze", pos, ring(r, y, 0.58))
    rng = Random(47)
    bunch = {"twig": [], "blonde": [], "chaff": []}
    for dx, h, dz, span in [
        (41, 196, 4, 46),
        (18, 208, -23, 51),
        (-9, 226, 18, 58),
        (-41, 204, 36, 56),
        (-69, 218, -21, 54),
        (-97, 187, 17, 44),
        (8, 210, 43, 37),
    ]:

        def spine(t, dx=dx, h=h, dz=dz):
            return np.array(pos) + [
                dx * t * (0.24 + 0.76 * t),
                105 + (h - 105) * t,
                dz * t,
            ]

        bunch["twig"].append(
            strand(
                [
                    spine(0),
                    spine(0) + [dx * 0.08, (h - 105) / 3, dz / 3],
                    spine(1) - [dx * 1.76 / 3, (h - 105) / 3, dz / 3],
                    spine(1),
                ],
                0.84,
                0.21,
            )
        )
        for j in range(280):
            f = rng.random()
            t = 1 - (1 - f) * span / (h - 105)
            start = spine(t)
            for _ in range(5):
                a = j * 2.39996 + rng.gauss(0, 0.14)
                v = (
                    rng.uniform(5, 14)
                    * (0.4 + 0.6 * sin(pi * f) ** 0.59)
                    * (1 - 0.57 * f**4)
                )
                lift = spine(t + rng.uniform(10, 22) / (h - 105)) - start
                fan = np.array([cos(a), 0, sin(a)]) * v
                bunch[rng.choice(["blonde", "chaff"])].append(
                    strand(
                        [
                            start,
                            start + fan * 0.53 + lift * 0.09,
                            start + fan * 0.84 + lift * 0.55,
                            start + fan + lift,
                        ],
                        0.167,
                        0.013,
                    )
                )
    for mat, curves in bunch.items():
        g.add("hair", mat, scale=1000, curves=curves)


def atomizer(g):
    pos = np.array([59, 0, -49])
    g.contacts.append((pos[0], pos[2], 34))
    yaw = 29
    a = radians(yaw)
    g.lathe(
        "flacon",
        "amber",
        pos,
        [
            (0, 0),
            (28, 0),
            (31, 1),
            (34, 4),
            (36, 9),
            (38, 21),
            (38, 44),
            (36, 53),
            (31, 62),
            (19, 68),
            (15, 71),
            (15, 79),
            (11, 79),
            (11, 68),
            (19, 63),
            (30, 55),
            (34, 41),
            (34, 20),
            (31, 9),
            (25, 5),
            (0, 5),
        ],
    )
    g.lathe(
        "pump",
        "brass",
        pos,
        [
            (0, 73),
            (17, 73),
            (18, 74),
            (18, 78),
            (17, 79),
            (17, 85),
            (18, 85),
            (18, 88),
            (14, 89),
            (12, 91),
            (11, 96),
            (8, 98),
            (7.7, 108),
            (9, 109),
            (9, 112),
            (4, 113),
            (4, 132),
            (14, 133),
            (15, 134),
            (15, 137),
            (13, 138),
            (0, 138),
        ],
    )
    for i, y in enumerate([8, 72, 81, 83, 104]):
        g.lathe(
            f"patina_{i}",
            "patina",
            pos,
            ring([35.7, 15, 17, 17, 7.8][i], y, 0.91),
            normal_map="patina_nor",
        )
    g.lathe(
        "loop",
        "brass",
        pos + [17 * cos(a), 102, -17 * sin(a)],
        ring(18, 0, 2.1),
        (90, yaw, 0),
    )
    g.lathe(
        "spout",
        "brass",
        pos + [0, 100, 0],
        [
            (0, 0),
            (3.8, 0),
            (3.8, 11),
            (3, 12),
            (3, 31),
            (5, 32),
            (5, 40),
            (4, 41),
            (1, 41),
            (1, 37),
            (0, 37),
        ],
        (75, yaw - 90, 0),
    )


def cloche(g):
    pos = CLOCHE
    g.contacts.append((pos[0], pos[2], 69))
    g.lathe(
        "dais",
        "oak",
        pos,
        [
            (0, 0),
            (65, 0),
            (67, 1),
            (67, 3),
            (72, 4),
            (74, 6),
            (74, 8),
            (70, 10),
            (70, 12),
            (73, 14),
            (73, 16),
            (72, 17),
            (0, 17),
        ],
        normal_map="oak_nor",
        normal_strength=0.53,
    )
    g.lathe("inlay", "brass", pos, ring(70.3, 11, 0.83))
    g.lathe("rolled_foot", "clear", pos, ring(66, 20, 3))

    # The thin wave-optics film sits just inside the hand-blown glass, facing the humid air.
    def dome(r):
        return [(r * cos(a), 118 + r * sin(a)) for a in np.linspace(0, pi / 2, 53)]

    g.lathe(
        "barrel",
        "clear",
        pos,
        [
            (66, 22.95),
            (66, 24),
            *dome(66),
            *reversed(dome(64)),
            (64, 24),
            (64, 22.95),
            (66, 22.95),
        ],
        n=192,
    )
    # The BSDF takes scalar haze. Fit adjacent sections to undulating isohumidity
    # lines instead of stacking several transmissive surfaces over each other.
    g.lathe("bell", "mist", pos, dome(63.6), n=192)
    a = np.linspace(0, tau, 193)
    variation = 3.2 * np.sin(7 * a) + 1.6 * np.sin(14 * a + 0.7) + 0.7 * np.sin(27 * a)
    lower = np.full_like(a, 23)
    for j, (top, haze) in enumerate(
        [(39, 0.125), (57, 0.084), (79, 0.051), (98, 0.031), (118, 0.021)]
    ):
        upper = top + variation * (1 if top < 118 else 0)
        mat = f"condensate_{j}"
        g.materials[mat] = dict(g.materials["mist"], haze=haze)
        film = Surface()
        film.patch(
            np.array(
                [
                    np.stack([63.6 * np.cos(a), y, -63.6 * np.sin(a)], -1)
                    for y in (lower, upper)
                ]
            )
        )
        g.mesh(film.write(mat), mat, pos)
        lower = upper
    g.lathe(
        "finial",
        "clear",
        pos,
        [
            (0, 182),
            (13, 182),
            (14, 183),
            (12, 185),
            (7, 187),
            (6, 190),
            (9, 192),
            (11, 196),
            (11.6, 200),
            (11, 204),
            (9, 207),
            (6, 209),
            (0, 210),
        ],
    )
    g.lathe(
        "seedling_pot",
        "clay",
        pos + [0, 17, 0],
        [
            (0, 0),
            (21, 0),
            (22, 1),
            (29, 36),
            (32, 36),
            (32, 46),
            (31, 47),
            (27, 47),
            (26, 45),
            (21, 9),
            (0, 9),
        ],
        normal_map="clay_nor",
    )
    g.add("sphere", "loam", pos + [0, 59, 0], [26, 4, 26])
    fern(g, pos + [0, 61, 0])

    def droplet_cap(name, running=False):
        theta = radians(72)
        r_base = sin(theta)
        c = cos(theta)
        # Watertight spherical cap with y >= 0: flat bottom at y = 0, tiny bevel to keep normals crisp.
        prof = [
            (0.0, 0.0),
            (0.55 * r_base, 0.0),
            (0.95 * r_base, 0.0),
            (0.99 * r_base, 0.015),
        ]
        for phi in np.linspace(pi / 2 - theta + 0.02, pi / 2, 12):
            prof.append((cos(phi), max(0.015, sin(phi) - c)))
        a = np.linspace(0, tau, 25)
        r_arr, y_arr = np.array(prof, float).T[:, :, None]
        xyz = np.stack(
            np.broadcast_arrays(r_arr * np.cos(a), y_arr, -r_arr * np.sin(a)), axis=-1
        )
        grid = Surface()
        if running:
            # Local +Z points down the wall. Thin the upstream end under gravity.
            tail = (0.61 + 0.54 * xyz[..., 2]).clip(0.07, 1)
            xyz[..., :2] *= tail[..., None]
            xyz[..., 0] += 0.084 * np.sin(4 * xyz[..., 2])
        grid.patch(xyz)
        return grid.write(name)

    rng = Random(87)
    drops, tears = [], []
    occupied = []
    for _ in range(960):
        angle = rng.uniform(-1.51, 1.51)
        s = 27 + 174 * rng.random() ** 1.48
        b = max(0, (s - 118) / 66)
        radius = min(1.76, 0.19 + rng.lognormvariate(-1.25, 0.89))
        normal = np.array([sin(angle) * cos(b), sin(b), cos(angle) * cos(b)])
        base_pt = pos + normal * 66.04 + [0, min(s, 118), 0]
        run = 40 < s < 115 and radius > 1.01 and rng.random() < 0.48
        stretch = rng.uniform(2.1, 3.6) if run else 1 + 0.16 * radius
        reach = radius * stretch
        if any(
            (angle - a) ** 2 * (66 * cos(b)) ** 2 + (s - y) ** 2 < (reach + r) ** 2
            for a, y, r in occupied
        ):
            continue
        occupied.append((angle, s, reach))
        group = tears if run else drops
        group.append(transform(base_pt, [radius, radius, reach], align_y(normal)))
    g.mesh(droplet_cap("droplet_cloche"), "water", scale=1000, instances=drops)
    g.mesh(droplet_cap("rivulet", running=True), "water", scale=1000, instances=tears)


def fern(g, base):
    groups = [Surface(), Surface()]
    stems = []
    for j in range(11):
        a = 2.4 * j
        lateral = np.array([sin(a), 0, cos(a)])
        cross = np.cross(UP, lateral)
        h = 29 + j * 6.2
        reach = 55 - 3.38 * j

        def spine(t, h=h, reach=reach, lateral=lateral):
            return (
                base
                + lateral * reach * (0.32 * t + 0.68 * t * t)
                + UP * (h * t + 43 * t * (1 - t))
            )

        stems.append(
            strand(
                [
                    base,
                    base + 0.32 * lateral * reach / 3 + UP * (h + 43) / 3,
                    spine(1) - 1.68 * lateral * reach / 3 - UP * (h - 43) / 3,
                    spine(1),
                ],
                0.83,
                0.21,
            )
        )
        for i in range(11):
            for sign in (-1, 1):
                t = 0.23 + (i + sign * 0.16) * 0.069
                length = 14 * sin(pi * t) ** 0.68
                delta = length * (cross * sign + 0.36 * lateral + 0.31 * UP)
                blade(
                    groups[(i > 7 or j % 4 == 0)],
                    spine(t),
                    delta,
                    length * 0.195,
                    sign * 0.67,
                    1.2,
                )
        blade(groups[1], spine(0.96), lateral * 4 + UP * 7, 1.7, 0.53, 0.9)
    g.add("hair", "twig", scale=1000, curves=stems)
    for batch, name in zip(groups, ["fern", "lime"]):
        g.mesh(batch.write(name), name)


def bezier(points, t):
    a, b, c, d = points
    s = 1 - t
    return a * s**3 + 3 * s**2 * t * b + 3 * s * t**2 * c + d * t**3


def cutting(g):
    pos = JAR
    g.contacts.append((pos[0], pos[2], 34))
    g.media["water"] = {
        "type": "homogeneous",
        "sigma_a": [0.41, 0.138, 0.07],
        "sigma_s": [0.008, 0.01, 0.012],
        "g": 0.2,
    }
    # The wet wall faces out of the liquid into the glass, sharing its last ring with the meniscus.
    seam = (31, 58)
    profile = [
        (0, 1.6),
        (21, 1.6),
        (26, 0),
        (30, 0),
        (33, 1.5),
        (34.5, 5),
        (34.5, 12),
        (34.5, 69),
        (34, 73),
        (32, 78),
        (28, 82),
        (22, 86),
        (20, 90),
        (20, 98),
        (23, 100),
        (23, 105),
        (22, 106),
        (17, 106),
        (16, 105),
        (16, 90),
        (18, 85),
        (25, 80),
        (29, 76),
        (31, 71),
        seam,
    ]
    g.lathe("propagation", "clear", pos, profile)
    g.lathe(
        "wet_wall",
        "wetted",
        pos,
        [(0, 7), (23, 7), (28, 8), (30, 10), (31, 14), seam],
        interior_medium="water",
    )
    surface = [
        (31 - d, 58 - 1.6 * (1 - exp(-d / 1.35)))
        for d in [0, 0.063, 0.17, 0.34, 0.56, 0.81, 1.3, 1.9, 2.7, 4, 6, 9, 14, 31]
    ]
    assert surface[0] == seam
    g.lathe("meniscus", "water", pos, surface, interior_medium="water")
    rng = Random(62)
    stems, roots = [], []
    leaves = Surface()
    for j, (dx, h, dz) in enumerate([(10, 163, -17), (6, 206, -6), (-23, 171, 13)]):
        start = pos + [-dx * 0.28, 32, -dz * 0.4]
        node = pos + [dx * 0.18, 106, dz * 0.18]
        end = pos + [dx, h, dz]
        submerged = [start, start + [3, 32, 1], node - UP * 23, node]
        stems.append(strand(submerged, 1.43, 1.19))
        bend = np.array([6 * sin(1 + j), 0, -5 * cos(j)])
        stem = [
            node,
            node + (end - node) * 0.25 + bend,
            end - (end - node) * 0.25 - bend,
            end,
        ]
        stems.append(strand(stem, 1.19, 0.47))
        for i in range(6):
            # Sprout from the actual submerged curve, not a vertical approximation.
            t = rng.uniform(0.012, 0.164)
            root = bezier(submerged, t)
            a = 2.4 * i + j
            spread = np.array([cos(a), 0, sin(a)]) * rng.uniform(9, 20)
            tip = root + spread
            tip[1] = rng.uniform(10.5, 17)
            axis = [root, root + spread * 0.59, tip - spread * 0.71 - UP * 3, tip]
            roots.append(strand(axis, rng.uniform(0.43, 0.68), 0.135))
            fork = bezier(axis, rng.uniform(0.38, 0.63))
            side = np.cross(UP, spread) * 0.29
            roots.append(
                strand(
                    [
                        fork,
                        fork + side,
                        fork + side - UP * 6,
                        fork + side * 0.65 - UP * 8,
                    ],
                    0.18,
                    0.045,
                )
            )
        for i in range(4):
            t = 0.27 + 0.24 * i
            origin = bezier(stem, t)
            yaw = [[-72, 61, -16, 115], [25, 224, 116, 340], [177, 56, 260, 230]][j][i]
            leaf_patch(
                leaves,
                origin,
                "left" if i % 2 else "back",
                yaw,
                rng.uniform(18, 26),
                0.65 * (t - 0.39),
            )
    g.mesh(leaves.write("cuttings"), "leaf", normal_map="leaf_nor")
    g.add("hair", "twig", scale=1000, curves=stems)
    g.add("hair", "root", scale=1000, curves=roots)


def mandarin_surface(model):
    with (OPTICS / f"mandarin_{model}.ply").open("rb") as file:
        header = []
        while (line := file.readline()) and line.strip() != b"end_header":
            header.append(line.decode().strip())
        assert (
            header[1] == "format binary_little_endian 1.0"
            and header[10] == "property float v"
        )
        n = int(header[2].split()[-1])
        return np.fromfile(file, "<f4", count=n * 8).reshape(n, 8)


def harvest(g):
    g.contacts.extend([(SAUCER[0], SAUCER[2], 48), (FRUIT[0], FRUIT[2], 32)])
    g.lathe(
        "saucer",
        "clay",
        SAUCER,
        [
            (0, 0),
            (44, 0),
            (46, 1),
            (53, 13),
            (54, 18),
            (54, 20),
            (53, 21),
            (49, 21),
            (48, 20),
            (43, 8),
            (41, 6),
            (0, 6),
        ],
        rot=(0, 37, 0),
        normal_map="clay_nor",
    )
    rng = Random(292)
    drops = []
    for pos, r, yaw, leaf in [
        (FRUIT, 47, 191, "left"),
        (SAUCER + [4, 6, -4], 36, 161, "right"),
    ]:
        a = radians(yaw)
        rot = np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])
        for mat, model in [
            ("peel", "body"),
            ("crown", "crown"),
            ("leaf", "leaf_" + leaf),
        ]:
            g.mesh(
                "hero_optics/mandarin_" + model,
                mat,
                pos,
                r,
                (0, yaw, 0),
                normal_map=mat + "_nor",
                normal_strength=1.04,
            )
            if mat == "crown":
                continue
            v = mandarin_surface(model)
            if mat == "peel" and leaf == "left":
                surface = pos + r * v[:, :3] @ rot.T
                focal_point = surface[
                    np.argmin(np.linalg.norm(surface - [48, 80, 84], axis=1))
                ]
            if mat == "leaf":
                v = v[-129 * 49 :]
            accepted = []
            for _ in range(183 if mat == "peel" else 21):
                p = rng.choice(v)
                normal = rot @ p[3:6]
                if normal[1] < -0.1 or normal[2] < -0.4:
                    continue
                radius = 0.48 + 1.43 * rng.random() ** 3
                surf_pt = pos + r * (rot @ p[:3]) - 0.02 * normal
                if all(
                    np.linalg.norm(surf_pt - c) > radius + s + 0.14 for c, s in accepted
                ):
                    drops.append(transform(surf_pt, [radius] * 3, align_y(normal)))
                    accepted.append((surf_pt, radius))
    drops.extend(spills(g))
    # Open wetting dome (contact angle 78 deg, no artificial water-air bottom interface that causes TIR).
    theta = radians(78.0)
    c = cos(theta)
    prof = [(cos(phi), sin(phi) - c) for phi in np.linspace(pi / 2 - theta, pi / 2, 14)]
    a = np.linspace(0, tau, 25)
    r_arr, y_arr = np.array(prof, float).T[:, :, None]
    xyz = np.stack(
        np.broadcast_arrays(r_arr * np.cos(a), y_arr, -r_arr * np.sin(a)), axis=-1
    )
    cap_grid = Surface()
    cap_grid.patch(xyz)
    g.mesh(cap_grid.write("droplet_surface"), "water", scale=1000, instances=drops)
    # A couple of freshly detached leaves on the near board.
    loose = Surface()
    leaf_patch(loose, [104, 0, 116], "left", -16, 43, 0, ground=True)
    leaf_patch(loose, [201, 0, 102], "back", -32, 29, 0, ground=True)
    for blade_points in loose.points:
        center = blade_points.mean(axis=0)
        radius = np.linalg.norm(blade_points - center, axis=1).max()
        g.contacts.append((center[0], center[2], radius))
    g.mesh(loose.write("fallen"), "leaf", normal_map="leaf_nor")
    return focal_point


def leaf_patch(mesh, origin, side, yaw, size, lift, ground=False):
    """Place both charts of a harvested leaf by its petiole, keeping the vein UVs."""
    data = mandarin_surface("leaf_" + side).astype(float)
    a = radians(yaw)
    local = data[:, :3] - data[:41, :3].mean(axis=0)
    local[:, 1] += lift * np.hypot(local[:, 0], local[:, 2])
    if ground:
        d = np.hypot(local[:, 0], local[:, 2])
        local[:, 1] *= 0.32
        local[:, 1] += 0.105 * (d / d.max()) ** 8 + 0.019 * np.sin(9 * d) - 0.063 * d
        local[:, 1] -= local[:, 1].min()
    p = origin + size * local @ np.array(
        [[cos(a), 0, -sin(a)], [0, 1, 0], [sin(a), 0, cos(a)]]
    )
    split = 41 * 41
    for group, width in [(slice(0, split), 41), (slice(split, None), 129)]:
        mesh.patch(
            p[group].reshape(-1, width, 3), data[group, 6:8].reshape(-1, width, 2)
        )


if __name__ == "__main__":
    build()
