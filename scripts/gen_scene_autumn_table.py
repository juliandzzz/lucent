"""Last Light — Dutch autumn table. Regenerate with python3 (NumPy, Pillow).

All layout, profiles and generated geometry use millimetres. Lucent distances
and transport coefficients use metres; shared meshes keep their native units.
"""

import json
from math import cos, pi, sin, tau
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "assets/scene_autumn_table"
OPTICS = "hero_optics/"
LOCAL = "scene_autumn_table/"


# Right, height and depth toward the seat, in mm. The sightline is
# oblique to both the window mullions and the seams of the table.
YAW = -10
S, C = sin(YAW * pi / 180), cos(YAW * pi / 180)
PLATE = (-46, 24)
CLOTH_TOP = 1.1
PLATE_TOP = CLOTH_TOP + 9
STEEL_NORMAL_SCALE = 0.10


def place(u, y, v):
    return np.stack([-C * u + S * v, y, S * u + C * v], axis=-1)


def dish_point(u, y, v):
    return place(u + PLATE[0], y, v + PLATE[1])


def main():
    DIR.mkdir(exist_ok=True)
    scene = Table()
    scene.palette()
    scene.table()
    scene.room()
    scene.linen()
    scene.fruit()
    scene.wine()
    scene.knife()
    scene.remnants()
    scene.candle()
    scene.harvest()
    scene.save()


def metres(p):
    return (np.asarray(p) / 1000).tolist()


def ply(name, vertices, faces):
    data = np.asarray(vertices, dtype="<f4")
    tri = np.asarray(faces, dtype="<i4")
    assert np.isfinite(data).all() and tri.min() >= 0 and tri.max() < len(data)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(data)}"]
    fields = ["x", "y", "z", "nx", "ny", "nz", "u", "v"]
    header.extend(f"property float {k}" for k in fields[: data.shape[1]])
    header.extend(
        [
            f"element face {len(tri)}",
            "property list uchar int vertex_indices",
            "end_header",
            "",
        ]
    )
    rows = np.empty(len(tri), dtype=[("count", "u1"), ("vertex", "<i4", 3)])
    rows["count"] = 3
    rows["vertex"] = tri
    with (DIR / (name + ".ply")).open("wb") as f:
        f.write("\n".join(header).encode("ascii"))
        data.tofile(f)
        rows.tofile(f)
    return LOCAL + name


def grid(rows, cols, wrap=False):
    j, i = np.indices((rows - 1, cols if wrap else cols - 1)).reshape(2, -1)
    a, b = j * cols + i, j * cols + (i + 1) % cols
    return np.vstack(
        [np.column_stack((a, b, b + cols)), np.column_stack((a, b + cols, a + cols))]
    )


def lathe(profile, n=128):
    """Sweep exterior upwards then turn inwards at the lip, closing each pole once."""
    p = []
    f = []
    prev = []
    for r, h in profile:
        count = n if r else 1
        ring = list(range(len(p), len(p) + count))
        p.extend((r * cos(tau * i / n), h, -r * sin(tau * i / n)) for i in range(count))
        if prev:
            for i in range(n):
                j = (i + 1) % n
                if len(prev) > 1:
                    f.append((prev[i], prev[j], ring[j % count]))
                if count > 1:
                    f.append((prev[i % len(prev)], ring[j], ring[i]))
        prev = ring
    return np.array(p), f


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def shaded(p, f, uv):
    a, b, c = p[f].transpose(1, 0, 2)
    normals = np.zeros_like(p)
    for ids in np.asarray(f).T:
        np.add.at(normals, ids, np.cross(b - a, c - a))
    return np.column_stack([p, unit(normals), uv])


class Table:
    def __init__(self):
        self.objects = []
        self.textures = {}
        self.materials = {}
        self.media = {}

        self.rng = np.random.default_rng(1873)

    def save(self):
        eye = place(0, 539, 1295)
        target = place(0, 91, 0)
        focus = place(0, 88, 70)
        camera = {
            "type": "realistic",
            "preset": "nikkor_z_85_f12",
            "sensor_width": 36,
            "eye": metres(eye),
            "target": metres(target),
            "up": [0.011, 1, 0],
            "focus_distance": float((focus - eye) @ unit(target - eye)) / 1000,
            "f_number": 3.0,
            "aperture_blades": 11,
            "spectral_lens": False,
            "ghost_intensity": 0,
        }
        scene = {
            "render": {
                "width": 1280,
                "height": 800,
                "spp": 128,
                "max_depth": 14,
                "sampler": "halton",
                "integrator": "adaptive",
                "firefly_clamp": 7.8,
            },
            "postprocess": {
                "denoise": True,
                "denoise_blend": 1.0,
                "tonemap": "aces",
                "exposure": 2.54,
                "bloom": True,
                "bloom_threshold": 0.95,
                "bloom_intensity": 0.09,
                "vignette": 0.22,
            },
            "camera": camera,
            "environment": {
                "type": "physical_sky",
                "sun_direction": [0.85, 0.45, -0.58],
                "sun_radiance": [32000, 30300, 28200],
                "sun_angular_radius_deg": 0.63,
                "ground_albedo": [0.56, 0.31, 0.16],
                "turbidity": 3.7,
            },
            "lights": [],
            "media": self.media,
            "textures": self.textures,
            "materials": self.materials,
            "objects": self.objects,
        }
        strands = []
        for obj in self.objects:
            if obj["type"] == "hair":
                strands.append(
                    "[\n"
                    + ",\n".join(
                        json.dumps(c, separators=(",", ":"), allow_nan=False)
                        for c in obj["curves"]
                    )
                    + "\n]"
                )
                obj["curves"] = "@hair"
        text = json.dumps(scene, indent=2, allow_nan=False)
        for chunk in strands:
            text = text.replace('"@hair"', chunk, 1)
        (ROOT / "scenes/hero_autumn_table.json").write_text(text + "\n")
        print("Focus", camera["focus_distance"], "m; objects", len(self.objects))

    def add(self, kind, mat, p=(0, 0, 0), s=1, rot=(0, 0, 0), **kw):
        self.objects.append(
            dict(
                type=kind,
                material=mat,
                transform={
                    "translate": metres(p),
                    "scale": metres(s),
                    "rotate_deg": rot,
                },
                **kw,
            )
        )

    def mesh(self, name, mat, *args, **kw):
        self.add("mesh", mat, *args, file="../assets/" + name + ".ply", **kw)

    def turn(self, name, mat, p, profile):
        self.mesh(ply(name, *lathe(profile)), mat, p)

    def volume(self, name, kind, low, high, **kw):
        if kind != "homogeneous":
            kw.update(bounds_min=metres(low), bounds_max=metres(high))
        self.media[name] = dict(type=kind, **kw)
        self.add(
            "cube",
            "boundary",
            np.mean([low, high], axis=0),
            np.subtract(high, low),
            interior_medium=name,
        )

    def texture(self, key, path, scale=(1, 1)):
        normal = key.endswith("_nor")
        self.textures[key] = {
            "type": "normal" if normal else "image",
            "file": "../assets/" + path,
            "linear": normal or key.endswith("_rough"),
            "scale": scale,
        }

    def palette(self):
        self.materials.update(
            light={"type": "diffuse", "albedo": [0, 0, 0]},
            boundary={"type": "medium_boundary"},
            walnut={
                "type": "principled",
                "albedo": "table_diff",
                "roughness": "table_rough",
                "specular": 0.56,
            },
            trim={
                "type": "principled",
                "albedo": [0.079, 0.031, 0.013],
                "roughness": 0.38,
            },
            wall={"type": "diffuse", "albedo": "plaster", "roughness": 0.46},
            linen={
                "type": "fabric",
                "albedo": "weave_diff",
                "roughness": "weave_rough",
                "sheen_color": [0.96, 0.91, 0.80],
                "sheen_weight": 0.33,
                "sheen_roughness": 0.55,
                "translucency": 0.112,
                "yarn_specular": 0.068,
                "yarn_roughness": 0.42,
                "warp_fraction": 0.5,
                "yarn_aniso": 0.65,
            },
            brass={
                "type": "rough_conductor",
                "albedo": "patina",
                "roughness": "tarnish",
                "anisotropy": 0.37,
            },
            wax={
                "type": "subsurface",
                "albedo": [0.985, 0.897, 0.615],
                "mfp": [0.0041, 0.0026, 0.00145],
                "ior": 1.44,
                "roughness": 0.31,
                "g": 0.36,
            },
            char={"type": "diffuse", "albedo": [0.03, 0.013, 0.008]},
            glaze={
                "type": "principled",
                "albedo": "delft",
                "roughness": "delft_rough",
                "specular": 0.61,
            },
            clay={"type": "principled", "albedo": "umber", "roughness": 0.315},
            grain={"type": "diffuse", "albedo": "straw", "roughness": 0.41},
            awn={
                "type": "hair",
                "albedo": [0.73, 0.431, 0.135],
                "beta_m": 0.29,
                "beta_n": 0.35,
            },
            crystal={"type": "dielectric", "ior": 1.50},
            wetted={"type": "dielectric", "ior": 1.333 / 1.5},
            surface={"type": "dielectric", "ior": 1.333},
        )
        for name, freq, dark, light in [
            ("plaster", 8, [0.014, 0.024, 0.029], [0.048, 0.069, 0.075]),
            ("umber", 120, [0.046, 0.034, 0.024], [0.16, 0.116, 0.075]),
            ("patina", 160, [0.076, 0.049, 0.023], [0.79, 0.502, 0.19]),
            ("tarnish", 220, [0.16] * 3, [0.44] * 3),
            ("straw", 820, [0.34, 0.174, 0.059], [0.81, 0.57, 0.231]),
        ]:
            self.textures[name] = {
                "type": "noise3d",
                "color0": dark,
                "color1": light,
                "scale": freq,
                "octaves": 5,
            }
        for part in ("peel", "crown", "leaf"):
            for mode in ("diff", "rough", "nor"):
                key = part + "_" + mode
                self.texture(key, OPTICS + "citrus_" + key + ".png")
            self.materials[part] = {
                "type": "principled",
                "albedo": part + "_diff",
                "roughness": part + "_rough",
                "specular": 0.64,
            }

    def table(self):
        # Poly Haven, Wood Table Worn (CC0), 550 mm square at 4096 px. Grain
        # runs horizontally. Offset each plank in both scan axes.
        scan = ROOT / "assets/scans_wood/wood_table_worn"
        joints = [-506, -451, -327, -193, -89, 39, 146, 258, 370, 450, 550]

        def offset(i):
            return np.array([(i * 0.381 + 0.21) % 1, (i * 0.123 + 0.42) % 1])

        with Image.open(scan / "disp.png") as im:
            assert im.mode == "I;16" and im.size == (4096, 4096)
            # Integrate at mesh scale; leave the finer relief to the normal map.
            relief = (
                np.asarray(im.convert("F").resize((192, 192), Image.Resampling.BOX))
                / 65535
            )
        low, high = np.percentile(relief, [1, 99])
        relief = np.clip((relief - low) / (high - low), 0, 1) - 0.5
        with Image.open(scan / "diff.png") as im:
            # Slightly less red oil in the timeworn finish.
            r, g, b = im.convert("RGB").split()
            rgb = Image.merge(
                "RGB", (r, g.point(lambda x: x * 1.12), b.point(lambda x: x * 1.19 + 7))
            )
            # A partial wine ring in the open patch beyond the knife. The
            # underlying scan modulates the stain, leaving the pores intact.
            diffuse = np.array(rgb)
            cx, cz = -169, 99
            uv = np.array([cx, cz]) / 550 + offset(np.searchsorted(joints, cz) - 1)
            x, z = ((uv % 1) * 4096).astype(int)
            area = diffuse[z - 320 : z + 320, x - 320 : x + 320]
            dz, dx = np.mgrid[-320:320, -320:320] * (550 / 4096)
            ring = np.exp(-(((np.hypot(dx, dz) - 36) / 1.62) ** 2))
            ring *= np.clip((area[:, :, 0].astype(float) - 52) / 55, 0, 1) * np.clip(
                0.62 + 0.019 * dx - 0.013 * dz, 0, 1
            )
            area[:] = area * (1 - ring[:, :, None] * [0.16, 0.29, 0.26])
            self.write_map("table_diff", diffuse)
        with Image.open(scan / "rough.png") as im:
            satin = im.convert("L").point(lambda x: x * 0.76)
            self.write_map("table_rough", np.asarray(satin))
        with Image.open(scan / "nor_gl.png") as im:
            # PLY v becomes 1-v at load time. Lucent takes its bitangent
            # along increasing image rows; OpenGL +Y points up the image.
            r, g, b = im.convert("RGB").split()
            normal = Image.merge("RGB", (r, g.point(lambda x: 255 - x), b))
            self.write_map("table_nor", np.asarray(normal))

        def displacement(uv):
            q = uv * len(relief) - 0.5
            ij = np.floor(q).astype(int)
            s, t = (q - ij).transpose(2, 0, 1)
            x, z = (ij % len(relief)).transpose(2, 0, 1)
            xx, zz = (x + 1) % len(relief), (z + 1) % len(relief)
            return (1 - t) * ((1 - s) * relief[z, x] + s * relief[z, xx]) + t * (
                (1 - s) * relief[zz, x] + s * relief[zz, xx]
            )

        def seat(x, z):
            # Map the boards back to the place setting. Preserve the datum
            # beneath rigid feet and the folded textile with a feathered margin.
            angle = (YAW + 30) * pi / 180
            u = -cos(angle) * x + sin(angle) * z
            v = sin(angle) * x + cos(angle) * z
            du, dv = u - PLATE[0], v - PLATE[1]
            w, e = 0.81 * du - 0.586 * dv, 0.586 * du + 0.81 * dv
            distance = np.maximum(np.abs(w + 67) - 146, np.abs(e - 113) - 231)
            for cx, cz, r in [
                (92, 17, 47),
                (151, -72, 55),
                (-123, -119, 55),
                (-260, -132, 57),
                (135, 134, 41),
                (161, 63, 18),
            ]:
                distance = np.minimum(distance, np.hypot(u - cx, v - cz) - r)
            blend = np.clip(distance / 22, 0, 1)
            # Preserve the 19-micron shallow wear spot in the scanned finish.
            wear = 0.01869 * np.clip((21 - np.hypot(u - 161, v - 63)) / 10, 0, 1)
            return blend**2 * (3 - 2 * blend), wear

        points, faces = [], []
        for i in range(len(joints) - 1):
            a, b = joints[i : i + 2]
            margin = np.array([0.58, 0.78, 1.36, 2.1])
            rows = np.r_[
                a + margin,
                np.linspace(a + 3.3, b - 3.3, round((b - a) / 4)),
                b - margin[::-1],
            ]
            x, z = np.meshgrid(np.linspace(-810, 810, 406), rows)
            uv = np.stack((x, z), axis=-1) / 550 + offset(i)
            mask, recess = seat(x, z)
            cup = 0.14 * ((2 * z - b - a) / (b - a)) ** 2
            y = mask * (1.55 * displacement(uv) + cup) - recess
            bevel = np.array([-12, -1.34, -0.49, -0.13])[:, None]
            y[:4] += bevel
            y[-4:] += bevel[::-1]
            y[[0, -1]] = -12
            uv[:, :, 1] = 1 - uv[:, :, 1]
            faces.extend(grid(*x.shape)[:, ::-1] + sum(len(p) for p in points))
            points.append(np.dstack((x, y, z, uv)).reshape(-1, 5))
        p, f = np.vstack(points), np.array(faces)
        self.mesh(
            ply("boards", shaded(p[:, :3], f, p[:, 3:]), f),
            "walnut",
            rot=(0, -30, 0),
            normal_map="table_nor",
        )
        self.add("cube", "trim", [-11, -30, 19.05], [1620, 36, 1056], [0, -30, 0])

    def room(self):
        for pos, size in [
            ([-366, 300, -627], [1190, 1750, 120]),
            ([-960, 300, 75], [90, 1750, 1250]),
            ([0, 833, 75], [1840, 80, 1250]),
            ([0, 300, 1920], [2080, 1750, 70]),
        ]:
            self.add("cube", "wall", pos, size)
        for pos, size in [
            ([253, 315, -625], [48, 1500, 194]),
            ([439, 315, -627], [19, 1500, 84]),
            ([612, 315, -627], [43, 1500, 148]),
            ([432, -68, -626], [404, 60, 159]),
            ([227, 315, -544], [18, 1480, 26]),
            ([247, 315, -521], [56, 1480, 12]),
        ]:
            self.add("cube", "trim", pos, size)
        for row in range(3):
            for sign in (-1, 1):
                self.add(
                    "cube",
                    "trim",
                    [353.25, 74 + row * 225, -630 + 5 * sign],
                    [8.5, 271.5, 8],
                    [0, 0, sign * 34],
                )
        # Rounded side sources taper naturally at the ends of the bowl highlights.
        self.add(
            "sphere", "light", [544, 274, 304], [51, 251, 88], emission=[25, 19.2, 13.4]
        )
        self.add(
            "sphere",
            "light",
            [-597, 294, -139],
            [36, 241, 43],
            emission=[3.9, 5.7, 7.2],
        )
        self.add(
            "rectangle",
            "light",
            [50, 543, -420],
            [74, 98, 1],
            [36, -11, 0],
            emission=[26, 22, 16],
        )
        self.add(
            "sphere", "light", [-165, 338, -453], [29, 72, 29], emission=[20, 11, 4.2]
        )
        self.volume(
            "airlight",
            "homogeneous",
            [-800, -100, -500],
            [800, 770, 1650],
            sigma_s=[0.005, 0.004, 0.002],
            sigma_a=[0.002] * 3,
            g=0.42,
        )
        self.volume(
            "cumulus",
            "procedural_cloudscape",
            [-650, -2450, -11700],
            [3500, -1070, -8900],
            cloud_genus="cumulus",
            coverage=0.71,
            noise_scale=1.25,
            wind_shear=0.42,
            sigma_a=[0.1, 0.07, 0.03],
            sigma_s=[1.6, 1.7, 1.9],
            macro_resolution=[18, 10, 12],
            droplet_diameter_um=13,
            seed=220,
        )

    def linen(self):
        # A folded double hem with a woven madder-red selvedge. Keep the plate foot flat.
        # Poly Haven Rough Linen (CC0), 270.7 x 271.3 mm. Remove the blue
        # dye but preserve the measured luminance of the individual threads.
        scan = ROOT / "assets/scans_fabric/rough_linen"
        with Image.open(scan / "diff.png") as im:
            yarn = (np.asarray(im.convert("L"), dtype=np.float32) / 171) ** 1.56
        # Uneven dye uptake: broken fibres and the different absorptivity
        # of the individual warp and weft bundles at the selvedge.
        absorption = (
            self.rng.normal(0, 0.028, (768, 1280))
            + self.rng.normal(0, 0.04, (1, 1280))
            + self.rng.normal(0, 0.025, (768, 1))
        ).astype(np.float32)
        rows, cols = yarn.shape
        slub = np.asarray(
            Image.fromarray(absorption).resize((cols, rows), Image.Resampling.BILINEAR)
        )
        u = np.linspace(0, 1, cols, dtype=np.float32)[None, :]
        v = np.linspace(0, 1, rows, dtype=np.float32)[:, None]
        color = yarn[:, :, None] * np.array([201, 183, 148], dtype=np.float32)
        for off, width in [
            (0.043, 0.002),
            (0.056, 0.002),
            (0.076, 0.007),
            (0.094, 0.002),
            (0.413, 0.004),
            (0.438, 0.011),
            (0.461, 0.004),
        ]:
            center = int(off * cols)
            radius = round(width * cols) + 8
            band = slice(center - radius, center + radius + 1)
            amount = np.clip(
                (width - np.abs(u[:, band] - off)) * cols + 1.6 + slub[:, band] * 24,
                0,
                1,
            )
            color[:, band] *= 1 - amount[:, :, None] * np.array(
                [0.38, 0.69, 0.77], dtype=np.float32
            )
        stain = np.hypot((u - 0.823) * 17, (v - 0.584) * 52) + slub + 0.17 * (yarn - 1)
        color *= 1 - np.exp(-(stain**2))[:, :, None] * np.array(
            [0.15, 0.41, 0.47], dtype=np.float32
        )
        self.write_map("weave_diff", color)
        with Image.open(scan / "rough.png") as im:
            rough = np.asarray(im, dtype=np.float32) / 65535
            self.write_map("weave_rough", 255 * np.clip(0.61 + 0.285 * rough, 0.7, 0.9))
        with Image.open(scan / "nor_gl.png") as im:
            n = np.array(im.convert("RGB"))
            n[:, :, 1] = 255 - n[:, :, 1]
            self.write_map("weave_nor", n)
        for key in ("weave_diff", "weave_rough", "weave_nor"):
            self.textures[key]["scale"] = [1, 422 / 271.3]

        xyz, s, t = self.settle_linen()
        # A soft rolled hem continues the drape; no vertices are stapled
        # to the table. Round the exposed doubled edge through half a turn.
        ids = np.arange(s.size).reshape(s.shape)
        loop = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]
        edge = xyz.reshape(-1, 3)[loop]
        tangent = unit(np.roll(edge, -1, axis=0) - np.roll(edge, 1, axis=0))
        out = unit(np.cross([0.0, 1.0, 0.0], tangent))
        angle = np.linspace(0, pi, 9)[1:, None, None]
        hem = edge + 0.55 * (np.sin(angle) * out + (np.cos(angle) - 1) * [0, 1, 0])
        verts = np.vstack((xyz.reshape(-1, 3), hem.reshape(-1, 3)))
        tex = np.stack((s, t), axis=2).reshape(-1, 2)
        rim_uv = tex[loop] + np.arange(1, 9)[:, None, None] * 0.001 * (0.5 - tex[loop])
        rings = np.r_[loop, np.arange(s.size, len(verts))]
        f = np.vstack((grid(*s.shape)[:, ::-1], rings[grid(9, len(loop), True)]))
        p = shaded(verts, f, np.vstack((tex, rim_uv.reshape(-1, 2))))
        self.mesh(
            ply("folded_flax", p, f),
            "linen",
            normal_map="weave_nor",
            normal_strength=1.51,
        )
        self.materials["flax"] = {
            "type": "hair",
            "albedo": [0.5, 0.389, 0.24],
            "beta_m": 0.53,
            "beta_n": 0.51,
        }
        fibers = []
        for row in self.rng.integers(10, 271, 225):
            i = round(row * (len(xyz) - 1) / 291)
            j, step = (0, 1) if self.rng.random() < 0.14 else (-1, -1)
            origin = xyz[i, j]
            out = unit(origin - xyz[i, j + step])
            along = unit(xyz[i + 1, j] - xyz[i - 1, j])
            turn = self.rng.uniform(-1.3, 1.3) * along
            size = self.rng.uniform(0.71, 3.8)
            root = origin + 0.18 * out - [0, 0.11, 0]
            tip = root + size * out + turn
            tip[1] = max(0.08, tip[1] - self.rng.uniform(0.48, 1.18))
            arc = [
                root,
                root + 0.35 * size * out,
                tip - 0.48 * turn + [0, 0.07, 0],
                tip,
            ]
            fibers.append({"p": np.round(arc, 3).tolist(), "r0": 0.053, "r1": 0.012})
        self.add("hair", "flax", curves=fibers)

    @staticmethod
    def settle_linen():
        # Damped Verlet on a 4 mm lattice in cloth coordinates. Two warp/weft
        # and two diagonal shear projections share the same Jacobi update.
        e, w = np.meshgrid(
            np.linspace(-98, 324, 106), np.linspace(65, -200, 67), indexing="ij"
        )
        p = np.stack((w, np.full_like(w, CLOTH_TOP), e), axis=2)
        rest = []
        for di, dj, stiffness in [
            (1, 0, 0.158),
            (0, 1, 0.158),
            (1, 1, 0.055),
            (1, -1, 0.055),
        ]:
            a = np.s_[: len(e) - di, max(0, -dj) : e.shape[1] - max(0, dj)]
            b = np.s_[di:, max(0, dj) : e.shape[1] - max(0, -dj)]
            rest.append((a, b, np.linalg.norm(p[b] - p[a], axis=2), stiffness))
        # Warp, weft and shear constraints act on the same free-edge mesh.
        rng = np.random.default_rng(591)
        release = np.asarray(
            Image.fromarray(rng.standard_normal((10, 7), dtype=np.float32)).resize(
                (w.shape[1], w.shape[0]), Image.Resampling.BICUBIC
            )
        )
        # Bias the suspended cloth toward a few broad folds. Different
        # strokes gather the free corners toward the weighted plate; none
        # of these heights are targets or constraints once released.
        left = np.exp(-(((e - 44) / 126) ** 2)) * np.clip((-w - 75) / 125, 0, 1)
        front = np.exp(-(((w + 42) / 104) ** 2)) * np.clip((e - 92) / 148, 0, 1)
        hand = np.stack(
            (15.0 * left - 3.1 * front, np.zeros_like(e), -5.0 * left - 15.4 * front),
            axis=2,
        )
        p[:, :, 1] += 1.75 + 0.62 * release
        for q, along, rise, width, falloff in [
            (w + 165 - 0.13 * e, e - 9, 6.7, 19, 88),
            (w + 109 + 0.06 * e, e - 58, 4.7, 16, 49),
            (e - 160 - 0.21 * w, w + 78, 5.8, 20, 59),
            (e - 212 + 0.41 * w, w + 23, 6.7, 19, 46),
        ]:
            p[:, :, 1] += rise * np.exp(-((q / width) ** 2) - (along / falloff) ** 2)
        old = p.copy()
        # The scanned planks have a level seat beneath the whole napkin.
        # The annular foot can only press the fabric against that support.
        foot = np.hypot(w, e) < 62
        for step in range(104):
            velocity = (p - old) * 0.91
            old = p.copy()
            velocity[:, :, 1] -= 0.00225  # g dt² in mm, dt = .48 ms
            velocity[foot] = 0
            p += velocity
            if step < 60:
                p += hand / 60
                old += hand / 60
            for _ in range(3):
                update = np.zeros_like(p)
                for a, b, length, k in rest:
                    delta = p[b] - p[a]
                    force = (
                        delta
                        * (k * (1 - length / np.linalg.norm(delta, axis=2)))[:, :, None]
                    )
                    update[a] += force
                    update[b] -= force
                # Discrete bending energy penalizes second differences.
                for axis in (0, 1):
                    q = p.swapaxes(axis, 0)
                    bend = 0.011 * (q[2:] - 2 * q[1:-1] + q[:-2])
                    acc = update.swapaxes(axis, 0)
                    acc[:-2] -= bend
                    acc[1:-1] += 2 * bend
                    acc[2:] -= bend
                p += update
                contact = p[:, :, 1] <= CLOTH_TOP
                p[contact, 1] = CLOTH_TOP
                # Unilateral contact with the overhanging underside. A knot
                # spans 4 mm; test toward the foot so interpolation across
                # the curved lip cannot cut through the ceramic.
                r = np.hypot(p[:, :, 0], p[:, :, 2]) - 5
                clearance = np.interp(
                    r,
                    [56, 57, 72, 80, 86, 93, 99, 105, 109],
                    [0, 2.1, 3, 4, 6, 9.5, 12, 14, 30],
                )
                compression = p[:, :, 1] - CLOTH_TOP - clearance
                p[:, :, 1] -= 0.52 * np.maximum(0, compression)
                p[foot, 1] = CLOTH_TOP
                p[foot, 0] = w[foot]
                p[foot, 2] = e[foot]
            old[contact] = old[contact] * 0.2 + p[contact] * 0.8

        # Uniform cubic B-spline reconstruction gives continuous curvature.
        for axis in (0, 1):
            q = p.swapaxes(axis, 0)
            q = np.concatenate((2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]))
            v = np.linspace(0, len(q) - 3, 4 * (len(q) - 3) + 1)
            i = np.clip(v.astype(int), 0, len(q) - 4)
            u = (v - i)[:, None, None]
            p = (
                (
                    (1 - u) ** 3 * q[i]
                    + (4 - 6 * u**2 + 3 * u**3) * q[i + 1]
                    + (1 + 3 * u + 3 * u**2 - 3 * u**3) * q[i + 2]
                    + u**3 * q[i + 3]
                )
                / 6
            ).swapaxes(axis, 0)
        t, s = np.mgrid[0 : 1 : complex(len(p)), 0 : 1 : complex(p.shape[1])]
        w, h, e = p.transpose(2, 0, 1)
        # The cut line of a washed hem wanders a little even at rest.
        # Vary the in-plane warp boundary, never the support heights.
        edge_noise = rng.normal(0, 1, (2, len(w)))
        for _ in range(5):
            edge_noise[:, 1:-1] = (
                edge_noise[:, :-2] + 2 * edge_noise[:, 1:-1] + edge_noise[:, 2:]
            ) * 0.25
        w[:, 0] += edge_noise[0] * 0.37
        w[:, -1] += edge_noise[1] * 0.83
        w[:, 1:-1] += (edge_noise[1, :, None] * 0.83) * s[:, 1:-1] ** 24 + (
            edge_noise[0, :, None] * 0.37
        ) * (1 - s[:, 1:-1]) ** 24
        assert h.min() >= CLOTH_TOP - 1e-6 and 6.0 < h.max() < 12.0
        return dish_point(0.81 * w + 0.586 * e, h, -0.586 * w + 0.81 * e), s, t

    def write_map(self, key, color, height=None):
        Image.fromarray(color.clip(0, 255).astype(np.uint8)).save(DIR / (key + ".png"))
        self.texture(key, LOCAL + key + ".png")
        if height is not None:
            dv, du = np.gradient(height)
            normal = unit(np.stack([-du, -dv, np.ones_like(dv)], axis=2))
            self.write_map(key.removesuffix("_diff") + "_nor", 127.5 + 127.5 * normal)

    def dish(self):
        # Cobalt slip, applied in two imperfect passes over the thrown edge.
        z, x = np.mgrid[-1:1:768j, -1:1:768j]
        a = np.arctan2(z, x)
        r = np.hypot(x, z) + 0.0023 * np.sin(7 * a) + 0.0013 * np.sin(22 * a)
        cobalt = np.exp(-(((r - 0.947) / 0.009) ** 4)) + np.exp(
            -(((r - 0.907) / 0.004) ** 4)
        )
        cobalt += 0.66 * np.exp(-(((r - 0.865 - 0.014 * np.sin(41 * a)) / 0.006) ** 2))
        variation = self.rng.normal(0, 0.026, r.shape) + 0.019 * np.sin(152 * r)
        color = np.array([185, 185, 158]) * (1 + variation[:, :, None]) - cobalt[
            :, :, None
        ] * [149, 108, 58]
        # Sparse stained fissures in the outer glaze: distance to the bisector
        # of the two nearest wandering cell centres in the clay slip.
        gx, gz = x * 13 + 0.08 * np.sin(92 * z), z * 13 + 0.07 * np.sin(81 * x)
        seeds = self.rng.uniform(0.09, 0.91, (31, 31, 2))
        first = second = np.full_like(x, 6)
        for j in range(-1, 2):
            for i in range(-1, 2):
                cell_x, cell_z = (
                    np.floor(gx).astype(int) + i,
                    np.floor(gz).astype(int) + j,
                )
                px, pz = seeds[cell_x + 15, cell_z + 15].transpose(2, 0, 1)
                d = np.hypot(cell_x + px - gx, cell_z + pz - gz)
                second = np.minimum(second, np.maximum(first, d))
                first = np.minimum(first, d)
        crack = np.exp(-(((second - first) / 0.034) ** 2)) * np.clip(
            0.42 + 0.46 * np.sin(9 * x + 14 * z), 0, 1
        )
        color *= 1 - 0.24 * crack[:, :, None]
        self.write_map(
            "delft", color, 0.032 * np.sin(152 * r) + 0.26 * variation - 0.12 * crack
        )
        self.write_map("delft_rough", 255 * (0.217 + 1.38 * variation + 0.19 * crack))
        p, f = lathe(
            [
                (0, 1.8),
                (49, 1.8),
                (50, 0.3),
                (51, 0),
                (55, 0),
                (56, 1),
                (57, 2.1),
                (72, 3),
                (80, 4),
                (86, 6),
                (93, 9.5),
                (99, 12),
                (104, 13),
                (105, 14),
                (105, 15),
                (104.5, 16),
                (103, 16.3),
                (98, 15.9),
                (92, 14.4),
                (84, 11.3),
                (78, 9.6),
                (72, 9),
                (0, 9),
            ],
            192,
        )
        a = np.arctan2(p[:, 2], p[:, 0])
        p[:, 1] += (0.52 * np.sin(a * 4) + 0.34 * np.sin(7 * a + 0.5)) * np.clip(
            (np.hypot(p[:, 0], p[:, 2]) - 72) / 30, 0, 1
        )
        uv = 0.5 + p[:, [0, 2]] * [1, -1] / 212
        self.mesh(
            ply("faience", shaded(p, f, uv), f),
            "glaze",
            dish_point(0, CLOTH_TOP, 0),
            normal_map="delft_nor",
        )

    def half(self):
        # Nine unequal segments: glassy juice vesicles, albedo pith, then coarse peel.
        z, x = np.mgrid[-1.42:1.42:768j, -1.42:1.42:768j]
        r = np.hypot(x, z)
        a = np.arctan2(z, x)
        phase = (
            a
            + 0.021 * np.sin(3 * a + 0.47)
            + 0.035 * np.sin(5 * a + r)
            + 0.008 * np.sin(7 * r + 3 * a)
        )
        wall = np.abs(np.sin(4.5 * phase)) * r
        noise = self.rng.normal(0, 1, x.shape)
        r += 0.009 * np.sin(17 * a) + 0.004 * noise
        pith = np.clip(
            np.maximum.reduce([(0.065 - wall) * 8, (r - 0.863) * 20, (0.10 - r) * 21]),
            0,
            1,
        )
        pith *= np.clip((0.958 - r) * 62, 0, 1)
        rough = self.rng.normal(0, 1, (214, 590))
        cells = rough[
            (r * 29 + np.sin(73 * a) * 0.6).astype(int),
            (a / tau * 276 + np.cos(21 * r + 4 * a)).astype(int),
        ]
        pulp = np.array([235, 117, 24]) + (
            noise * 0.034 + cells * 0.089 + 0.053 * np.sin(9 * phase)
        )[:, :, None] * [135, 196, 67]
        rind = np.array([211, 89, 13]) + noise[:, :, None] * [14, 17, 6]
        color = np.where((r > 0.94)[:, :, None], rind, pulp)
        color += pith[:, :, None] * ([253, 224, 157] - color)
        height = 0.31 * cells + 0.11 * noise - 0.69 * pith
        self.write_map("juice", color, height)
        self.materials["satsuma"] = {
            "type": "principled",
            "albedo": "juice",
            "roughness": 0.28,
            "specular": 0.65,
        }
        angles = np.linspace(0, pi / 2, 36)
        profile = [(35.6 * sin(v), -32.9 * cos(v)) for v in angles]
        profile.extend(
            [
                (35.5, 0.4),
                (35.2, 0.61),
                (34, 0.6),
                (33, 0.49),
                (30.9, 0.26),
                (30, 0.08),
                (26, 0.06),
                (14, 0.07),
                (4, 0.16),
                (2, -0.63),
                (0, -0.8),
            ]
        )
        p, f = lathe(profile, 192)
        a = np.arctan2(p[:, 2], p[:, 0])
        w = np.hypot(p[:, 0], p[:, 2]) / 35.6
        p[:, [0, 2]] *= (
            1
            + (0.011 * np.sin(a * 5) + 0.007 * np.sin(8 * a) + 0.004 * np.cos(17 * a))[
                :, None
            ]
        )
        uv_r = np.where(p[:, 1] < 0, 1 - p[:, 1] * 0.011, w)
        uv = np.column_stack([np.cos(a), -np.sin(a)]) * uv_r[:, None] / 2.84 + 0.5
        uv[[0, -1]] = 0.5
        v = pi * 0.23
        p = p @ np.array([[1, 0, 0], [0, cos(v), sin(v)], [0, -sin(v), cos(v)]])
        p[:, 1] = np.maximum(p[:, 1] - p[:, 1].min() - 0.7, 0)
        self.mesh(
            ply("blood_orange", shaded(p, f, uv), f),
            "satsuma",
            dish_point(-17, PLATE_TOP, 27),
            1,
            [0, YAW + 36, 0],
            normal_map="juice_nor",
            normal_strength=0.76,
        )

    def fruit(self):
        self.dish()
        self.half()
        for x, z, r, leaf, yaw in [
            (34, -28, 40, "right", -32),
            (-44, -41, 31, "left", 8),
        ]:
            for part, file in [
                ("peel", "body"),
                ("crown", "crown"),
                ("leaf", "leaf_" + leaf),
            ]:
                self.mesh(
                    OPTICS + "mandarin_" + file,
                    part,
                    dish_point(x, PLATE_TOP, z),
                    r,
                    [0, YAW + yaw, 0],
                    normal_map=part + "_nor",
                    normal_strength=1.08,
                )

    def wine(self):
        bottle = [1.06, 1.0, 1.06]
        self.mesh(OPTICS + "carafe", "crystal", place(151, 0, -72), bottle)
        # Stopper shoulder seats at r=13 in the mouth of the shared carafe.
        self.mesh(
            OPTICS + "stopper",
            "crystal",
            place(151, (191 - 6 - 6 / 7) * bottle[1], -72),
            bottle,
        )
        self.media["pinot"] = {
            "type": "homogeneous",
            "sigma_a": [11.0, 145.0, 165.0],
            "sigma_s": [0.091, 0.033, 0.031],
            "g": 0.31,
        }
        # A trace of dried red on the lip and interrupted runs from the
        # previous fill. Tint transmission, not the white Fresnel reflection.
        v, u = np.mgrid[0:1:768j, 0:1:768j]
        tint = 0.22 * np.exp(-(((u - 0.61) / 0.058) ** 4) - ((v - 0.905) / 0.005) ** 2)
        for x, end, width in [
            (0.22, 0.668, 0.004),
            (0.34, 0.696, 0.003),
            (0.72, 0.671, 0.005),
            (0.79, 0.695, 0.002),
        ]:
            dx = u - x + 0.002 * np.sin(161 * v)
            tint += 0.135 * np.exp(-((dx / width) ** 2) - ((v - end) / 0.021) ** 4)
            tint += 0.17 * np.exp(
                -((dx / (width * 1.72)) ** 2) - ((v - end + 0.019) / 0.003) ** 2
            )
        self.write_map("residue", 255 - tint[:, :, None] * [18, 220, 207])
        self.materials["tulip"] = {
            "type": "dielectric",
            "ior": 1.50,
            "albedo": "residue",
        }
        data = (ROOT / "assets/hero_caustics/goblet.ply").read_bytes()
        header, body = data.split(b"end_header\n", 1)
        count = int(header.split(b"element vertex ")[1].splitlines()[0])
        points = np.frombuffer(body, "<f4", count=6 * count).reshape(-1, 6)
        tri = np.frombuffer(body, "u1,(3,)<u4", offset=count * 24)["f1"]
        scale = 80
        center = place(92, -scale * float(points[:, 1].min()), 17)
        # Cut on an existing inner latitude. Reversing the wetted faces makes the
        # medium transition glass -> wine occur on entry, without a second wall.
        p = points[tri].mean(axis=1)
        wet = (
            (p[:, 0] * p[:, 3] + p[:, 2] * p[:, 5] < 0)
            & (p[:, 1] > 1.275)
            & (p[:, 1] < 1.6872)
        )
        rim = points[np.intersect1d(tri[wet], tri[~wet]), :3]
        assert len(rim) == 192 and np.ptp(rim[:, 1]) == 0
        for name, faces, sign in [
            ("crystal", tri[~wet], 1),
            ("wetted", tri[wet, ::-1], -1),
        ]:
            ids, idx = np.unique(faces.ravel(), return_inverse=True)
            pts = points[ids].copy()
            pts[:, 3:] *= sign
            kw = {} if sign == 1 else {"interior_medium": "pinot"}
            if sign == 1:
                u = 0.5 + pts[:, 0] * 0.63
                v = 0.03 + pts[:, 1] * 0.36 - 0.33 * np.clip(-5 * pts[:, 2], 0, 1)
                pts = np.column_stack((pts, u, v))
            self.mesh(
                ply(name, pts, idx.reshape(-1, 3)),
                "tulip" if sign == 1 else name,
                center,
                scale,
                **kw,
            )
        ring = rim[np.argsort(-np.arctan2(rim[:, 2], rim[:, 0]))]
        dist = np.array(
            [0, 0.001, 0.002, 0.004, 0.007, 0.011, 0.018, 0.026, 0.05, 0.12, 0.27, 0.46]
        )
        rows = np.tile(ring, (len(dist), 1, 1))
        rows[:, :, [0, 2]] *= (1 - dist / np.hypot(*ring[0, [0, 2]]))[:, None, None]
        rows[:, :, 1] -= 0.013 * (1 - np.exp(-dist / 0.009))[:, None]
        assert np.array_equal(rows[0], ring)
        pts = np.vstack([rows.reshape(-1, 3), [0, rows[-1, 0, 1], 0]])
        n = len(rim)
        last = len(pts) - 1
        f = grid(len(rows), n, True)
        f = np.vstack(
            [f, [(last - n + i, last - n + (i + 1) % n, last) for i in range(n)]]
        )
        self.mesh(
            ply("meniscus", pts, f), "surface", center, scale, interior_medium="pinot"
        )

    def candle(self):
        x, _, z = place(-123, 0, -119)
        self.turn(
            "pricket",
            "brass",
            [x, 0, z],
            [
                (0, 2),
                (39, 2),
                (40, 0),
                (45, 0),
                (47, 0.7),
                (48, 2),
                (47.5, 3.5),
                (45, 4),
                (44.8, 5),
                (45, 6),
                (44, 7),
                (39, 7.5),
                (38, 8),
                (37, 10),
                (34, 11),
                (30, 12),
                (23, 15),
                (19, 18),
                (16, 22),
                (15, 24),
                (15, 25),
                (17, 26),
                (17, 28),
                (15, 29),
                (11, 30),
                (10, 32),
                (10, 35),
                (13, 38),
                (14, 41),
                (13, 45),
                (10, 47),
                (8, 48),
                (7, 51),
                (6.6, 64),
                (7.5, 67),
                (9, 69),
                (12, 70),
                (12, 72),
                (10, 73),
                (10, 75),
                (16, 77),
                (24, 79),
                (28, 81),
                (29, 83),
                (29, 84),
                (28, 85),
                (26, 84.5),
                (24, 83),
                (19, 82),
                (16, 82),
                (15, 84),
                (15, 97),
                (17, 98),
                (17, 100),
                (16, 101),
                (12, 101),
                (12, 87),
                (0, 87),
            ],
        )
        # Blend runs of wax into one manifold skin to avoid overlapping SSS shells.
        n = 160
        a = tau * np.arange(n) / n
        y = np.r_[
            87,
            88,
            np.linspace(99, 212, 182),
            212.8,
            213,
            212.4,
            211.5,
            210.4,
            209.6,
            209.3,
        ][:, None]
        radius = np.r_[
            10, 10.6, np.linspace(10.55, 9.65, 182), 9.35, 8.5, 7.5, 6.6, 5.3, 4.0, 1.0
        ][:, None]
        radius = (
            radius + 0.11 * np.sin(a * 6 + y * 0.184) + 0.19 * np.sin(a * 3 - y * 0.071)
        )
        for angle, end, w in [
            (-1.35, 114, 0.225),
            (-1.99, 186, 0.14),
            (-0.39, 147, 0.236),
            (-2.87, 206, 0.31),
            (0.6, 169, 0.18),
            (-1.07, 195, 0.21),
        ]:
            delta = np.angle(np.exp(1j * (a - angle + 0.062 * np.sin(y * 0.14))))
            drop = np.exp(-(((y - end) / 3.3) ** 2))
            radius += (
                (1.65 + 2.25 * drop)
                * np.exp(-((delta / (w * (1 + 0.4 * drop))) ** 2))
                * np.clip((y - end + 3) / 2.9, 0, 1)
                * np.clip((radius - 7) / 2, 0, 1)
            )
        yy = y + (3.7 * np.sin(2 * a + 0.13) + 1.33 * np.cos(5 * a)) * np.clip(
            (y - 203) / 9, 0, 1
        ) * np.clip((radius - 4) / 4, 0, 1)
        p = np.stack([radius * np.cos(a), yy, -radius * np.sin(a)], axis=-1).reshape(
            -1, 3
        )
        f = grid(len(y), n, True).tolist()
        for i in range(n):
            j = (i + 1) % n
            f.extend([(len(p), j, i), (len(p) - n + i, len(p) - n + j, len(p) + 1)])
        p = np.vstack([p, [0, 87, 0], [0, 209.3, 0]])
        # Compress the remaining wax above the socket and cant the stub.
        burnt = np.maximum(0, p[:, 1] - 101)
        p[:, 1] -= burnt * 0.37
        p[:, 0] += burnt * 0.049
        self.mesh(ply("beeswax", p, f), "wax", [x, 0, z])
        for dx, dz, r in [(14, 14, 4.7), (9, 18, 2.6), (0, 21, 1.45), (-14, 12, 2.95)]:
            self.add("sphere", "wax", [x + dx, 82.4, z + dz], [r, r * 0.41, r * 0.88])
        x += 108.3 * 0.049
        tip = 209.3 - 108.3 * 0.37
        self.turn(
            "wick",
            "char",
            [x, tip, z],
            [(0, 0), (0.78, 0), (0.75, 5.4), (0.52, 7), (0, 7.3)],
        )
        self.volume(
            "flame",
            "heterogeneous_fire",
            [x - 8, tip + 6.1, z - 8],
            [x + 8, tip + 40, z + 8],
            resolution=[48, 96, 48],
            macro_resolution=[6, 12, 6],
            density_scale=1550,
            temperature_scale=1.46,
            sigma_a=[0.18] * 3,
            sigma_s=[0.008] * 3,
            seed=77,
        )

    def knife(self):
        self.cutlery_maps()
        self.materials.update(
            steel={
                "type": "rough_conductor",
                "albedo": "steel_diff",
                "roughness": "steel_rough",
                "anisotropy": -0.76,
            },
            bolster={
                "type": "rough_conductor",
                "albedo": [0.57, 0.48, 0.355],
                "roughness": 0.31,
                "anisotropy": 0.32,
            },
            tang={
                "type": "principled",
                "albedo": [0.57, 0.54, 0.48],
                "metallic": 0.81,
                "roughness": 0.31,
            },
            seam={"type": "diffuse", "albedo": [0.015, 0.009, 0.006]},
            pins={
                "type": "principled",
                "albedo": [0.75, 0.56, 0.27],
                "metallic": 0.72,
                "roughness": 0.32,
            },
            handle={
                "type": "principled",
                "albedo": "grip_diff",
                "roughness": "grip_rough",
                "specular": 0.47,
            },
        )

        # The blade bears on the rim at station 36.5 mm and the palm swell
        # on the linen at 177.45 mm. Rotate all parts as a rigid unit.
        def pose(t, w, h):
            t, w, h = np.broadcast_arrays(t, w, h)
            roll = -14.25 * pi / 180
            yaw = 14.5 * pi / 180
            side = w * cos(roll) - h * sin(roll)
            height = w * sin(roll) + h * cos(roll) - 0.09183883 * t
            pitch = 0.0150267746
            t, height = (
                t * cos(pitch) - height * sin(pitch),
                height * cos(pitch) + t * sin(pitch),
            )
            return dish_point(
                cos(yaw) * t - sin(yaw) * side,
                22.9834025 + height,
                81 + sin(yaw) * t + cos(yaw) * side,
            )

        # Independently shaded flats preserve the polished cutting bevel.
        def forge(stations, w, h, across):
            t = np.broadcast_to(stations[:, None], w.shape)
            xyz = pose(t, w, h)
            along = 0.005 + 0.99 * (t - t.min()) / np.ptp(t)
            uv = np.stack((along, 1 - across), axis=-1)
            points, faces = [], []
            f = grid(len(stations), 2)
            for i in range(w.shape[1]):
                pair = [i - 1, i]
                pts = xyz[:, pair].reshape(-1, 3)
                tex = uv[:, pair].reshape(-1, 2)
                faces.extend(f + len(points))
                points.extend(shaded(pts, f, tex))
            cap = xyz[0]
            ring = np.arange(len(cap))
            fan = np.column_stack(
                (ring, np.roll(ring, -1), np.full_like(ring, len(cap)))
            )[:, ::-1]
            faces.extend(fan + len(points))
            points.extend(
                shaded(
                    np.vstack((cap, cap.mean(axis=0))),
                    fan,
                    np.vstack((uv[0], [0.5, 0.5])),
                )
            )
            self.mesh(
                ply("blade", points, faces),
                "steel",
                normal_map="steel_nor",
                normal_strength=STEEL_NORMAL_SCALE,
            )

        # Tip, curved belly, straight back, squared heel and narrow choil.
        # Dimensions are station, spine, edge and half-thickness (mm).
        t, back, edge, thick = np.array(
            [
                (0, -5.7, -5.57, 0.055),
                (1.3, -5.95, -4.73, 0.175),
                (5, -6.54, -2.14, 0.28),
                (11, -7.2, 1.56, 0.42),
                (19, -7.87, 4.93, 0.56),
                (29, -8.51, 7.58, 0.66),
                (43, -8.95, 9.3, 0.73),
                (66, -9.16, 10.03, 0.79),
                (80, -9.22, 10.1, 0.81),
                (83.9, -9.22, 10.05, 0.81),
                (84.5, -9.2, 9.88, 0.81),
                (84.9, -9.14, 6.1, 0.81),
                (85.6, -8.99, 5.48, 0.81),
                (86.5, -8.75, 5.29, 0.81),
                (90.2, -7.48, 5.23, 0.81),
            ]
        ).T
        # Full-thickness land, shallow primary grind, then the polished edge.
        fraction = np.array([1, 0.96, 0.17, 0.013, 0, 0, 0.013, 0.17, 0.96, 1])
        width = edge - back
        w = back[:, None] + width[:, None] * fraction
        h = thick[:, None] * np.array(
            [0.024, 0.28, 1, 1, 0.71, -0.71, -1, -1, -0.28, -0.024]
        )
        across = np.broadcast_to(0.005 + fraction * 0.99, w.shape)
        forge(t, w, h, across)
        self.grip(pose)

    def grip(self, pose):
        # Elliptical rolled shoulder and gently waisted, nickel-silver bolster.
        t, radius, depth = np.array(
            [
                (89.87, 0.08, 0.07),
                (89.88, 6.83, 4.52),
                (89.95, 7.53, 5.08),
                (90.2, 8.06, 5.52),
                (90.65, 8.38, 5.92),
                (91.16, 8.46, 6.11),
                (92.2, 8.38, 6.17),
                (93.6, 8.12, 6.12),
                (94.8, 7.97, 6.05),
                (96.1, 7.99, 6.08),
                (97, 8.08, 6.15),
                (97.65, 8.12, 6.19),
                (97.92, 8.07, 6.09),
                (98.08, 7.9, 5.98),
                (98.15, 7.2, 5.4),
            ]
        ).T[:, :, None]
        phi = np.arange(96) * tau / 96
        ferrule = pose(t, radius * np.cos(phi) - 0.87, depth * np.sin(phi))
        f = grid(*ferrule.shape[:2], True)
        pts = ferrule.reshape(-1, 3)
        self.mesh(ply("ferrule", shaded(pts, f, np.zeros((len(pts), 2))), f), "bolster")

        # Symmetric walnut scales flank a tapered full tang. The last 10 mm
        # turn over an ellipsoidal dome, with a single pole instead of a cap.
        t = np.r_[
            np.linspace(98.01, 177, 128),
            177 + 10 * np.sin(np.linspace(0.045, 1.56, 36)),
        ][:, None]
        angle = np.linspace(0, pi, 57)

        def profile(station):
            palm = np.exp(-(((station - 159) / 23) ** 2))
            waist = np.exp(-(((station - 117) / 12) ** 2))
            heel = np.exp(-(((station - 179) / 11) ** 2))
            dome = np.sqrt(np.maximum(0, 1 - (np.maximum(0, station - 177) / 10) ** 2))
            blend = 1 - 0.04 * np.exp(-(((station - 98) / 0.5) ** 2))
            breadth = (8.18 - 0.96 * waist + 1.37 * palm + 1.04 * heel) * dome * blend
            depth = (5.43 - 0.45 * waist + 1.76934 * palm + 0.58 * heel) * dome * blend
            center = -0.83 - 0.89 * waist + 0.24 * palm + 2.45 * heel
            half_tang = 0.91 - 0.21 * (station - 98) / 89
            return breadth, depth, center, half_tang

        width, depth, center, half_tang = profile(t)
        side = center + width * np.cos(angle)
        height = half_tang + depth * np.sin(angle)
        # A narrow, dark glue line separates the eased walnut from the metal.
        uv = np.stack(
            (0.02 + 0.96 * (np.broadcast_to(t, side.shape) - 98) / 89, 0.5 - side / 25),
            axis=-1,
        )
        count = side.size + 1
        rim = np.arange(side.size).reshape(side.shape)
        last = rim[-1, :-1]
        fan = np.column_stack((last, last + 1, np.full_like(last, side.size)))
        idx = np.vstack([grid(*side.shape), fan])
        _, _, end, tip = profile(187)
        coords = np.vstack((uv.reshape(-1, 2), [0.98, 0.5 - end / 25]))
        scales = []
        for sign in [1, -1]:
            xyz = pose(t, side, sign * height).reshape(-1, 3)
            faces = idx[:, ::sign]
            xyz = np.vstack([xyz, pose(187, end, sign * tip)])
            scales.append(shaded(xyz, faces, coords))
        self.mesh(
            ply("briar", np.vstack(scales), np.vstack((idx, idx[:, ::-1] + count))),
            "handle",
            normal_map="grip_nor",
            normal_strength=0.29,
        )

        # Recess the glue line along the perimeter normal, including the
        # rounded turn across the butt, not just along the two straight runs.
        station = np.r_[t[:, 0], 187, t[::-1, 0]]
        across = np.r_[side[:, 0], end, side[::-1, -1]]
        half = np.r_[half_tang[:, 0], tip, half_tang[::-1, 0]]
        direction = unit(np.column_stack((-np.gradient(across), np.gradient(station))))
        for name, edge, offset in [
            ("tang", [-0.81, -0.74, 0.74, 0.81], [-0.13, -0.055, -0.055, -0.13]),
            ("seam", [-1, -0.81], [0, -0.13]),
            ("seam_far", [0.81, 1], [-0.13, 0]),
        ]:
            xyz = pose(
                station + direction[:, 0] * np.array(offset)[:, None],
                across + direction[:, 1] * np.array(offset)[:, None],
                half * np.array(edge)[:, None],
            )
            f = grid(*xyz.shape[:2])[:, ::-1]
            pts = xyz.reshape(-1, 3)
            self.mesh(
                ply(name, shaded(pts, f, np.zeros((len(pts), 2))), f),
                "tang" if name == "tang" else "seam",
            )

        # Brass pin ends are filed to the curved scale faces. Project each
        # circumference through the same cross-section as the surrounding wood.
        pins, triangles = [], []
        radii = np.array([0.03, 0.7, 1.31, 1.62, 1.7, 1.75])[:, None]
        lift = np.array([0.076, 0.069, 0.054, 0.035, 0.003, -0.17])[:, None]
        phi = np.arange(48) * tau / 48
        for station in (110, 139, 170):
            x = station + radii * np.cos(phi)
            w = profile(station)[2] + 0.82 + radii * np.sin(phi)
            width, depth, center, half = profile(x)
            h = half + depth * np.sqrt(1 - ((w - center) / width) ** 2) + lift
            for sign in [1, -1]:
                pts = pose(x, w, sign * h).reshape(-1, 3)
                ring = np.arange(len(phi))
                fan = np.column_stack(
                    (ring, np.roll(ring, -1), np.full_like(ring, len(pts)))
                )
                f = np.vstack((grid(*x.shape, True)[:, ::-1], fan))[:, ::sign]
                pts = np.vstack([pts, pts[: len(phi)].mean(axis=0)])
                triangles.extend(f + len(pins))
                pins.extend(shaded(pts, f, np.zeros((len(pts), 2))))
        self.mesh(ply("pins", pins, triangles), "pins")

    def cutlery_maps(self):
        # Fine 600-grit hand-rubbed longitudinal brushed stainless/carbon steel.
        # Multi-scale parallel grooves run along blade length u (heel-to-tip),
        # paired with negative GGX anisotropy (-0.76) for a crisp satin sheen,
        # a clean shinogi transition to the upper flat, and a honed cutting bevel.
        rng = np.random.default_rng(4137)
        w_tex, h_tex = 4096, 768
        v, u = np.mgrid[0 : 1 : h_tex * 1j, 0 : 1 : w_tex * 1j].astype(np.float32)

        def smoothstep(e0, e1, x):
            t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        def streak_noise(ny, nx, mode=Image.Resampling.BILINEAR):
            raw = rng.normal(0.0, 1.0, (ny, nx)).astype(np.float32)
            return np.asarray(
                Image.fromarray(raw).resize((w_tex, h_tex), mode), dtype=np.float32
            )

        edge_mask = 1.0 - smoothstep(0.036, 0.052, v)
        land_mask = smoothstep(0.822, 0.834, v)
        spine_mask = smoothstep(0.980, 0.990, v)
        bevel_mask = np.clip(1.0 - edge_mask - land_mask, 0.0, 1.0)
        shinogi = np.exp(-(((v - 0.827) / 0.005) ** 2)).astype(np.float32)
        tip_fade = smoothstep(0.02, 0.18, u)

        g_micro = streak_noise(420, 6)
        g_fine = streak_noise(220, 5)
        g_med = streak_noise(115, 4)
        g_broad = streak_noise(42, 3, Image.Resampling.BICUBIC)

        discrete_h = np.zeros((h_tex, w_tex), dtype=np.float32)
        discrete_r = np.zeros((h_tex, w_tex), dtype=np.float32)
        for _ in range(160):
            cy = rng.uniform(0.055, 0.96)
            cx = rng.uniform(0.05, 1.0)
            slen = rng.uniform(0.20, 0.72)
            swid = rng.uniform(0.0010, 0.0026)
            tilt = rng.uniform(-0.006, 0.006)
            du_s = u - cx
            dv_s = (v - cy) + tilt * du_s
            tr = np.exp(-((du_s / slen) ** 2) - (dv_s / swid) ** 2).astype(np.float32)
            discrete_h -= rng.uniform(0.00022, 0.00058) * tr
            discrete_r += rng.uniform(0.012, 0.032) * tr

        for _ in range(20):
            cx = rng.uniform(0.14, 0.88)
            cy = rng.uniform(0.08, 0.68)
            ang = rng.uniform(-0.40, 0.40)
            dx = (u - cx) * 90.2
            dy = (v - cy) * 19.3
            s_along = dx * cos(ang) + dy * sin(ang)
            s_perp = -dx * sin(ang) + dy * cos(ang)
            slen = rng.uniform(2.5, 8.5)
            swid = rng.uniform(0.024, 0.046)
            scr = np.exp(-((s_along / slen) ** 2) - (s_perp / swid) ** 2).astype(
                np.float32
            )
            discrete_h -= rng.uniform(0.00030, 0.00068) * scr
            discrete_r += rng.uniform(0.016, 0.036) * scr

        groove = (
            (1.0 - edge_mask)
            * (0.36 * g_micro + 0.48 * g_fine + 0.22 * g_med + 0.06 * g_broad)
            * (0.35 + 0.65 * tip_fade)
        )
        height = (
            bevel_mask
            * (0.00022 * g_micro + 0.00044 * g_fine + 0.00028 * g_med)
            * (0.20 + 0.80 * tip_fade)
            + land_mask
            * (0.00012 * g_micro + 0.00022 * g_fine + 0.00014 * g_med)
            * (0.20 + 0.80 * tip_fade)
            + (1.0 - edge_mask) * discrete_h * (0.25 + 0.75 * tip_fade)
        ) + 0.00065 * shinogi
        rough = (
            bevel_mask
            * (
                0.182
                + (0.020 * g_fine + 0.013 * g_med + 0.007 * g_broad)
                * (0.35 + 0.65 * tip_fade)
            )
            + land_mask
            * (0.128 + (0.012 * g_fine + 0.008 * g_med) * (0.35 + 0.65 * tip_fade))
            + edge_mask * (0.058 + 0.005 * g_micro)
            + (1.0 - edge_mask) * discrete_r * (0.35 + 0.65 * tip_fade)
        )
        soft_tone = streak_noise(3, 6, Image.Resampling.BICUBIC)
        oxide = np.exp(
            -(((u - 0.45) / 0.42) ** 2) - ((v - 0.48) / 0.46) ** 2
        ) * np.clip(0.24 + 0.08 * soft_tone, 0.0, 0.45)
        base_rgb = np.array([190.0, 194.0, 200.0], dtype=np.float32)
        steel = base_rgb[None, None, :] - oxide[:, :, None] * np.array(
            [3.0, 5.5, 9.0], dtype=np.float32
        )
        steel += groove[:, :, None] * 7.5
        steel -= np.clip(discrete_r[:, :, None] * 120.0, 0.0, 11.0)
        steel += edge_mask[:, :, None] * np.array([25.0, 25.0, 24.0], dtype=np.float32)
        steel += land_mask[:, :, None] * np.array([8.0, 8.0, 8.0], dtype=np.float32)
        steel = np.clip(steel, 148.0, 244.0)
        self.write_map("steel_diff", steel)
        # Differentiate micrometre-scale scoring in mm, not in texels.
        # Store slopes at higher gain to avoid losing them to 8-bit PNG
        # quantization. The instance rescales tangent XY before normalization.
        dv, du = np.gradient(height, 19.3 / h_tex, 90.2 / w_tex)
        normal = unit(
            np.stack((-du, -dv, np.full_like(du, STEEL_NORMAL_SCALE)), axis=2)
        )
        self.write_map("steel_nor", 127.5 + 127.5 * normal)
        rough = np.where(spine_mask > 0.5, 0.105, rough)
        self.write_map("steel_rough", 255.0 * np.clip(rough, 0.048, 0.30))

        # A real tangential cut from the 4K scan, across 100 x 25 mm.
        scan = ROOT / "assets/scans_wood/wood_table_worn"
        crop = (1480, 1930, 2224, 2116)
        with Image.open(scan / "diff.png") as im:
            pores = np.array(im.crop(crop).convert("RGB"), dtype=np.float32)
            self.write_map("grip_diff", pores * [1.15, 1.29, 1.31] + [20, 19, 13])
        with Image.open(scan / "rough.png") as im:
            r = np.array(im.crop(crop).convert("L"), dtype=np.float32)
            wear = np.exp(-(((np.linspace(0, 1, r.shape[1]) - 0.49) / 0.29) ** 2))
            self.write_map(
                "grip_rough", 255 * np.clip(r * 0.0021 - 0.054 * wear, 0.28, 0.46)
            )
        with Image.open(scan / "nor_gl.png") as im:
            n = np.array(im.crop(crop).convert("RGB"))
            n[:, :, 1] = 255 - n[:, :, 1]
            self.write_map("grip_nor", n)

    def remnants(self):
        self.materials.update(
            seed={
                "type": "principled",
                "albedo": [0.86, 0.715, 0.455],
                "roughness": 0.36,
                "specular": 0.47,
            },
            drops={
                "type": "principled",
                "albedo": [0.79, 0.30, 0.028],
                "roughness": 0.095,
            },
        )
        for u, v, r in [
            (-55, 42, 2.6),
            (-58, 34, 1.55),
            (-42, 54, 1.16),
            (-46, 53, 0.82),
            (15, 64, 0.83),
        ]:
            self.add(
                "sphere", "drops", dish_point(u, PLATE_TOP, v), [r, r * 0.39, r * 0.91]
            )
        # Flattened citrus pips have a plump base, a narrow hooked tip and
        # a barely ridged testa. Seat each on the flat floor of the dish.
        a = np.linspace(0, pi, 74)
        taper = np.sin(a) * (1 + 0.39 * np.cos(a))
        profile = list(zip(taper, -3.48 * np.cos(a)))
        profile[-1] = (0, 3.48)
        p, f = lathe(profile, 64)
        x, z, y = p.T.copy()
        ridge = self.rng.normal(0, 0.012, (72, 64))
        p[1:-1, 0] *= 1 + ridge.ravel()
        p[:, 0] = 1.7 * p[:, 0] + 0.43 * (z / 3.48) ** 3
        p[:, 1] = -1.04 * y + 0.13 * x**2
        p[:, 1] -= p[:, 1].min()
        p[:, 2] = z
        seed = ply("seed", shaded(p, f, np.column_stack((x, z))), f)
        for u, v, yaw, scale in [
            (-63, 23, 45, 0.93),
            (38, 37, -31, 1.04),
            (52, 30, 65, 0.82),
        ]:
            self.mesh(seed, "seed", dish_point(u, PLATE_TOP, v), scale, [0, yaw, 0])

    def harvest(self):
        cx, _, cz = place(-260, 0, -132)
        self.turn(
            "salt_crock",
            "clay",
            [cx, 0, cz],
            [
                (0, 1),
                (41, 1),
                (42, 0),
                (46, 0),
                (49, 2),
                (50, 6),
                (52, 8),
                (53, 16),
                (62, 32),
                (69, 52),
                (71, 72),
                (69, 90),
                (64, 103),
                (56, 112),
                (45, 118),
                (41, 121),
                (40, 125),
                (41, 131),
                (45, 135),
                (47, 136),
                (47, 140),
                (45, 142),
                (38, 142),
                (36, 140),
                (35, 132),
                (35, 120),
                (46, 112),
                (58, 98),
                (64, 75),
                (62, 52),
                (56, 37),
                (50, 25),
                (43, 12),
                (0, 12),
            ],
        )
        self.turn(
            "hay_bed", "grain", [cx, 12, cz], [(0, 0), (32, 0), (40, 101), (0, 101)]
        )
        rng = self.rng
        awns = []
        vertices = []
        faces = []

        def append(v, f):
            faces.extend(np.asarray(f) + len(vertices))
            vertices.extend(v)

        hull, tri = lathe(
            [
                (0.0, 0),
                (0.78, 0.28),
                (1.0, 0.51),
                (0.77, 0.74),
                (0.27, 0.96),
                (0.0, 1.0),
            ],
            8,
        )
        for i in range(23):
            angle = tau * i / 23 + rng.uniform(-0.055, 0.055)
            offset = np.array([cos(angle), 0, sin(angle)])
            neck = np.array([cx, 140, cz]) + offset * rng.uniform(9, 30)
            axis = unit(
                np.array([rng.uniform(-0.115, 0.115) + 0.05, 1, 0])
                + offset * rng.uniform(0.19, 0.62)
            )
            side = unit(np.cross(axis, [0.0, 0.0, 1.0]))
            cross = np.cross(side, axis)
            base = neck - axis * ((neck[1] - 113) / axis[1])
            top = neck + axis * rng.uniform(16, 82)
            stem, idx = lathe(
                [
                    (0, 0),
                    (0.91, 0),
                    (0.75, np.linalg.norm(top - base) + 51),
                    (0, np.linalg.norm(top - base) + 51),
                ],
                9,
            )
            append(base + stem @ np.stack([side, axis, cross]), idx)
            for j in range(34):
                t = j / 34
                a = pi * j * 0.96 + (j % 3) * 0.51 + angle
                out = side * cos(a) + cross * sin(a)
                heading = unit(axis + out * rng.uniform(0.37, 0.54))
                right = unit(np.cross(heading, out))
                p = top + axis * t * 47 + out * 0.52
                radius = 1.86 - 0.75 * t**4
                depth = rng.uniform(8.7, 11.2)
                append(
                    p
                    + hull
                    @ np.stack(
                        [
                            right * radius,
                            heading * depth,
                            np.cross(right, heading) * radius,
                        ]
                    ),
                    tri,
                )
                start = p + heading * depth * 0.94
                tip = start + (axis + out * 0.25) * rng.uniform(13, 31)
                controls = np.array(
                    [start, start * 0.66 + tip * 0.34, start * 0.32 + tip * 0.68, tip]
                )
                awns.append({"p": controls.round(3).tolist(), "r0": 0.145, "r1": 0.023})
        self.mesh(ply("emmer", vertices, faces), "grain")
        self.add("hair", "awn", curves=awns)


if __name__ == "__main__":
    main()
