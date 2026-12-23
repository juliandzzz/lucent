"""Generate both optics showcases: python3 scripts/gen_hero_optics.py

Run from Python with NumPy/Pillow and Blender 5.3 installed. Bundled CC0 maps:
https://polyhaven.com/a/dikhololo_night, /a/studio_small_08, /a/dark_wooden_planks.
"""

import json
import subprocess
import sys
from math import cos, sin, tau
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/hero_optics"
PREFIX = "../assets/hero_optics/"
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


def main():
    ASSETS.mkdir(exist_ok=True, parents=True)
    if "bpy" in sys.modules:
        models()
        return
    from PIL import Image, ImageDraw

    n = 4096
    aperture = Image.new("L", (n, n))
    theta = np.arange(10) * tau / 10 + tau / 4
    radii = np.tile([0.49, 0.205], 5)
    points = n * (
        0.5 + radii[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])
    )
    ImageDraw.Draw(aperture).polygon(list(map(tuple, points)), fill=255)
    aperture.resize((512, 512), Image.Resampling.LANCZOS).save(
        ASSETS / "bokeh_star.png"
    )
    # Blue-hour seamless studio backdrop, stored in linear RGB.
    y, x = np.mgrid[-1:1:480j, -1:1:768j]
    c = np.exp(-3.3 * ((x + 0.25) ** 2 + (y - 0.32) ** 2))
    d = np.exp(-4.2 * ((x - 0.68) ** 2 + (y + 0.33) ** 2))
    sky = np.stack(
        [
            0.01 + 0.035 * c + 0.082 * d,
            0.015 + 0.125 * c + 0.02 * d,
            0.044 + 0.22 * c + 0.088 * d,
        ],
        axis=-1,
    )
    Image.fromarray(np.uint8(114 * sky)).save(ASSETS / "twilight.png")
    subprocess.run(
        [
            BLENDER,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            __file__,
        ],
        check=True,
    )
    for name, scene in [
        ("iridescent_bokeh", bubbles()),
        ("double_gauss_still", still()),
    ]:
        path = ROOT / "scenes" / f"hero_{name}.json"
        path.write_text(json.dumps(scene, indent=2, allow_nan=False) + "\n")


def models():
    import bmesh
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)

    def export(name, verts, faces):
        geom = bpy.data.meshes.new(name)
        geom.from_pydata(verts, [], faces)
        bm = bmesh.new()
        bm.from_mesh(geom)
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(geom)
        bm.free()
        for p in geom.polygons:
            p.use_smooth = True
        ob = bpy.data.objects.new(name, geom)
        bpy.context.collection.objects.link(ob)
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        result = bpy.ops.wm.ply_export(
            filepath=str(ASSETS / (name + ".ply")),
            forward_axis="Y",
            up_axis="Z",
            export_normals=True,
            export_selected_objects=True,
            export_triangulated_mesh=True,
        )
        assert result == {"FINISHED"}
        bpy.data.objects.remove(ob, do_unlink=True)

    def grid(name, rings, closed=False):
        n = len(rings[0])
        m = len(rings)
        faces = [
            (
                i * n + j,
                i * n + (j + 1) % n,
                (i + 1) % m * n + (j + 1) % n,
                (i + 1) % m * n + j,
            )
            for i in range(m if closed else m - 1)
            for j in range(n)
        ]
        export(name, [v for ring in rings for v in ring], faces)

    def lathe(name, profile, ribs=0):
        rings = []
        for r, y, *flute in profile:
            a = np.arange(256 if ribs else 128) * tau / (256 if ribs else 128)
            radius = r + (flute[0] * np.cos(ribs * a) if flute else 0)
            rings.append(
                np.column_stack(
                    [radius * np.cos(a), np.full_like(a, y), radius * np.sin(a)]
                )
            )
        grid(name, rings)

    # A closed figure-eight swept with a twisting elliptic section and gold welts.
    t = np.arange(512) * tau / 512
    c = np.column_stack(
        [
            0.56 * np.sin(2 * t) + 0.32 * np.cos(t),
            1.37 + 1.02 * np.cos(t),
            0.27 * np.sin(t),
        ]
    )
    v = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    v /= np.linalg.norm(v, axis=1)[:, None]
    u = np.cross(v, [0, 0, 1])
    u /= np.linalg.norm(u, axis=1)[:, None]
    w = np.cross(v, u)
    a = np.cos(t)[:, None] * u + np.sin(t)[:, None] * w
    b = np.cross(v, a)
    for name, offset, width, depth, n in [
        ("ribbon", 0, 0.169, 0.108, 48),
        ("vermeil", 0.171, 0.026, 0.026, 16),
        ("edge", -0.171, 0.014, 0.014, 12),
    ]:
        rings = [
            c + (offset + width * cos(theta)) * a + depth * sin(theta) * b
            for theta in np.arange(n) * tau / n
        ]
        grid(name, np.transpose(rings, (1, 0, 2)), True)
    lathe(
        "plinth",
        [
            (0, 0),
            (0.82, 0),
            (0.84, 0.006),
            (0.853, 0.019),
            (0.855, 0.04),
            (0.855, 0.09),
            (0.849, 0.10),
            (0.81, 0.11),
            (0.75, 0.114),
            (0.717, 0.13),
            (0.70, 0.151),
            (0.70, 0.19),
            (0.71, 0.205),
            (0.735, 0.214),
            (0.75, 0.224),
            (0.75, 0.24),
            (0.747, 0.249),
            (0.74, 0.254),
            (0.72, 0.255),
            (0, 0.255),
        ],
    )
    lathe(
        "band",
        [
            (0.67, 0.139),
            (0.705, 0.139),
            (0.718, 0.141),
            (0.722, 0.148),
            (0.722, 0.168),
            (0.718, 0.172),
            (0.67, 0.172),
            (0.67, 0.139),
        ],
    )
    lathe(
        "rim",
        [
            (0.97, -0.01),
            (0.99, -0.01),
            (1, -0.005),
            (1, 0.005),
            (0.99, 0.01),
            (0.97, 0.01),
            (0.97, -0.01),
        ],
    )
    # Still-life vessels in millimetres, turned inside and out.
    lathe(
        "vase",
        [
            (0, 0),
            (35, 0),
            (36, 1),
            (36, 5),
            (37, 6),
            (40, 10, 0.5),
            (46, 20, 1),
            (51, 35, 1.3),
            (53, 50, 1.6),
            (53, 65, 1.7),
            (52, 78, 1.7),
            (48, 90, 1.5),
            (40, 100, 1),
            (28, 108, 0.5),
            (21, 114),
            (18, 120),
            (17, 126),
            (17, 137),
            (18, 141),
            (21, 144),
            (21, 146),
            (20, 147),
            (17, 147),
            (16, 146),
            (14, 141),
            (14, 120),
            (20, 110),
            (42, 90),
            (48, 55),
            (36, 10),
            (0, 10),
        ],
        32,
    )
    lathe(
        "carafe",
        [
            (0, 0),
            (36, 0),
            (41, 1),
            (44, 4),
            (45, 8),
            (45, 12),
            (44, 15, 1),
            (42, 31, 1.5),
            (39, 75, 1.6),
            (37, 114, 1.5),
            (35, 141, 1.2),
            (32, 150, 0.9),
            (26, 157, 0.6),
            (18, 164),
            (15, 170),
            (15, 181),
            (18, 185),
            (18, 189),
            (17, 191),
            (13, 191),
            (12, 190),
            (12, 170),
            (14, 163),
            (29, 148),
            (33, 120),
            (40, 20),
            (39, 12),
            (0, 12),
        ],
        24,
    )
    lathe(
        "cup",
        [
            (0, 0),
            (22, 0),
            (24, 1),
            (24, 5),
            (28, 9),
            (33, 15),
            (37, 25),
            (39, 34),
            (40, 43),
            (40, 45),
            (39.5, 46),
            (38, 46),
            (37, 45),
            (36, 34),
            (34, 26),
            (30, 17),
            (25, 12),
            (18, 9),
            (0, 9),
        ],
    )
    lathe(
        "salver",
        [
            (0, 0),
            (51, 0),
            (52, 1),
            (52, 5),
            (56, 7),
            (67, 9),
            (72, 11),
            (74, 13),
            (74, 14),
            (73, 15),
            (70, 15),
            (67, 14),
            (61, 12),
            (55, 11),
            (0, 11),
        ],
    )
    lathe(
        "liquid", [(0, 0), (34, 0), (35, 1), (35.5, 2), (34, 1.8), (32, 1.6), (0, 1.6)]
    )
    # Rolled mandarin leaves taper to pointed tips and fold at the midrib.
    rings = []
    for t in np.linspace(0, 1, 25):
        a = np.arange(12) * tau / 12
        width = 9 * sin(t * tau / 2) ** 0.78
        z = width * np.cos(a)
        y = 7 * sin(t * 4.4) + np.abs(z) * 0.42 + width * 0.065 * np.sin(a)
        rings.append(np.column_stack([np.full_like(z, 37 * t), y, z]))
    grid("leaf", rings)
    lathe(
        "stopper",
        [
            (0, 0),
            (10, 0),
            (10, 5),
            (11, 6),
            (18, 9),
            (22, 14),
            (23, 19),
            (22, 24),
            (18, 29),
            (12, 32),
            (6, 33),
            (0, 33),
        ],
    )


def studio(camera, hdri, strength, exposure):
    return {
        "render": {
            "width": 960,
            "height": 600,
            "spp": 256,
            "max_depth": 10,
            "sampler": "halton",
            "integrator": "adaptive",
            "firefly_clamp": 24,
        },
        "postprocess": {
            "tonemap": "aces",
            "exposure": exposure,
            "denoise": True,
            "bloom": True,
            "bloom_threshold": 1,
            "bloom_intensity": 0.055,
        },
        "camera": camera,
        "environment": {"type": "envmap", "texture": "sky", "scale": strength},
        "textures": {"sky": {"type": "image", "file": PREFIX + hdri + "_1k.exr"}},
        "materials": {
            "brass": {
                "type": "rough_conductor",
                "roughness": 0.16,
                "albedo": [0.94, 0.56, 0.21],
            },
            "lamp": {"type": "emissive"},
        },
        "objects": [],
    }


def obj(kind, material, position, scale, rotate=(0, 0, 0), **kwargs):
    if kind not in ("sphere", "rectangle", "cube"):
        kwargs["file"] = (
            "../assets/meshes/bunny.ply" if kind == "bunny" else PREFIX + kind + ".ply"
        )
        kind = "mesh"
    return dict(
        type=kind,
        material=material,
        transform={"translate": position, "scale": scale, "rotate_deg": rotate},
        **kwargs,
    )


def bubbles():
    cam = {
        "type": "thinlens",
        "eye": [0, 1.73, -6.8],
        "target": [0, 1.33, 0],
        "fov": 28.2,
        "focus_distance": 6.79,
        "aperture_radius": 0.268,
        "bokeh_texture": PREFIX + "bokeh_star.png",
    }
    s = studio(cam, "dikhololo_night", 0.25, -0.6)
    s["textures"]["twilight"] = {
        "type": "image",
        "file": PREFIX + "twilight.png",
        "linear": True,
        "border": "clamp",
    }
    s["objects"].append(
        obj(
            "rectangle",
            "lamp",
            [0, -1.15, 42],
            [22, 14, 1],
            [0, 180, 0],
            emission="twilight",
        )
    )
    s["materials"].update(
        onyx={
            "type": "principled",
            "roughness": 0.19,
            "albedo": [0.011, 0.023, 0.048],
            "metallic": 0.56,
        },
        frost={
            "type": "rough_dielectric",
            "roughness": 0.15,
            "ior": 1.48,
            "albedo": [0.81, 0.98, 1],
        },
    )
    o = s["objects"]
    o.extend(
        [
            obj("rectangle", "onyx", [0, -0.001, 0], [24, 1.85, 1], [-90, 0, 0]),
            obj("plinth", "onyx", [0, 0, 0], 1),
            obj("band", "brass", [0, 0, 0], 1),
            obj("rim", "brass", [0, 0.046, 0], 0.857),
            obj("rim", "brass", [0, 0.245, 0], 0.751),
            obj("ribbon", "frost", [0, 0, 0], 1),
            obj("vermeil", "brass", [0, 0, 0], 1),
            obj("edge", "brass", [0, 0, 0], 1),
        ]
    )
    for x, y, z, r, nm in [
        (-1.41, 1.64, 0.04, 0.57, 405),
        (1.4, 0.95, -0.08, 0.46, 560),
        (0.14, 1.94, -0.10, 0.218, 320),
        (-1.06, 0.54, -0.19, 0.17, 680),
        (-0.81, 2.38, 0.22, 0.21, 490),
        (1.235, 2.12, 0.10, 0.26, 630),
        (1.82, 1.64, -0.36, 0.108, 280),
        (-1.89, 0.855, 0.35, 0.095, 305),
        (-0.47, 2.67, -0.38, 0.085, 350),
        (1.16, 1.66, 0.02, 0.078, 390),
    ]:
        key = f"film_{nm}"
        s["materials"][key] = {
            "type": "iridescent",
            "metallic": 0.0,
            "roughness": 0.003,
            "film_thickness_nm": nm,
            "film_ior": 1.41,
            "ior": 1.001,
            "albedo": [0.99, 0.99, 0.99],
        }
        o.append(obj("sphere", key, [x, y, z], r))
    for pos, size, rot, rgb in [
        ([-4, 2.4, -1], [1.35, 2.2, 1], [0, 78, 0], [4, 6, 9]),
        ([4.1, 2.7, 0.35], [1.4, 2.6, 1], [0, -96, 0], [8, 5, 3]),
        ([0, 5, 0.25], [2.5, 1.35, 1], [90, 0, 0], [5, 6, 8]),
        ([-2, 3.8, -4], [1.45, 0.32, 1], [30, 25, -20], [7, 7, 7]),
        ([4.75, 1.25, 2.25], [0.24, 2.2, 1], [0, -120, 0], [2, 5, 12]),
        ([0.1, 2.98, -3.3], [1.35, 0.055, 1], [20, 5, 8], [6, 7, 9]),
        ([-1.95, 1.5, -4], [0.07, 1.3, 1], [0, 12, -20], [5, 6, 8]),
        ([-5.9, 1.15, 2.25], [0.95, 1.2, 1], [0, 120, 0], [1, 4, 7]),
    ]:
        o.append(obj("rectangle", "lamp", pos, size, rot, emission=rgb))
    # Project the lights onto a loose rising arc; depth controls each star's diameter.
    palette = [[28, 11, 2], [1, 11, 20], [20, 1.7, 7], [0.7, 12, 6]]
    for x, y, d, j in [
        (-2.46, 1.09, 2, 1),
        (-2.25, 0.72, 6, 0),
        (-1.62, 0.64, 2, 2),
        (-0.851, 1.027, 1.68, 1),
        (-0.63, 1.47, 2, 3),
        (-1.39, 2.65, 6, 0),
        (-1.95, 2.52, 1.8, 1),
        (-2.38, 2.36, 4, 2),
        (-2.16, 1.993, 1.6, 0),
        (-0.12, 2.74, 2, 0),
        (1.08, 2.71, 4, 1),
        (1.62, 2.44, 2, 0),
        (2.16, 2.02, 5, 0),
        (2.41, 1.62, 2, 1),
        (2.47, 0.86, 5, 2),
        (2.075, 0.636, 3, 3),
        (1.715, 2.025, 2, 0),
        (0.785, 1.45, 4, 0),
    ]:
        o.append(
            obj(
                "sphere",
                "lamp",
                [x * d, 1.73 + (y - 1.73) * d, 6.8 * (d - 1)],
                0.024 * d,
                emission=palette[j],
            )
        )
    return s


def still():
    # At full aperture, the paraxial setting lies behind the sharpest part of the wavefront.
    cam = {
        "type": "realistic",
        "preset": "double_gauss",
        "sensor_width": 36,
        "eye": [0, 0.21, -0.74],
        "target": [0, 0.101, 0],
        "focus_distance": 0.739,
        "aperture_radius": 10,
    }
    s = studio(cam, "studio_small_08", 0.54, 2.35)
    s["render"]["firefly_clamp"] = 3.5
    s["postprocess"].update(bloom_threshold=0.24, bloom_intensity=0.035)
    for suffix in ["diff", "nor_gl", "rough"]:
        s["textures"][suffix] = {
            "type": "normal" if suffix == "nor_gl" else "image",
            "file": PREFIX + f"dark_wooden_planks_{suffix}_1k.jpg",
            "linear": suffix != "diff",
            "scale": [2.5, 2.5],
        }
    s["materials"].update(
        tea={"type": "principled", "roughness": 0.21, "albedo": [0.012, 0.133, 0.129]},
        ivory={"type": "principled", "roughness": 0.19, "albedo": [0.68, 0.60, 0.49]},
        oak={"type": "principled", "roughness": "rough", "albedo": "diff"},
        panel={"type": "diffuse", "albedo": [0.022, 0.126, 0.112]},
        orange={"type": "principled", "roughness": 0.46, "albedo": [0.87, 0.14, 0.01]},
        matcha={
            "type": "principled",
            "roughness": 0.12,
            "albedo": [0.054, 0.012, 0.003],
        },
        foliage={
            "type": "principled",
            "roughness": 0.42,
            "albedo": [0.082, 0.175, 0.021],
        },
        crystal={
            "type": "rough_dielectric",
            "roughness": 0.16,
            "ior": 1.48,
            "albedo": [1, 0.94, 0.81],
        },
    )
    o = s["objects"]
    o.append(
        obj(
            "rectangle",
            "oak",
            [0, 0, 0],
            [1, 1, 1],
            [-90, 14, 0],
            normal_map="nor_gl",
            normal_strength=0.36,
        )
    )
    o.append(obj("rectangle", "panel", [0, 0.4, 0.80], [2, 1, 1], [0, 180, 0]))
    for x in range(-4, 5):
        o.append(
            obj("cube", "brass", [0.23 * x + 0.075, 0.4, 0.793], [0.002, 0.9, 0.005])
        )
    o.append(obj("bunny", "ivory", [-0.008, 0.0094, 0.00], 0.088, [-90, 203, 0]))
    for name, mat, x, y, z, scale in [
        ("salver", "brass", 0, 0, 0, 1.03),
        ("vase", "tea", -146, 0, 82, 1.22),
        ("rim", "brass", -146, 178, 82, 26),
        ("rim", "brass", -146, 6, 82, 45),
        ("carafe", "crystal", 130, 0, 115, 0.96),
        ("stopper", "brass", 130, 182, 115, 0.96),
        ("rim", "brass", 130, 179, 115, 18),
        ("cup", "brass", -131, 0, -87, 1.1),
        ("liquid", "matcha", -131, 39, -87, 1.1),
        ("liquid", "matcha", 157, 51, -126, 1.15),
        ("cup", "tea", 157, 9, -126, 1.15),
        ("rim", "brass", 157, 61, -126, 46),
        ("salver", "brass", 157, 0, -126, 0.77),
    ]:
        o.append(obj(name, mat, [x * 0.001, y * 0.001, z * 0.001], scale * 0.001))
    for x, y, z, r in [(111, 25, -20, 28), (158, 26, 20, 29), (-75, 18, -62, 19)]:
        o.append(
            obj(
                "sphere",
                "orange",
                [x / 1000, y / 1000, z / 1000],
                [r / 1000, y / 1000, r / 1000],
            )
        )
        o.append(
            obj(
                "sphere",
                "panel",
                [x / 1000, 2 * y / 1000, z / 1000],
                [0.005, 0.0015, 0.005],
            )
        )
    for x, y, z, yaw, roll in [
        (111, 50, -20, 139, 14),
        (158, 52, 20, 219, 8),
        (-75, 36, -62, 21, -4),
    ]:
        o.append(
            obj(
                "leaf",
                "foliage",
                [x / 1000, y / 1000, z / 1000],
                0.001,
                [25, yaw, roll],
            )
        )
    for i in range(24):
        t = i / 23
        o.append(
            obj(
                "sphere",
                "brass",
                [-0.086 + 0.183 * t, 0.004, -0.125 + 0.038 * sin(4 * t + 0.13)],
                0.004,
            )
        )
    for x, y, z, r in [
        (-0.42, 0.23, 0.62, 0.007),
        (-0.38, 0.175, 0.55, 0.009),
        (-0.31, 0.15, 0.58, 0.005),
        (-0.135, 0.145, 0.62, 0.003),
        (-0.144, 0.117, 0.45, 0.005),
        (-0.117, 0.089, 0.42, 0.004),
        (-0.03, 0.187, 0.52, 0.003),
        (0.06, 0.206, 0.56, 0.006),
        (0.184, 0.193, 0.58, 0.004),
        (0.307, 0.166, 0.49, 0.006),
        (0.342, 0.202, 0.48, 0.009),
        (0.365, 0.253, 0.47, 0.006),
    ]:
        o.append(obj("sphere", "lamp", [x, y, z], r, emission=[22, 9, 2.4]))
    for pos, size, rot, rgb in [
        ([-0.46, 0.36, -0.14], [0.11, 0.15, 1], [25, 71, 0], [17, 14.4, 11.6]),
        ([0.56, 0.37, 0.17], [0.12, 0.22, 1], [33, -126, 0], [10, 11, 12]),
        ([0.15, 0.275, -0.33], [0.075, 0.09, 1], [32, -20, 0], [1.2, 1.24, 1.3]),
    ]:
        o.append(obj("rectangle", "lamp", pos, size, rot, emission=rgb))
    return s


if __name__ == "__main__":
    main()
