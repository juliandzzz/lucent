"""Generate procedural PBR maps (citrus peel, waxy mandarin leaf, travertine, satin walnut) and leaf UVs."""

from pathlib import Path

import gen_mandarins
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OPTICS = ROOT / "assets/hero_optics"
CAUSTICS = ROOT / "assets/hero_caustics"


def add_leaf_uvs(path: Path) -> None:
    raw = path.read_bytes()
    marker = b"end_header\n"
    end = raw.index(marker) + len(marker)
    header = raw[:end].decode("ascii")
    if "property float s\n" in header or "property float u\n" in header:
        return
    lines = header.splitlines()
    vcount = next(int(l.split()[-1]) for l in lines if l.startswith("element vertex "))
    body = raw[end:]
    vbytes = vcount * 24
    verts = np.frombuffer(body[:vbytes], dtype="<f4").reshape(vcount, 6)
    rest = body[vbytes:]
    pos = verts[:, :3]
    u = np.clip(
        (pos[:, 0] - pos[:, 0].min()) / max(1e-6, pos[:, 0].max() - pos[:, 0].min()),
        0.0,
        1.0,
    )
    v = np.clip(
        (pos[:, 2] - pos[:, 2].min()) / max(1e-6, pos[:, 2].max() - pos[:, 2].min()),
        0.0,
        1.0,
    )
    out_verts = np.column_stack([verts, u.astype("<f4"), v.astype("<f4")]).astype("<f4")
    new_header = header.replace(
        "property float nz\n",
        "property float nz\nproperty float s\nproperty float t\n",
    )
    path.write_bytes(new_header.encode("ascii") + out_verts.tobytes() + rest)


def height_to_normal(
    h: np.ndarray, strength: float, wrap_x: bool = True, wrap_y: bool = False
) -> np.ndarray:
    if wrap_x:
        dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    else:
        dx = np.gradient(h, axis=1)
    if wrap_y:
        dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5
    else:
        dy = np.gradient(h, axis=0)
    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack(
        [nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1
    )
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def lin_to_srgb(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    s = np.where(
        c <= 0.0031308,
        c * 12.92,
        1.055 * np.power(np.maximum(c, 1e-8), 1.0 / 2.4) - 0.055,
    )
    return np.clip(s * 255.0, 0, 255).astype(np.uint8)


def srgb_to_lin(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))


def make_travertine_maps() -> None:
    img = (
        np.asarray(
            Image.open(CAUSTICS / "travertine.png").convert("RGB"), dtype=np.float32
        )
        / 255.0
    )
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    nor = height_to_normal(luma, strength=2.6, wrap_x=True, wrap_y=True)
    rough = np.clip(0.20 + 0.42 * np.clip((0.78 - luma) / 0.45, 0.0, 1.0), 0.18, 0.62)
    Image.fromarray(nor).save(CAUSTICS / "travertine_nor.png")
    Image.fromarray((rough * 255.0).astype(np.uint8)).save(
        CAUSTICS / "travertine_rough.png"
    )


def make_satin_walnut_maps() -> None:
    diff_srgb = (
        np.asarray(
            Image.open(OPTICS / "dark_wooden_planks_diff_1k.jpg").convert("RGB"),
            dtype=np.float32,
        )
        / 255.0
    )
    diff_lin = srgb_to_lin(diff_srgb)
    walnut = np.power(np.clip(diff_lin, 0.0, 1.0), 1.38) * np.array(
        [0.62, 0.50, 0.39], dtype=np.float32
    )
    Image.fromarray(lin_to_srgb(walnut)).save(OPTICS / "walnut_satin_diff.png")
    raw_rough = (
        np.asarray(
            Image.open(OPTICS / "dark_wooden_planks_rough_1k.jpg").convert("L"),
            dtype=np.float32,
        )
        / 255.0
    )
    satin = np.clip(0.14 + 0.48 * np.power(raw_rough, 1.5), 0.14, 0.76)
    Image.fromarray((satin * 255.0).astype(np.uint8)).save(
        OPTICS / "walnut_satin_rough.png"
    )


if __name__ == "__main__":
    add_leaf_uvs(OPTICS / "leaf.ply")
    gen_mandarins.main()
    make_travertine_maps()
    make_satin_walnut_maps()
    print(
        "Generated refined citrus peel, waxy leaf, travertine, and satin walnut PBR maps."
    )
