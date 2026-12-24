# Lucent Declarative Scene Format (JSONC)

Lucent uses a clean JSONC format (standard JSON plus `//` comments, `/* */` block comments, and trailing commas). All file paths resolve relative to the scene file's directory (and fall back to the repository root if not found relative to the scene).

## Top-Level Schema

```jsonc
{
  "render": {
    "width": 800, "height": 600, "spp": 64, "max_depth": 8,
    "integrator": "adaptive",
    "sampler": "halton",        // independent | halton | stratified | sobol
    "firefly_clamp": 0.0,
    "mlt_chains": 64, "mlt_bootstrap": 10000, "mlt_large_step_prob": 0.3,
    "adaptive_threshold": 0.0,  // per-pixel refinement target (0 = disabled; e.g. 0.03-0.05)
    "adaptive_min_spp": 32, "adaptive_check_interval": 16
  },
  "postprocess": {
    "denoise": false, "denoise_blend": 1.0,
    "denoise_split_aovs": true, "denoise_demodulate": false, "denoise_firefly_guard": true,
    "denoise_specular_blend": 1.0, "denoise_caustic_blend": 1.0, "denoise_subsurface_blend": 1.0,
    "denoise_rse_adaptive": false,
    "max_memory_mb": 0, "input_scale": 0.0,
    "tonemap": "aces", "exposure": 0.0,
    "bloom": false, "bloom_threshold": 1.0, "bloom_intensity": 0.15
  },
  "camera": { ... },
  "textures": { "brick_col": { ... } },
  "materials": { "wall": { ... } },
  "media": { "fog": { ... } },
  "global_medium": "fog",       // optional unbounded scene-wide medium name
  "environment": { "type": "physical_sky", "sun_direction": [0.5, 0.35, 0.75], "turbidity": 2.5 }, // envmap | physical_sky | constant
  "lights": [ ... ],            // point / directional lights
  "objects": [ ... ]            // scene instances (mesh / sphere / rectangle / sdf / hair)
}
```

## Samplers

`halton` remains the default. Select `"sampler": "sobol"` or pass `--sampler sobol` for progressive, independently scrambled 2-D projections on CPU and Metal. The eye tracer reserves four camera pairs and four pairs per bounce for 15 bounces. Longer paths and variable-length visibility, tracking and subsurface work use PCG. Powers of two give exact dyadic stratification within each pair, not across the whole path.

The first eight scalar dimensions use a fixed 64×64 high-pass digital mask. `--no-sobol-blue-noise` switches to hashed pixel shifts for comparison. The mask changes spatial correlation, not per-pixel marginals.

Single-epoch Sobol is reproducible with `--seed` by default. A single seed gives uniform scalar marginals on the 24-bit grid, not a product law across the whole path. For two adaptive epochs, the host instead draws independent pages of scramble keys, shifts and PCG seeds.

To replay the eye samples across CPU and Metal, keep a `SobolPages::fresh()` result alive and set `RenderConfig::sobol_pages` to its address for each render. A uniform render then uses the base page. The pages randomize all QMC dimensions independently; the PCG tail remains pseudorandom.

## Denoising

Set `postprocess.denoise` to `true` or pass `--denoise` to enable OpenImageDenoise (OIDN). `denoise_blend` (`--denoise-blend`) sets the base filter strength in `[0, 1]`. Zero bypasses denoising entirely. With `--no-denoise-split`, `denoise_split_aovs: false`, or an incomplete set of light passes, OIDN filters the combined beauty image instead.

The `adaptive` path tracer records two pairs of albedo and normal guides. First-hit guides describe the surface visible to the camera. The other pair follows specular chains to the first non-specular surface, falling back to the first hit if the chain escapes or terminates. Micrograin albedo blends the grain and substrate by viewing transmittance. The `albedo` and `normals` diagnostic integrators still show the primary surface.

The seven raw light passes sum to beauty. Split denoising treats them as follows:

| Pass | Filtering |
| --- | --- |
| Diffuse | Demodulate by albedo, guard against isolated fireflies, filter and remodulate. |
| Caustic | Use the same albedo demodulation but filter color alone, without surface guides or guarding. Includes manifold light, specular light hits after diffuse scattering and the normalized nested BDPT/MMLT residual. |
| Transmission | For a diffuse receiver behind one to four consecutive transmissive hits, follow smooth glass to the receiver; frosted glass stops the guide at the interface. |
| Specular | Use first-hit guides for reflections (including brushed metals, metallic principled surfaces and frosted glass) and long glass chains. |
| Subsurface | Filter random-walk subsurface scattering as color alone, without surface guides, firefly guarding or demodulation. Dielectric coat reflections stay in Specular; subsurface objects seen through smooth glass go to Transmission. |
| Volume | Filter medium emission and scattering as color alone, without surface guides or demodulation. |
| Emission | Keep directly visible surface emitters and sky unfiltered. |

The primary hit contributes to the demodulation weight only for diffuse, fabric or principled materials (principled requires `metallic <= 0.5`). Mixed normals fade that weight in as the length of the mean normal rises from `0.65` to `0.92`. Variation in first-hit albedo fades it out as luminance standard deviation rises from `0.08` to `0.25`, even on a flat surface. Both diffuse and caustic passes divide by the interpolation from white to albedo (minimum `0.01` per channel) and multiply by the same value after filtering. Use `--no-denoise-demodulate` to disable both.

`denoise_specular_blend` (`--denoise-specular-blend`, default `1.0`), `denoise_caustic_blend` (`--denoise-caustic-blend`, default `1.0`) and `denoise_subsurface_blend` (`--denoise-subsurface-blend`, default `1.0`) multiply the base strength for their respective passes. All accept `[0, 1]`.

With `denoise_rse_adaptive` enabled (default `false`), relative standard error (RSE) sets a smooth per-pixel filter multiplier. Specular and caustic weights ramp from zero at 3% RSE to full strength at 25%; diffuse, transmission, subsurface and volume ramp from 0.8% to 6%. RSE uses per-pixel eye luminance with the epoch exposure weights; global splats do not contribute to the variance estimate. Missing, negative or nonfinite RSE leaves the configured weight unchanged, as does `--no-denoise-rse-adaptive`.

- `--no-denoise-firefly-guard` disables `denoise_firefly_guard`, independently of the render-time `firefly_clamp`.
- `max_memory_mb` (`--max-memory-mb`) is a non-negative integer OIDN memory budget in MB; `0` uses the library default. `input_scale` (`--input-scale`) is a non-negative HDR scale; `0` follows the configured exposure (clamped to ±12 EV) and leaves OIDN on automatic scaling at 0 EV.

`--save-aovs <prefix>` writes raw `<prefix>_albedo.exr` and `<prefix>_normal.exr` before postprocessing. With split output it also writes `_first_albedo.exr`, `_first_normal.exr`, `_diffuse.exr`, `_caustic.exr`, `_transmission.exr`, `_specular.exr`, `_subsurface.exr`, `_volume.exr`, `_emission.exr` and, when available, `_rse.exr` (RSE in the red channel), all with the same prefix.

## Integrators

Set `render.integrator` in JSONC or override it with `--integrator <name>`. The only accepted names are:

- `adaptive` (default): unified MIS path tracing on CPU and Metal. A global medium or an instance medium interface enables volume tracking. Metal always uses wavefront execution and specializes its shaders for the scene. The render banner lists active features such as media, thin-glass shadows, specular manifold sampling (SMS), facet beams and local lights. The engine does not switch to `hybrid` for specular scenes.
- `bdpt`, `lighttracer`, `mmlt`: bidirectional path tracing, light tracing or [spectral MMLT](#mmlt), respectively.
- `hybrid`: explicitly [split paths between BDPT and MMLT](#hybrid).
- `normals`, `albedo`, `depth`, `bvh`: diagnostic views. The CLI uses the CPU for `bvh`.

### One fork per camera sample

Unclamped, eye-only `adaptive` transport can trace two continuations from one vertex. A smooth, non-dispersive camera hit splits into reflection and transmission if each Fresnel probability is at least 4%. The first `wave_optics` hit with both ballistic and haze lobes can instead sample one direction from each. In scenes with both materials, alternate sample indices reserve the fork for a film behind clear glass. No continuation can split again.

The prefix, including direct lighting, is counted once. The two weighted continuations share one film sample and one luminance observation; they can reach different lighting passes. The extra rays cost time even when both branches see similar radiance. Programmatic callers can disable the estimator with `RenderConfig::primary_splitting = false`.

### Nested bidirectional transport

For `adaptive` at 8 SPP or more, the renderer can reserve a quarter of the sample budget for two global passes: independent BDPT and soft-target MMLT. The banner lists `nested-bdpt` and `soft-mmlt` only when both run. Use `--no-unified-bdpt` for an eye-only comparison.

The pilot runs only for static, opaque, RGB pinhole scenes with a supported specular or glossy surface and area or ordinary environment lights. Media, spectral transport, SMS, thin glass, facet beams, SSS, delta lights, physical sky and firefly clamping bypass it. A negligible pilot estimate also keeps the entire budget on the eye pass. The pilot neither contributes to the image nor seeds production chains.

For each path through depth 16, the largest interior gloss sets the bidirectional share. It falls smoothly as roughness increases from 0.005 to 0.25. Direct camera hits, diffuse-only paths and longer paths stay entirely on the eye pass. Within the transferred share, the two global passes use complementary weights on each BDPT strategy. They are added **after** the eye epochs have been averaged. Only eye samples contribute to albedo, normal and per-pixel sample counts.

### Per-pixel adaptive sampling

In `adaptive` mode, `adaptive_threshold` defaults to `0`: every pixel receives the full eye budget (`spp` minus any nested allocation). A positive threshold enables two sampling epochs on CPU and Metal. It does not control volume tracking or the hybrid split. For example, to cap each pixel at 128 samples and target a relative error of 0.03:

```bash
./build/lucent scenes/hero_autumn_table.json --backend metal --integrator adaptive --spp 128 --adaptive-threshold 0.03 -o renders/autumn.png
```

The uniform base epoch takes `adaptive_min_spp` samples (`--adaptive-min-spp`, default 32, minimum 4), rounded up to a multiple of `adaptive_check_interval` (`--adaptive-interval`, default 16, minimum 1). If that reaches the SPP cap, sampling stays uniform. Otherwise, let `B` be the aligned base count and `C` the remaining budget. Before rendering, the scheduler fixes a fresh-sample floor `F = min(8, C)` and gives the base mean share `B / (B + sqrt(F × C))`. The refinement mean receives the rest, using a fresh seed and a restarted sequence. Programmatic callers can set `RenderConfig::adaptive_floor_spp` before sampling (clamped to `[1, C]`); setting it to `C` spends the full budget.

Only the completed base determines the refinement counts. Each pixel requests `F` when `T = 1.96² × variance / (adaptive_threshold × max(mean, 0.05))²` is at most `B`, otherwise `ceil(T)` clamped to `[F, C]`. With split AOVs, both `T` and the allocation score are multiplied by `1 + 3h`, where `h` is the summed base luminance of the specular, caustic and transmission passes divided by `max(0.0001, base beauty luminance)` and clamped to `[0, 1]`.

Within each 8×8 tile, the first pilot ray tags pixels by material, coarse geometric normal and depth. With guides, partially covered pixels form separate groups. Each group keeps its total requested count, but assigns samples by marginal variance reduction using 25% local and 75% group-mean variance. This is a work heuristic, not a confidence guarantee: unrelated pixels sharing a tag can dilute an isolated signal. No radiance, film weights or RSE moments are pooled across pixels. The CLI reports realized average SPP and savings.

For scenes with local light selection and two eye epochs, the base pass also records how much direct light reaches each region, including blocked draws. CPU and Metal freeze these statistics before refinement. The sampler can then favor visible lights, but each light category keeps at least half its original selection probability. A sharp shadow edge inside a region can still increase noise. Only sampling probabilities are shared; every new shadow ray tests visibility again.

### Hybrid

`hybrid` uses spectral MMLT for paths with at least two specular-like interior vertices and Halton BDPT for all other paths. Delta scattering counts, as do rough dielectrics and iridescent surfaces at roughness ≤ 0.08 and rough conductors at roughness ≤ 0.05. Medium scattering events and the camera and light endpoints never count. Every BDPT strategy for the same path therefore assigns it to the same class.

Hybrid ignores `firefly_clamp`. It keeps all paths in Halton BDPT if the scene cannot produce hard paths, the requested depth exceeds the 16-depth [MMLT](#mmlt) domain, or an independent planning pilot finds no hard paths. Otherwise, for pilot energy estimates `H` (hard) and `S` (smooth), MMLT gets the following fraction of the SPP budget before rounding:

`clamp(2.5 × H / max(1e-12, S + 2.5 × H), 0.45, 0.75)`

The 2.5 multiplier gives more samples to multi-specular paths. It changes the budget, not the brightness: the renderer adds both passes without weighting them by their sample counts. Each active pass gets at least one sample per pixel, even at `spp: 1`. The CLI reports both budgets.

The pilot fixes ownership before either pass runs. In a split render BDPT only estimates smooth paths. A fresh hard bootstrap that misses every path at a depth contributes zero there; it never triggers a second BDPT estimate.

## MMLT

Set `render.integrator` or `--integrator` to `mmlt` on CPU or Metal. An independent pilot of up to 8192 draws per depth allocates `width × height × spp` mutations. Each eligible depth gets at least one mutation, even when the pilot misses it or the budget is smaller than the number of depths. Each mutation samples one BDPT strategy with the same wavelength on both subpaths. MMLT ignores `firefly_clamp` so rare bright paths retain their energy.

- `mlt_bootstrap`: positive integer, production samples per depth. Only this pool seeds that depth’s chains and estimates its brightness. Increase it to reduce the chance of missing a rare caustic. Metal raises the default `10000` to `65536` for images with at least `65536` pixels.
- `mlt_chains`: positive integer, chains per active depth, capped by that depth’s mutation budget. Metal uses at least `16384` chains for depths with at least `65536` mutations.
- `mlt_large_step_prob`: probability in `[0, 1]` of proposing a new independent path rather than perturbing the current sample.

## Camera
- `type`: `"perspective"` | `"thinlens"` | `"realistic"`
- `width`, `height` (optional override of `render.width/height`)
- `eye`: `[x, y, z]`, `target`: `[x, y, z]`, `up`: `[0, 1, 0]`
- `fov`: vertical field of view in degrees (default `45.0`)
- `shutter`: `[open, close]` (default `[0.0, 1.0]`)
- ThinLens (`N.1`, `N.2`): `aperture_radius` (default `0.0`), `focus_distance` (default distance `eye -> target`), `bokeh_texture` (optional texture name or file path for custom bokeh shape)
- RealisticLens (`N.3` & Modern Patent Optics): `sensor_width` (mm, default `36.0`), `focus_distance`, `aperture_radius`, `f_number` (stop down iris), `aperture_blades` (polygonal diaphragm), `spectral_lens` (bool, hero-wavelength Cauchy dispersion), `ghost_intensity` (AR-coated two-reflection inter-element ghosting), `preset` (`"nikkor_z_58_noct"` | `"nikkor_z_50_f12"` | `"nikkor_z_85_f12"` | `"canon_rf_50_f12"` | `"double_gauss"`), `lens_file` (PhotonsToPhotos Optical Bench TSV file), or explicit `lens_elements`.

## Textures (`textures: { "<name>": { ... } }`)
- `constant`: `{ "type": "constant", "value": [r, g, b] }`
- `checkerboard`: `{ "type": "checkerboard", "color0": [...], "color1": [...], "scale": [u, v] }`
- `image`: `{ "type": "image", "file": "...", "border": "repeat"|"clamp"|"zero", "linear": false, "scale": [1, 1] }`
- `normal`: `{ "type": "normal", "file": "...", "border": "repeat", "scale": [1, 1] }` (always loaded linear)
- `noise3d`: `{ "type": "noise3d", "color0": [...], "color1": [...], "scale": 4.0, "octaves": 4 }`

## Materials (`materials: { "<name>": { ... } }`)
- `diffuse`: **EON** Energy-Preserving Oren-Nayar rough diffuse (JCGT 2025; `roughness: 0.0` reduces to exact Lambertian): `albedo` (color or texture name), optional `roughness` (float or texture name, default `0.0`), `emission`, `alpha` (texture name)
- `conductor`: `albedo` (or `eta`, `k` RGB)
- `dielectric`: `ior` (default `1.5`), `abbe_vd` (optional Abbe number for Cauchy spectral dispersion), `albedo` (tint)
- `rough_conductor`: `albedo` (or `eta`, `k`), `roughness` (float or texture name), `anisotropy`
- `rough_dielectric`: `ior`, `abbe_vd` (optional), `roughness`, `albedo`
- `subsurface`: Random-Walk SSS with GGX dielectric boundary (`albedo`, `mfp` RGB mean free path, `ior`, `roughness`, `g` internal HG asymmetry)
- `principled`: `albedo`, `roughness`, `metallic`, `specular` (default `0.5`), `emission`, `alpha`
- `iridescent`: `film_thickness_nm` (e.g. `420.0`), `film_ior` (e.g. `1.38`), `ior` (substrate IOR), `eta`, `k`, `metallic` (0=dielectric soap bubble, 1=coated metal), `roughness`, `albedo`
- `hair`: `albedo` (or `eumelanin`/`pheomelanin`), `beta_m` (longitudinal roughness, default `0.25`), `beta_n` (azimuthal roughness, default `0.3`), `alpha_deg` (cuticle tilt degrees, default `2.0`), `ior` (default `1.55`)
- `micrograin`: Porous / dust / rust micrograin surface (SIGGRAPH 2023/2024): grain `albedo`, `coverage` (`0..1`, default `0.55`), `roughness`, `metallic`, `grain_ior` (default `1.5`), `grain_aspect` (`0.25..2.5`, height/width ratio controlling grazing buildup), plus substrate `substrate_albedo`, `substrate_roughness`, `substrate_metallic`, `substrate_ior`
- `wave_optics`: Wave-optics correlated-scatterer diffraction BSDF (EGSR 2025, Airy × Percus-Yevick): `albedo`, `transmission` (`0..1`, default `0.85`), `ior` (default `1.5`), `particle_radius_um` (`0.5..50`, droplet/grain radius in µm), `packing_fraction` (`0.01..0.55`, spatial correlation strength), `polydispersity` (`0..0.35`, size variance), `haze` (`0..1`, diffracted vs specular fraction), `roughness`
  - Optional `film_ior` and `film_thickness_nm` (both default `0`): positive values enable a lossless dielectric coating on the specular lobe only. For example, `1.38` and `360` give a MgF₂-like coating. Reflection uses the Airy reflectance `R`; transmission uses `transmission × (1 − R)` and the remainder is absorbed. The uncoated model reflects all non-transmitted specular power. `abbe_vd` optionally disperses the coated substrate in spectral mode.
- `fabric`: woven cloth (Estevez & Kulla Charlie microfiber sheen + warp/weft yarn specular + thin-sheet translucency): `albedo` (color or texture name; constant RGB clamped `0..1`, default `[1, 1, 1]`), `roughness` (float or texture name; scalar clamped `0..1`, default `0.75`), `sheen_color` (RGB `0..1`, default `[1, 1, 1]`), `sheen_weight` (`0..1`, default `0.35`), `sheen_roughness` (`0.04..1`, default `0.45`), `translucency` (`0..0.8`, default `0`), `yarn_specular` (`0..0.35`, default `0`), `yarn_roughness` (`0.06..0.95`, default `0.38`), `warp_fraction` (`0..1`, default `0.5`), `yarn_aniso` (`0..0.95`, default `0.65`). Nonzero `yarn_specular` enables yarn tangent-frame work; out-of-range scalar and RGB values are clamped.
- `emissive`: `emission` (color or texture name)
- `none` / `medium_boundary`: invisible medium boundary (no surface scattering)

## Participating Media (`media: { "<name>": { ... } }`)
- `homogeneous`: `sigma_a` (RGB), `sigma_s` (RGB), `emission` (RGB), `g` (Henyey-Greenstein asymmetry in `[-0.99, 0.99]`)
- `heterogeneous_cloud`: procedural 3D fBm cloud grid (`resolution`: `[nx, ny, nz]`, `macro_resolution`: `[mx, my, mz]`, `bounds_min`, `bounds_max`, `density_scale`, `sigma_a`, `sigma_s`, `g`, `droplet_diameter_um` for SIGGRAPH 2023 HG+Draine Mie phase, `seed`)
- `procedural_cloudscape`: analytic infinite-resolution multi-genus cloudscape (`cloud_genus`: `"cumulus"` | `"anvil"` | `"panorama"` | `"lenticularis"` or `0..3`, `coverage`, `wind_shear`, `noise_scale`, `noise_threshold`, `droplet_diameter_um`, `macro_resolution`, `bounds_min`, `bounds_max`, `sigma_a`, `sigma_s`, `seed`)
- `heterogeneous_fire`: procedural 3D fire/plume density + temperature grid with Planck blackbody emission (`resolution`, `macro_resolution`, `bounds_min`, `bounds_max`, `density_scale`, `temperature_scale`, `sigma_a`, `sigma_s`, `g`, `seed`)

### Volumetric transport

On CPU and Metal, `adaptive`, `bdpt`, `lighttracer`, `mmlt`, and `hybrid` support **homogeneous and heterogeneous** absorption/scattering (3D DDA local-majorant delta/ratio tracking, HG and HG+Draine Mie phase functions) as well as **volumetric blackbody emission** (`heterogeneous_fire`). Use `sigma_a` for absorption, `sigma_s` for scattering, and `g` (or `droplet_diameter_um`) for scattering direction.

- **Scene-wide fog:** set `global_medium` to a name from `media`.
- **Bounded fog:** assign a `medium_boundary` material to a closed object and set the object’s `interior_medium`. Crossing the invisible boundary changes the medium without adding a scattering vertex.
- **Liquids:** on a closed dielectric object, name the `interior_medium` and, for nested volumes, the surrounding `exterior_medium`. Transmission changes the medium; reflection does not. An unspecified exterior returns to the global medium or vacuum.

A connection through fog loses light according to the RGB extinction (`sigma_a + sigma_s`) and distance in each medium. A refracting surface still blocks a straight connection: the sampled path must account for the refraction.

## Lights (`lights: [ ... ]`)
- `point`: `{ "type": "point", "position": [x, y, z], "power": [r, g, b] }`
- `directional`: `{ "type": "directional", "direction": [x, y, z], "radiance": [r, g, b] }` (direction points *toward* the light)
- Area lights are authored directly as objects with an emissive material (`emission` > 0) or `"emission": [r, g, b]` on the object!

## Objects (`objects: [ ... ]`)
Each object creates one (or more, via `instances` array) `GpuInstance`:
- `type`: `"mesh"` | `"sphere"` | `"rectangle"` | `"cube"` | `"sdf"` | `"hair"`
  - `mesh`: `file` (`.ply` or `.obj`)
  - `sphere`: unit sphere centered at origin with radius 1 (scaled by transform, or optional `radius`, `center`)
  - `rectangle`: `[-1, 1] x [-1, 1]` quad in `z = 0` plane with normal `+Z` (transformed by `transform`)
  - `cube`: unit cube `[-0.5, 0.5]^3` (generated mesh)
  - `sdf`: `bounds_min`, `bounds_max`, `max_steps` (default `128`), `nodes`: post-order array or nested `tree` of SDF ops (`sphere`, `box`, `torus`, `mandelbulb`, `plane`, `union`, `smooth_union`, `subtract`, `intersect`)
  - `hair`: `curves`: array of `{ "p": [[x0,y0,z0], ..., [x3,y3,z3]], "r0": 0.01, "r1": 0.002 }` OR `"generator": "fur_sphere"` / `"fur_patch"` with `count`, `length`, `radius`, `seed`
- `material`: material name
- `emission`: optional `[r, g, b]` override (auto-registers an Area Light!)
- `normal_map`: optional normal texture name, `normal_strength` (default `1.0`)
- `alpha_map`: optional alpha texture name
- `interior_medium`, `exterior_medium`: optional medium names
- `transform`: `{ "translate": [x,y,z], "rotate_deg": [rx,ry,rz], "scale": [sx,sy,sz] | s }`
- `transform_end`: optional end-of-shutter TRS for **Motion Blur (Feature J)**
- `instances`: optional array of transforms (for instancing thousands of objects sharing one BLAS, Feature T!)
- `thin_glass` (alias `shadow_transparent`): optional boolean; treats the instance as an architectural thin-glass pane for transparent shadows with exact MIS in `adaptive`. Planar dielectric slabs are tagged automatically, but continuous `wave_optics` surfaces are not. Curved refractive dielectrics use Specular Manifold Sampling.
