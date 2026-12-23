# Lucent

A **Modern C++23** physically based renderer with **CPU**, **Apple Metal 3.1**, and **NVIDIA CUDA** wavefront GPU backends — engineered for unbiased light transport across extreme specular, dispersive, caustic, volumetric, and real-lens optical regimes.

> Strictly non-neural light transport: every estimator is grounded in geometric optics, differential geometry, quasi-Monte Carlo sampling, and GPU-coherent wavefront data structures (optional Intel OpenImageDenoise is used strictly as a split-AOV post-process filter).

## Gallery

All showcase frames below were rendered at **4K (`3840×2400` / `3840×2160`) @ 512 SPP** with Hash-Owen Sobol sampling, unified adaptive wavefront transport, and split-AOV OIDN denoising.

### Chiaroscuro Autumn Table — AgX & ACES + 1:1 Anisotropic Brushed-Steel Detail
Realistic 85 mm f/1.2 patent lens (`nikkor_z_85_f12` at f/3.0), Pinot glass caustics, heterogeneous blackbody candle flame, random-walk subsurface beeswax, anisotropic brushed-steel blade, woven linen fabric, and physical sky.

| AgX Tone Mapping | ACES Tone Mapping |
| :---: | :---: |
| ![Autumn Table AgX](gallery/autumn_table_agx.jpg) | ![Autumn Table ACES](gallery/autumn_table.jpg) |

![1:1 4K Anisotropic Brushed-Steel Blade Detail](gallery/autumn_blade_1to1.jpg)

### Gemologist Atelier & Morning Conservatory
- **Left**: Hero-Wavelength Spectral Transport (HWSS) + facet-beam / SMS dispersion through a brilliant-cut diamond, ruby, emerald, knurled brass loupe, and whiskey tumbler.
- **Right**: 7 thin glass panes, EGSR 2025 wave-optics condensation cloche, 850 sub-millimeter refractive droplets, and multi-scale foliage.

| Gemologist Atelier (4K 512 SPP) | Morning Conservatory (4K 512 SPP) |
| :---: | :---: |
| ![Gemologist Atelier](gallery/gemologist_atelier.jpg) | ![Morning Conservatory](gallery/morning_conservatory.jpg) |

### Underwater Caustics Pool & Physical Cumulonimbus Cloudscape
- **Left**: Unbiased refractive & SDS water-surface caustics over submerged tiles.
- **Right**: SIGGRAPH 2023 HG+Draine Mie cloud phase + 3D DDA local majorant traversal + Physical Rayleigh/Mie sky (renders out-of-the-box with zero external assets).

| Caustics Pool (2880×2160 512 SPP) | Physical Cloudscape (4K 512 SPP) |
| :---: | :---: |
| ![Caustics Pool](gallery/caustics_pool.jpg) | ![Cloudscape](gallery/cloudscape.jpg) |

## Key Features

- **Tri-Backend Architecture (`CPU` / `Apple Metal 3.1` / `NVIDIA CUDA`)**: A single 16-byte-aligned POD header (`include/lucent/scene/gpu_types.h`) and flat SoA `CompiledScene` drive all three backends with zero virtual dispatch in raytracing hot loops.
- **GPU Wavefront Path Tracing**: Material-specialized shading queues, offline `.metallib` precompilation + `MTLBinaryArchive` disk caching on Apple Silicon, packed BVH2 wavefront kernels on NVIDIA CUDA, and responsive GPU pacing (`LUCENT_METAL_TARGET_MS`).
- **Unbiased Specular & Caustic Transport**: Specular Manifold Sampling (SMS) with Bernoulli MIS, facet beams for polygonal gems, thin-glass shadow transmission, nested & explicit Bidirectional Path Tracing (BDPT), Light Tracing, and Multiplexed Metropolis Light Transport (MMLT).
- **Continuous Spectral Dispersion (HWSS)**: Hero-Wavelength Spectral Sampling with Cauchy Abbe $V_d$ glass dispersion, chromatic-invariant collapsed Russian Roulette, and analytic CIE 1931 color matching.
- **Low-Discrepancy & Adaptive Sampling**: Hash-Owen Sobol `(0,2)` sequence with screen-space blue-noise scrambling, 2-epoch minimax adaptive sampling with 8×8 shrinkage pilot allocation, one-fork R/T splitting, and visibility-guided local light selection.
- **Participating Media & Physical Sky**: SIGGRAPH 2023 Jendersie & d'Eon HG+Draine cloud phase function, 3D DDA local-majorant empty-space skipping, analytic multi-genus cloudscapes, heterogeneous blackbody fire, and Physical Rayleigh+Mie sky.
- **Modern Material & Geometry Suite**: EON energy-preserving Oren-Nayar diffuse, anisotropic GGX conductors & dielectrics, Principled BSDF, Micrograin (SIGGRAPH 2023/2024), Wave-Optics diffraction corona (EGSR 2025), Fabric sheen, Iridescent thin-film, Random-Walk Subsurface Scattering, Marschner Hair, CSG/Mandelbulb SDFs, and cubic Bézier hair curves.
- **Patent Multi-Element Optical Lenses**: Real aspheric lens prescriptions (`nikkor_z_58_noct`, `nikkor_z_50_f12`, `nikkor_z_85_f12`, `canon_rf_50_f12`) traced with Newton-Raphson surface intersection, polygonal iris bokeh, variable f-number, dispersion, AR coating ghosting, and elliptical exit pupil sampling.
- **Split-AOV Post-Processing**: Six additive light-path passes (`diffuse`, `transmission`, `specular`, `caustic`, `volume`, `emission`) denoised independently with targeted auxiliary guides in OpenImageDenoise (Metal / CUDA / CPU), followed by Bloom, Vignette, Chromatic Aberration, and ACES / AgX / Reinhard / Uncharted2 tonemapping.

## Quick Start

### Prerequisites
- C++23 compiler (Apple Clang / Clang 17+ / GCC 13+), CMake 3.24+, Ninja, `fmt`
- Optional: **Catch2 v3** (for tests), **Intel OpenImageDenoise 2.x** (Metal / CUDA / CPU denoising), **CUDA Toolkit 12+** (Linux NVIDIA GPUs), `just`

### Build & Verify (macOS Apple Silicon / Linux)

```bash
# Configure and build Release (auto-detects Apple Metal / NVIDIA CUDA / OIDN)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Inspect detected GPU backends and OIDN availability
./build/lucent --info

# Run the Catch2 test suite (physics, conservation, transport, GPU parity)
./build/lucent_tests
```

Or with [`just`](https://github.com/casey/just):

```bash
just verify          # Release build + full Catch2 suite
just metal-test      # Metal GPU tests with MTL_DEBUG_LAYER=1
just metal-smoke     # Self-contained scene shader validation smoke suite
```

### Render Out-of-the-Box Scenes (Zero External Assets)

Several benchmark and flagship scenes are completely self-contained and render immediately after building:

```bash
# Flagship physical cloudscape (HG+Draine Mie + 3D DDA + Physical Sky)
./build/lucent scenes/hero_cloudscape_v2.json -o renders/cloudscape.png --spp 128 --sampler sobol --denoise

# EGSR 2025 Wave-Optics diffraction corona
./build/lucent scenes/hero_wave_optics_corona.json -o renders/corona.png --spp 128 --sampler sobol --denoise

# Refractive caustics & heterogeneous fire
./build/lucent scenes/caustics_bdpt.json -o renders/caustics.png --spp 128 --denoise
./build/lucent scenes/volumetric_fog_fire.json -o renders/fire.png --spp 128 --denoise
```

### Procedural Hero Scenes & Google Colab CUDA

- Procedural asset generators for the large multi-mesh hero scenes (`hero_autumn_table`, `hero_gemologist_atelier`, `hero_morning_conservatory`, `hero_caustics_pool`) live in `scripts/gen_*.py`.
- For cloud NVIDIA GPU rendering (e.g. Colab L4 / A100 with CUDA OIDN), see [`notebooks/lucent_colab_cuda.ipynb`](notebooks/lucent_colab_cuda.ipynb).

### Common CLI Options

```bash
./build/lucent <scene.json> -o out.png \
  --backend <auto|metal|cuda|cpu> \
  --integrator <adaptive|bdpt|lighttracer|mmlt|hybrid> \
  --sampler <sobol|halton|stratified|independent> \
  --width 1920 --height 1200 --spp 256 \
  --denoise --tonemap <aces|agx|reinhard|uncharted2|none> \
  --save-exr out_linear.exr
```

See [`docs/scene-format.md`](docs/scene-format.md), [`docs/features.md`](docs/features.md), and [`ARCHITECTURE.md`](ARCHITECTURE.md) for schema details and architecture documentation.

## License & Third-Party Notices

Lucent is released under the [MIT License](LICENSE).

Vendored third-party libraries retain their respective licenses:
- `deps/stb` (`stb_image.h`, `stb_image_write.h`) — Public Domain / MIT
- `deps/miniz` — MIT License
- `deps/tinyexr` — 3-Clause BSD License
- Optical prescriptions in `assets/lenses/` are derived from publicly disclosed patent filings.
