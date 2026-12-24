# Lucent Architecture

## 1. Workspace Topology

```text
lucent/
├── include/lucent/
│   ├── core/        # Layer 0: C++23 math, color, Sobol/Halton samplers, JSONC, EXR/PNG I/O, ThreadPool
│   ├── scene/       # Layer 1: Shared CPU/Metal/CUDA POD gpu_types.h, CompiledScene, loaders, lights, media
│   ├── accel/       # Layer 2: CPU 32-byte SAH BVH2 (TLAS + shared BLAS), SDF raymarching, cubic Bezier hair
│   ├── render/      # Layer 3a: CPU BSDFs, patent optics, adaptive PT, SMS, BDPT, MMLT, hybrid
│   ├── metal/       # Layer 3b: Apple Metal 3.1 hardware raytracing + wavefront PT/BDPT/MMLT
│   ├── cuda/        # Layer 3c: NVIDIA CUDA wavefront GPU backend with packed BVH2 traversal
│   └── postprocess/ # Layer 4: Split-AOV OIDN (Metal/CUDA/CPU), ACES/AgX/Reinhard/Uncharted2, Bloom, Lens FX
├── src/             # Mirrors include/lucent/ plus src/metal/shaders/, src/cuda/shaders/, and src/cli/main.cpp
├── tests/           # Catch2 v3 unit, white-furnace conservation, convergence, and CPU-vs-Metal parity tests
├── assets/lenses/   # Public optical patent prescriptions (Nikon Z 58 Noct, Z 50/85 f/1.2, Canon RF 50 f/1.2)
├── scenes/          # Declarative JSONC showcase and benchmark scenes
├── scripts/         # Procedural geometry and PBR texture generators for hero scenes
├── notebooks/       # Google Colab NVIDIA CUDA build & render notebook
├── gallery/         # Showcase renders (1920px web previews of 4K 512 SPP renders)
└── docs/            # Scene schema and backend capability matrix
```

## 2. Dependency Layering (Strictly Acyclic DAG)

- **Layer 0** (`lucent_core`): depends only on STL, `fmt`, `miniz`, `stb`, `tinyexr`, `Threads`.
- **Layer 1** (`lucent_scene`): depends on `lucent_core`.
- **Layer 2** (`lucent_accel`): depends on `lucent_scene`.
- **Layer 3a** (`lucent_render`): depends on `lucent_accel`.
- **Layer 3b** (`lucent_metal`): depends on `lucent_scene` + Apple `Foundation`/`Metal` frameworks (peer of `lucent_render`, zero dependency on `lucent_accel` or `lucent_render`).
- **Layer 3c** (`lucent_cuda`): depends on `lucent_accel` (flat BVH2 export) and `lucent_scene`, isolating C++23 host code (`cuda_host.cpp`) from C++20 device translation units (`cuda_backend.cu`).
- **Layer 4** (`lucent_postprocess`): depends on `lucent_core` + optional `OpenImageDenoise` (Metal / CUDA / CPU).
- **CLI / Tests** (`lucent`, `lucent_tests`): links `lucent_render`, `lucent_metal`, `lucent_cuda`, `lucent_postprocess`.

## 3. Shared Data-Oriented Contracts

| Functional Requirement | Design Parameter | Primary Owner |
| :--- | :--- | :--- |
| Zero-UB C++23 math, distributions, samplers, image/JSONC I/O | Value-semantic POD math, Hash-Owen Sobol (0,2) + blue-noise mask, `std::expected` | `lucent_core` |
| Single scene IR across CPU, Metal, and CUDA | 16-byte aligned shared `gpu_types.h` + flat SoA `CompiledScene` + JSONC loader | `lucent_scene` |
| Unified `adaptive` transport (default) | `scene_has_media`, `AdaptiveEpochs`, and 8×8 shrinkage pilot allocation in `src/scene/adaptive.cpp` | `lucent_scene` |
| Reciprocal local-light selection | `scene/vis_cache.h` shares the 65,536-ticket visibility lottery and continuous MIS replay | `lucent_scene`, `lucent_render`, `lucent_metal`, `lucent_cuda` |
| Unbiased caustics & nested BDPT/MMLT | Specular Manifold Sampling (SMS), facet beams, thin-glass shadows, and `lu_nested_gate`/`lu_nested_share` partitioning | `lucent_scene`, `lucent_render`, `lucent_metal`, `lucent_cuda` |
| Chromatic-invariant spectral transport | Hero-Wavelength Spectral Sampling (HWSS) with Cauchy Abbe $V_d$ dispersion and chromatic-invariant collapsed Russian Roulette | `lucent_scene`, `lucent_render`, `lucent_metal`, `lucent_cuda` |
| Fast ray intersection | 32-byte SAH BVH2 (CPU & CUDA), Apple `MTLAccelerationStructure` (Metal), SDF sphere tracing, cubic Bézier hair | `lucent_accel`, `lucent_metal`, `lucent_cuda` |
| Apple Metal GPU execution | `pathtracer.metal` wavefront queues with fast/safe math modes, offline `.metallib` precompilation, and `MTLBinaryArchive` disk caching | `lucent_metal` |
| NVIDIA CUDA GPU execution | Wavefront megakernel stages with packed BVH2 traversal, single-stream host driver, and CUDA OIDN handoff | `lucent_cuda` |
| Split-AOV denoising & film post-processing | Seven additive light-path passes (`diffuse`, `caustic`, `transmission`, `specular`, `subsurface`, `volume`, `emission`) + luminance RSE; OIDN with penetrated/first-hit/color-only guides per pass; bloom, lens FX, ACES/AgX tonemapping | `lucent_render`, `lucent_metal`, `lucent_cuda`, `lucent_postprocess` |

## 4. Verification Posture

- Compiled with C++23 (`-Wall -Wextra -Wpedantic`), zero virtual dispatch or `shared_ptr` in raytracing hot loops, and `Result<T>` (`std::expected`) at every I/O boundary.
- Verified by Catch2 unit, white-furnace energy conservation, analytical convergence, and CPU-vs-Metal parity tests.
