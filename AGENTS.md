# AGENTS.md

Lucent is a C++23 physically based renderer with CPU (`lucent_render`), Apple Metal 3.1 (`lucent_metal`), NVIDIA CUDA (`lucent_cuda`) wavefront GPU backends, and Split-AOV OpenImageDenoise (`lucent_postprocess`).

## Progressive Disclosure Map

| Task branch | Authoritative paths | Disclosed reference |
| :--- | :--- | :--- |
| Changing library layering, CMake targets, or shared POD layouts | `CMakeLists.txt`, `include/lucent/` | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| Editing JSONC scene fields, denoising passes, or CLI/render flags | `src/scene/scene_loader.cpp`, `src/cli/main.cpp` | [`docs/scene-format.md`](docs/scene-format.md) |
| Checking or extending CPU / Metal / CUDA backend feature parity | `src/render/`, `src/metal/`, `src/cuda/` | [`docs/features.md`](docs/features.md) |
| Inspecting all docs or adding a new subsystem spec | `docs/` | [`docs/README.md`](docs/README.md) |

## Module Taxonomy & Hard Boundaries

- **Strict acyclic DAG (Layer 0 → 4)**: `lucent_core` → `lucent_scene` → `lucent_accel` → `lucent_render` / `lucent_cuda`; `lucent_metal` depends only on `lucent_scene` (never `lucent_accel`/`lucent_render`); `lucent_postprocess` depends only on `lucent_core` + optional OIDN. Put pure shared POD configs/enums in Layer 0 (`include/lucent/core/{aov_pass.h,postprocess_config.hpp,sobol.h}`) rather than mirroring fields across layers.
- **C++23 / C++20 / MSL bridge isolation**: Keep `src/cuda/cuda_backend.cu` strictly C++20-clean (bridge C++23 `CompiledScene`/`Result<T>` via `src/cuda/cuda_host.cpp` + `cuda_bridge.h`). Shared GPU PODs in `include/lucent/scene/gpu_types.h` must keep 16-byte alignment and single-owner `static_assert` checks; register any new shader-included header in `CMakeLists.txt` (`lucent_metal_shaders` `DEPENDS`).
- **Wavefront SSS AOV timing invariant**: In both `src/metal/metal_backend.mm` and `src/cuda/cuda_backend.cu`, entry NEE shadows MUST drain while `guides[slot].path` classifies the dielectric coat hit (`lu_aov_scatter`), BEFORE `wf_sss_step` switches `guides[slot].path = guides[slot].sss_path` (`lu_aov_subsurface`) and the second `drain()` resolves `Vertex::SubsurfaceExit` shadows.
- **Lockstep checklists for cross-cutting changes**:
  - **Adding/modifying a Split-AOV pass**: (1) `include/lucent/core/aov_pass.h` (`GpuAovPass`, `kSplitAovNames`), (2) `include/lucent/scene/gpu_types.h` (`GpuAovPath`, `lu_aov_scatter`/`lu_aov_pass`, `WfGuide` size assert), (3) `include/lucent/core/image.hpp` (named accessor + `hard_share` if applicable), (4) path transition sites in `src/render/pathtracer.cpp`, `src/metal/shaders/wavefront.metalh`, `src/cuda/shaders/wavefront.cuh` (loops handle accumulation, fork merge, resolve, and EXR export automatically), (5) `src/postprocess/oidn_denoiser.cpp` (`passes[]`), (6) `tests/{denoising_fixture.hpp,test_postprocess.cpp,test_transport.cpp}` & `docs/scene-format.md`.
  - **Adding a postprocess knob**: (1) `include/lucent/core/postprocess_config.hpp` (single source of truth embedded in `CompiledScene::default_postprocess`), (2) `src/scene/scene_loader.cpp`, (3) `src/cli/main.cpp` (override flag only—defaults copy in one assignment), (4) `src/postprocess/` + `tests/test_scene_accel.cpp` & `docs/scene-format.md`.
  - **Adding a material / BSDF**: (1) `GpuMaterialType` in `gpu_types.h` + `lu_aov_glossy`/`lu_continue_guide_chain`/`lu_demod_weight`, (2) `src/scene/scene_loader.cpp`, (3) CPU `src/render/bsdf.cpp`, Metal `src/metal/shaders/bsdf.metalh` + `wavefront.metalh`, CUDA `src/cuda/shaders/bsdf.cuh` + `wavefront.cuh`, (4) white-furnace + CPU/Metal parity tests.

## Verification Gates

- **Formatting**: `just format` / `just format-check` (requires `clang-format`; `ruff` for `scripts/`).
- **Targeted fast loop**: `just build Release && ./build/lucent_tests '[aov],[postprocess],[scene]'` (or any Catch2 tag).
- **Full local gate**: `just format-check && just verify && just metal-smoke` (runs all Catch2 suites plus 6 Metal API+GPU-validation smoke renders; add `just metal-cache-test` when touching shader pipelines or binary archives).
- **CUDA verification**: On non-Apple Linux hosts with NVCC (or remote NVIDIA GPU), configure with `-DLUCENT_ENABLE_CUDA=ON` and run `lucent_tests` plus a CUDA smoke render.
