# Lucent Feature & Backend Capability Matrix

Overview of light transport, materials, optics, geometry, and post-processing support across the **CPU**, **Apple Metal 3.1**, and **NVIDIA CUDA** backends.

| Capability | CPU | Apple Metal | NVIDIA CUDA | Primary Implementation |
| :--- | :---: | :---: | :---: | :--- |
| **Core Path Tracing & Geometry** (SAH BVH2 / Hardware RT, PLY/OBJ, instancing, motion blur, normal & alpha maps) | Yes | Yes | Yes | `src/accel/bvh.cpp`, `src/metal/shaders/geometry.metalh`, `src/cuda/shaders/geometry.cuh` |
| **Unified Adaptive Wavefront PT** (2-epoch minimax adaptive sampling, 8×8 shrinkage pilot, Hash-Owen Sobol + blue-noise) | Yes | Yes | Yes | `src/scene/adaptive.cpp`, `src/core/sobol.cpp`, `src/metal/shaders/wavefront.metalh`, `src/cuda/shaders/wavefront.cuh` |
| **Specular Manifold Sampling (SMS) & Facet Beams** (unbiased refractive/SDS caustics, thin-glass shadows, Bernoulli MIS) | Yes | Yes | Yes | `src/render/mnee.hpp`, `src/metal/shaders/manifold.metalh`, `src/cuda/shaders/manifold.cuh` |
| **Hero-Wavelength Spectral Transport (HWSS)** (Cauchy Abbe $V_d$ dispersion, chromatic-invariant collapsed RR, CIE 1931) | Yes | Yes | Yes | `include/lucent/scene/hwss.h`, `src/render/bsdf.cpp`, `src/metal/shaders/bsdf.metalh`, `src/cuda/shaders/bsdf.cuh` |
| **Nested & Explicit Bidirectional Transport** (BDPT, Light Tracer, Spectral MMLT, Hybrid split) | Yes | Yes | Partial (nested/eye) | `src/render/{bdpt,pssmlt}.cpp`, `src/metal/shaders/{bdpt,mmlt}.metal` |
| **Visibility-Guided Local Light Selection** (Epoch-1 visibility lottery with reciprocal MIS replay) | Yes | Yes | Yes | `include/lucent/scene/vis_cache.h`, `src/scene/lights.cpp`, `src/metal/shaders/lights.metalh`, `src/cuda/shaders/lights.cuh` |
| **Volumetric Clouds & Participating Media** (SIGGRAPH 2023 HG+Draine cloud phase, 3D DDA local majorant, Physical Rayleigh+Mie Sky, blackbody fire, ratio/delta tracking) | Yes | Yes | Yes | `src/render/vol_pathtracer.cpp`, `src/metal/shaders/media.metalh`, `src/cuda/shaders/media.cuh` |
| **Modern BSDFs** (EON Oren-Nayar, Anisotropic GGX Conductor/Dielectric, Principled, Micrograin, Wave-Optics diffraction corona, Fabric sheen, Iridescent thin-film, Random-Walk SSS, Marschner Hair) | Yes | Yes | Yes | `src/render/bsdf.cpp`, `src/metal/shaders/bsdf.metalh`, `src/cuda/shaders/bsdf.cuh` |
| **Procedural Geometry** (CSG & Mandelbulb SDF raymarching, cubic Bézier Hair/Fur curves) | Yes | Yes (HW curves) | Yes | `src/accel/{sdf,hair_curve}.cpp`, `src/metal/shaders/geometry.metalh`, `src/cuda/shaders/geometry.cuh` |
| **Patent Multi-Element Optical Lenses** (aspheric Newton-Raphson trace, polygonal bokeh, variable f-number, dispersion, AR ghosting, elliptical exit pupils) | Yes | Yes | Yes | `src/render/camera.cpp`, `assets/lenses/*.txt`, `src/metal/shaders/camera.metalh`, `src/cuda/shaders/camera.cuh` |
| **Split-AOV Post-Processing** (6-pass OIDN Metal/CUDA/CPU with targeted guides & RSE blend, ACES / AgX / Reinhard / Uncharted2, Bloom, Vignette, CA, OpenEXR/PNG) | Yes | Yes | Yes | `src/postprocess/{oidn_denoiser,tonemap_bloom}.cpp`, `src/core/image.cpp` |
