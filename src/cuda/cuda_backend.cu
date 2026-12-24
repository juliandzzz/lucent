#include "shaders/wavefront.cuh"
#include "cuda_bridge.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace lucent::cuda_rt {

bool device_summary(CudaDeviceSummary& out) noexcept {
    int count = 0, current = 0;
    cudaDeviceProp props{};
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count || cudaGetDevice(&current) != cudaSuccess ||
        cudaGetDeviceProperties(&props, current) != cudaSuccess || props.warpSize != 32)
        return false;
    std::snprintf(out.name, sizeof(out.name), "%s", props.name);
    out.vram_mb = props.totalGlobalMem / (1024u * 1024u);
    out.sm_count = props.multiProcessorCount;
    out.major = props.major;
    out.minor = props.minor;
    return true;
}

namespace {

// The C++23 boundary wraps the failing operation and runtime diagnostic in std::unexpected.
bool checked(cudaError_t status, const char* operation, std::string& error) {
    if (status == cudaSuccess) return true;
    error = operation;
    error += ": ";
    error += cudaGetErrorString(status);
    return false;
}

#define CUDA_CHECK(call)                                                                                               \
    do {                                                                                                               \
        if (!checked((call), #call, error)) return false;                                                              \
    } while (false)

#if defined(LUCENT_CUDA_SYNTAX_CHECK) && !defined(__CUDACC__)
#define CUDA_INVOKE(kernel, grid, block, ...) ((void)(grid), (void)(block), (void)stream, kernel(__VA_ARGS__))
#else
#define CUDA_INVOKE(kernel, grid, block, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#endif
#define LAUNCH(kernel, grid, block, ...)                                                                               \
    do {                                                                                                               \
        CUDA_INVOKE(kernel, grid, block, __VA_ARGS__);                                                                 \
        if (!checked(cudaGetLastError(), #kernel, error)) return false;                                                \
    } while (false)

template <class T> struct DeviceBuffer {
    T* data = nullptr;
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (data) cudaFree(data);
    }
    cudaError_t allocate(size_t count) {
        if (!count) return cudaSuccess;
        if (count > SIZE_MAX / sizeof(T)) return cudaErrorMemoryAllocation;
        return cudaMalloc(&data, count * sizeof(T));
    }

    template <class U> cudaError_t upload(CudaView<U> host, const T*& target, cudaStream_t stream, size_t extra = 0) {
        static_assert(sizeof(T) == sizeof(U) && alignof(T) == alignof(U));
        if (host.size > SIZE_MAX - extra) return cudaErrorMemoryAllocation;
        cudaError_t status = allocate(host.size + extra);
        if (status != cudaSuccess) return status;
        target = data;
        if (!host.size) return cudaSuccess;
        return cudaMemcpyAsync(data, host.data, host.size * sizeof(T), cudaMemcpyHostToDevice, stream);
    }
};

struct Cloud {
    cudaArray_t array = nullptr;
    cudaSurfaceObject_t surface = 0;
    cudaTextureObject_t texture = 0;
    ~Cloud() {
        if (texture) cudaDestroyTextureObject(texture);
        if (surface) cudaDestroySurfaceObject(surface);
        if (array) cudaFreeArray(array);
    }

    bool bake(cudaStream_t stream, const GpuMedium& medium, float* majorants, float* minorants, std::string& error) {
        constexpr uint side = 128;
        const auto channel = cudaCreateChannelDesc<float>();
        CUDA_CHECK(cudaMalloc3DArray(&array, &channel, make_cudaExtent(side, side, side), cudaArraySurfaceLoadStore));
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array;
        CUDA_CHECK(cudaCreateSurfaceObject(&surface, &resource));
        cudaTextureDesc sampler{}; // Zero border, including the trilinear halo.
        sampler.normalizedCoords = 1;
        sampler.filterMode = cudaFilterModeLinear;
        sampler.readMode = cudaReadModeElementType;
        for (auto& mode : sampler.addressMode)
            mode = cudaAddressModeBorder;
        CUDA_CHECK(cudaCreateTextureObject(&texture, &resource, &sampler, nullptr));
        const uint3 dims = make_uint3(side, side, side);
        const uint3 macro = make_uint3(cloud_macro_side, cloud_macro_side, cloud_macro_side);
        const dim3 block(8, 4, 4);
        const dim3 full(side / 8, side / 4, side / 4),
            cells(cloud_macro_side / 8, cloud_macro_side / 4, cloud_macro_side / 4);
        LAUNCH(bake_cloudscape, full, block, medium, surface, dims);
        LAUNCH(tighten_cloud_macro_grid, cells, block, medium, majorants, minorants, texture, dims, macro);
        return true;
    }
};

struct DeviceScene {
    Scene scene{};
    DeviceBuffer<GpuVertex> vertices;
    DeviceBuffer<GpuTriangle> triangles;
    DeviceBuffer<GpuSdfNode> sdf_nodes;
    DeviceBuffer<GpuSdfObject> sdf_objects;
    DeviceBuffer<GpuHairCurve> hair_curves;
    DeviceBuffer<GpuInstance> instances;
    DeviceBuffer<GpuAnimatedTransform> animated_transforms;
    DeviceBuffer<GpuMaterial> materials;
    DeviceBuffer<GpuTexture> textures;
    DeviceBuffer<lu_float4> texture_pixels;
    DeviceBuffer<GpuLight> lights;
    DeviceBuffer<float> mesh_light_cdfs;
    DeviceBuffer<float> env_marginal_cdf;
    DeviceBuffer<float> env_cond_cdf;
    DeviceBuffer<float> env_pdf_table;
    DeviceBuffer<GpuMedium> media;
    DeviceBuffer<GpuVolumeGridDesc> volume_grids;
    DeviceBuffer<float> volume_voxels;
    DeviceBuffer<float> volume_macro_majorants;
    DeviceBuffer<float> volume_macro_minorants;
    DeviceBuffer<GpuLensElement> lens_elements;
    DeviceBuffer<float> bokeh_marginal_cdf;
    DeviceBuffer<float> bokeh_cond_cdf;
    DeviceBuffer<GpuM06Node> m06_nodes;
    DeviceBuffer<GpuFacetPlane> facet_planes;
    DeviceBuffer<GpuFacetBeam> facet_beams;
    DeviceBuffer<uint32_t> facet_grid_offsets;
    DeviceBuffer<uint32_t> facet_grid_indices;
    DeviceBuffer<GpuCamera> camera;
    DeviceBuffer<uint2> offsets;
    DeviceBuffer<float> light_cdf;
    DeviceBuffer<lu_float4> exit_pupils;
    DeviceBuffer<sobol::Tables> sobol_tables;
    DeviceBuffer<GpuBvhNode> tlas_nodes;
    DeviceBuffer<uint32_t> tlas_indices;
    DeviceBuffer<GpuBvhNode> blas_nodes;
    DeviceBuffer<uint32_t> blas_indices;
    DeviceBuffer<uint32_t> mesh_blas_root;
    DeviceBuffer<uint32_t> hair_blas_root;
    DeviceBuffer<GpuVisCell> vis_cells;
    Cloud clouds[cloud_slots];

    bool upload(cudaStream_t stream, const CudaSceneView& view, const CudaWaveConfig& cfg, std::string& error) {
        scene.feature_mask = cfg.features;
        scene.tlas_node_count = uint32_t(view.tlas_nodes.size);
        const size_t extra = view.baked_clouds * cloud_macro_cells;
        CUDA_CHECK(vertices.upload(view.vertices, scene.vertices, stream));
        CUDA_CHECK(triangles.upload(view.triangles, scene.triangles, stream));
        CUDA_CHECK(sdf_nodes.upload(view.sdf_nodes, scene.sdf_nodes, stream));
        CUDA_CHECK(sdf_objects.upload(view.sdf_objects, scene.sdf_objects, stream));
        CUDA_CHECK(hair_curves.upload(view.hair_curves, scene.hair_curves, stream));
        CUDA_CHECK(instances.upload(view.instances, scene.instances, stream));
        CUDA_CHECK(animated_transforms.upload(view.animated_transforms, scene.animated_transforms, stream));
        CUDA_CHECK(materials.upload(view.materials, scene.materials, stream));
        CUDA_CHECK(textures.upload(view.textures, scene.textures, stream));
        CUDA_CHECK(texture_pixels.upload(view.texture_pixels, scene.texture_pixels, stream));
        CUDA_CHECK(lights.upload(view.lights, scene.lights, stream));
        CUDA_CHECK(mesh_light_cdfs.upload(view.mesh_light_cdfs, scene.mesh_light_cdfs, stream));
        CUDA_CHECK(env_marginal_cdf.upload(view.env_marginal_cdf, scene.env_marginal_cdf, stream));
        CUDA_CHECK(env_cond_cdf.upload(view.env_cond_cdf, scene.env_cond_cdf, stream));
        CUDA_CHECK(env_pdf_table.upload(view.env_pdf_table, scene.env_pdf_table, stream));
        CUDA_CHECK(media.upload(view.media, scene.media, stream));
        CUDA_CHECK(volume_grids.upload(view.volume_grids, scene.volume_grids, stream));
        CUDA_CHECK(volume_voxels.upload(view.volume_voxels, scene.volume_voxels, stream));
        CUDA_CHECK(
            volume_macro_majorants.upload(view.volume_macro_majorants, scene.volume_macro_majorants, stream, extra));
        CUDA_CHECK(
            volume_macro_minorants.upload(view.volume_macro_minorants, scene.volume_macro_minorants, stream, extra));
        CUDA_CHECK(lens_elements.upload(view.lens_elements, scene.lens_elements, stream));
        CUDA_CHECK(bokeh_marginal_cdf.upload(view.bokeh_marginal_cdf, scene.bokeh_marginal_cdf, stream));
        CUDA_CHECK(bokeh_cond_cdf.upload(view.bokeh_cond_cdf, scene.bokeh_cond_cdf, stream));
        CUDA_CHECK(m06_nodes.upload(view.m06_nodes, scene.m06_nodes, stream));
        CUDA_CHECK(facet_planes.upload(view.facet_planes, scene.facet_planes, stream));
        CUDA_CHECK(facet_beams.upload(view.facet_beams, scene.facet_beams, stream));
        CUDA_CHECK(facet_grid_offsets.upload(view.facet_grid_offsets, scene.facet_grid_offsets, stream));
        CUDA_CHECK(facet_grid_indices.upload(view.facet_grid_indices, scene.facet_grid_indices, stream));
        CUDA_CHECK(camera.upload(view.camera, scene.camera, stream));
        CUDA_CHECK(offsets.upload(view.offsets, scene.offsets, stream));
        CUDA_CHECK(light_cdf.upload(view.light_cdf, scene.light_cdf, stream));
        CUDA_CHECK(exit_pupils.upload(view.exit_pupils, scene.exit_pupils, stream));
        CUDA_CHECK(sobol_tables.upload(view.sobol_tables, scene.sobol_tables, stream));
        CUDA_CHECK(tlas_nodes.upload(view.tlas_nodes, scene.tlas_nodes, stream));
        CUDA_CHECK(tlas_indices.upload(view.tlas_indices, scene.tlas_indices, stream));
        CUDA_CHECK(blas_nodes.upload(view.blas_nodes, scene.blas_nodes, stream));
        CUDA_CHECK(blas_indices.upload(view.blas_indices, scene.blas_indices, stream));
        CUDA_CHECK(mesh_blas_root.upload(view.mesh_blas_root, scene.mesh_blas_root, stream));
        CUDA_CHECK(hair_blas_root.upload(view.hair_blas_root, scene.hair_blas_root, stream));
        for (size_t i = 0; i < view.media.size; ++i) {
            const auto& m = view.media.data[i];
            if (m.type != MEDIUM_PROCEDURAL_CLOUDSCAPE || m.grid_idx == LU_INVALID_INDEX) continue;
            auto& cloud = clouds[m.grid_idx];
            if (!cloud.bake(stream, m, volume_macro_majorants.data, volume_macro_minorants.data, error)) return false;
            scene.cloud_textures[m.grid_idx] = cloud.texture;
        }
        const auto& p = cfg.params;
        if (p.adaptive_epoch == LU_ADAPTIVE_BASE && vis::eligible(p.num_lights, p.local_light_cats)) {
            // The queue stores one encoded trial per shadow immediately after the fixed grid.
            const size_t tail = (cfg.slots * sizeof(uint) + sizeof(GpuVisCell) - 1) / sizeof(GpuVisCell);
            CUDA_CHECK(vis_cells.allocate(vis::cell_count + tail));
            scene.vis_cells = vis_cells.data;
            CUDA_CHECK(cudaMemsetAsync(scene.vis_cells, 0, vis::cell_count * sizeof(GpuVisCell), stream));
        }
        return true;
    }
};

bool split_intersect(const Scene& s) {
    return has_media(s) && !is_volume_only(s) && (has_heterogeneous_media(s) || has_sdf(s) || has_procedural_hair(s));
}

bool split_shadow(const Scene& s) {
    return split_intersect(s) || (!is_volume_only(s) && has_transmissive_shadow(s) && (s.feature_mask & kHasThinGlass));
}

struct WaveBuffers {
    DeviceBuffer<float4> beauty;
    DeviceBuffer<float4> albedo;
    DeviceBuffer<float4> normal;
    DeviceBuffer<WfGuide> guides;
    DeviceBuffer<WfSlot> slots;
    DeviceBuffer<WfState> states;
    DeviceBuffer<WfRay> rays[2];
    DeviceBuffer<GpuAdaptiveState> adaptive_state;
    DeviceBuffer<Counter> queues;
    DeviceBuffer<WfVolState> vol_states;
    DeviceBuffer<uint> active_pixels;
    DeviceBuffer<WfFork> forks;
    DeviceBuffer<WfHit> hits;
    DeviceBuffer<uint> media_idx;
    DeviceBuffer<WfReplayWork> replay_work;
    DeviceBuffer<WfRay> vol_work;
    DeviceBuffer<uint> miss_idx;
    DeviceBuffer<uint> simple_idx;
    DeviceBuffer<uint> complex_idx;
    DeviceBuffer<WfLightQ> light_q;
    DeviceBuffer<WfShadowRay> shadows;
    DeviceBuffer<WfSssWork> walks[2];
    DeviceBuffer<WfFacetWork> facet_work;
    DeviceBuffer<uint> shadow_media;
    DeviceBuffer<WfShadowMeta> shadow_meta;
    DeviceBuffer<WfRefractAnchor> refract_anchors;
    DeviceBuffer<WfManifoldPath> paths;
    DeviceBuffer<WfManifoldWork> manifold_work;
    DeviceBuffer<uint> sms_indices;
    DeviceBuffer<uint> m06_cand;
    DeviceBuffer<WfM06Work> sheets;
    DeviceBuffer<WfM06Leaf> leaves;
    DeviceBuffer<uint> serial;
    DeviceBuffer<WfSmsTrial> trials;
    DeviceBuffer<GpuSplitAov> split;
    uint manifold_cap = 0, leaf_cap = 0;

    bool allocate(const Scene& s, const CudaWaveConfig& cfg, std::string& error) {
        const auto& p = cfg.params;
        const size_t pixels = size_t(p.width) * p.height;
        CUDA_CHECK(beauty.allocate(pixels));
        if (p.output_aovs) {
            CUDA_CHECK(albedo.allocate(pixels));
            CUDA_CHECK(normal.allocate(pixels));
        }
        if (p.integrator_kind != INTEGRATOR_ADAPTIVE) return true;
        const uint n = cfg.slots;
        const bool adaptive = p.adaptive_epoch == LU_ADAPTIVE_BASE;
        if (adaptive || p.output_aovs) {
            CUDA_CHECK(adaptive_state.allocate(pixels));
        }
        if (adaptive) {
            CUDA_CHECK(active_pixels.allocate(pixels));
        }
        if (p.output_aovs) {
            CUDA_CHECK(guides.allocate(n));
            CUDA_CHECK(split.allocate(pixels));
        }
        if (cfg.roots != n) {
            CUDA_CHECK(forks.allocate(cfg.roots));
        }
        CUDA_CHECK(queues.allocate(QueueCount));
        CUDA_CHECK(slots.allocate(n));
        CUDA_CHECK(states.allocate(n));
        for (auto& queue : rays) {
            CUDA_CHECK(queue.allocate(n));
        }
        if (!is_volume_only(s)) {
            CUDA_CHECK(hits.allocate(n));
            CUDA_CHECK(miss_idx.allocate(n));
            if (has_simple(s)) {
                CUDA_CHECK(simple_idx.allocate(n));
            }
            if (has_complex(s)) {
                CUDA_CHECK(complex_idx.allocate(n));
            }
        }
        if (has_media(s) || has_transmissive_shadow(s) || has_local_lights(s)) {
            CUDA_CHECK(vol_states.allocate(n));
        }
        if (has_media(s)) {
            CUDA_CHECK(vol_work.allocate(n));
            CUDA_CHECK(shadow_media.allocate(n));
        }
        if (split_intersect(s) || split_shadow(s)) {
            CUDA_CHECK(media_idx.allocate(n));
        }
        if (has_local_lights(s)) {
            CUDA_CHECK(light_q.allocate(n));
        }
        if (has_sss(s))
            for (auto& queue : walks) {
                CUDA_CHECK(queue.allocate(n));
            }
        if (has_facet_beams(s)) {
            CUDA_CHECK(facet_work.allocate(n));
        }
        if (p.num_lights) {
            CUDA_CHECK(shadows.allocate(n));
        }
        if (has_transmissive_shadow(s)) {
            CUDA_CHECK(shadow_meta.allocate(n));
            CUDA_CHECK(paths.allocate(n));
            CUDA_CHECK(refract_anchors.allocate(n));
            CUDA_CHECK(replay_work.allocate(n));
            // A retained batch plus at most one entry and one SSS exit per slot.
            manifold_cap = n * (has_sss(s) ? 3u : 2u);
            CUDA_CHECK(manifold_work.allocate(manifold_cap));
            CUDA_CHECK(trials.allocate(manifold_cap));
            if (p.num_m06_nodes) {
                leaf_cap = std::min(manifold_cap * 2u, 1u << 20);
                CUDA_CHECK(leaves.allocate(leaf_cap));
                CUDA_CHECK(sms_indices.allocate(manifold_cap));
                CUDA_CHECK(m06_cand.allocate(manifold_cap));
                CUDA_CHECK(sheets.allocate(manifold_cap));
                CUDA_CHECK(serial.allocate(manifold_cap));
            }
        }
        return true;
    }
};

constexpr uint threads = 128;

bool encode_wave(cudaStream_t stream, const Scene& s, const GpuRenderParams& p, WaveBuffers& q, uint base, uint count,
                 std::string& error) {
    auto* queues = q.queues.data;
    const uint slots = lu_slot_count(count, p.fork_stride);
    const uint blocks = (slots + threads - 1) / threads;
    const uint roots = (count + threads - 1) / threads;
    const uint rare = std::min(blocks, 256u);
    const bool manifold = has_transmissive_shadow(s) && p.num_lights;
    CUDA_CHECK(cudaMemsetAsync(queues, 0, QueueCount * sizeof(Counter), stream));
    if (has_transmissive_shadow(s)) {
        CUDA_CHECK(cudaMemsetAsync(q.paths.data, 0, slots * sizeof(WfManifoldPath), stream));
    }
    LAUNCH(wf_raygen, roots, threads, s, p, q.beauty.data, q.albedo.data, q.normal.data, q.guides.data, base,
           q.slots.data, q.states.data, q.rays[0].data, q.adaptive_state.data, queues, q.vol_states.data,
           q.active_pixels.data, q.forks.data, count);

    auto prepare = [&](uint first, uint last, uint retain = 0u) {
        LAUNCH(wf_prepare_indirect, 1, 32, queues, first, last, retain);
        return true;
    };

    auto solve = [&] {
        if (p.num_m06_nodes) {
            LAUNCH(wf_manifold_route, rare, threads, s, p, q.sms_indices.data, queues, q.m06_cand.data,
                   q.manifold_work.data);
            if (!prepare(SmsQ, M06CandQ)) return false;
            LAUNCH(wf_manifold_classify, rare, threads, s, p, q.sheets.data, queues, q.leaf_cap, q.leaves.data,
                   q.serial.data, q.m06_cand.data, q.manifold_work.data);
            if (!prepare(M06Q, SerialM06Q)) return false;
        }
        LAUNCH(wf_manifold_sms, rare, threads, s, p, q.states.data, q.sms_indices.data, queues, q.trials.data,
               q.manifold_work.data);
        if (!prepare(SmsTrialQ, SmsTrialQ)) return false;
        // Each warp owns one event at a time, never an individual Newton trial.
        LAUNCH(wf_manifold_sms_bernoulli, 256, threads, s, q.trials.data, queues, q.manifold_work.data);
        if (p.num_m06_nodes) {
            LAUNCH(wf_manifold_roots, rare, threads, s, p, queues, q.leaves.data, q.leaf_cap, q.manifold_work.data);
            LAUNCH(wf_manifold_m06, rare, threads, s, p, q.states.data, q.sheets.data, queues, q.leaves.data,
                   q.manifold_work.data);
            LAUNCH(wf_manifold_m06_serial, rare, threads, s, p, q.states.data, queues, q.serial.data,
                   q.manifold_work.data);
        }
        LAUNCH(wf_manifold_reduce, rare, threads, queues, q.paths.data, q.manifold_work.data);
        return true;
    };

    const uint retain = manifold ? q.manifold_cap - slots * (has_sss(s) ? 2u : 1u) : 0u;
    for (uint depth = 0; depth < p.max_depth; ++depth) {
        const bool last = depth + 1 == p.max_depth;
        auto* rays = q.rays[depth & 1].data;
        auto* next = q.rays[1 - (depth & 1)].data;
        const bool check_capacity = manifold && depth && !last;
        if (!prepare(Active, check_capacity ? ManifoldQ : Active, retain)) return false;
        if (check_capacity && !solve()) return false;

        auto intersect = [&](TraversalPass pass) {
            LAUNCH(wf_intersect, (pass == TraversalPass::Deferred ? rare : blocks), threads, s, p, q.slots.data,
                   q.guides.data, q.states.data, rays, q.hits.data, q.media_idx.data, queues, depth, q.replay_work.data,
                   q.vol_states.data, q.vol_work.data, q.miss_idx.data, q.simple_idx.data, q.complex_idx.data,
                   q.light_q.data, pass);
            return true;
        };
        if (!intersect(split_intersect(s) ? TraversalPass::Primary : TraversalPass::Unified)) return false;
        if (split_intersect(s) && (!prepare(MedRayQ, MedRayQ) || !intersect(TraversalPass::Deferred))) return false;
        if (!prepare(VolWork, ComplexQ)) return false;
        if (!is_volume_only(s)) {
            if (p.env_light_idx < p.num_lights) {
                LAUNCH(wf_miss, blocks, threads, s, p, q.guides.data, q.slots.data, q.states.data, rays, queues,
                       q.replay_work.data, q.miss_idx.data, q.light_q.data);
            }
            auto shade = [&](uint kind, const uint* indices) {
                LAUNCH(wf_shade, blocks, threads, s, p, q.guides.data, q.slots.data, q.states.data, rays, next,
                       q.hits.data, q.shadows.data, q.walks[0].data, q.facet_work.data, queues, q.adaptive_state.data,
                       depth, q.replay_work.data, q.vol_states.data, q.shadow_media.data, indices, q.forks.data,
                       q.light_q.data, kind, q.shadow_meta.data, q.refract_anchors.data);
                return true;
            };
            if (has_simple(s) && !shade(SimpleQ, q.simple_idx.data)) return false;
            if (has_complex(s) && !shade(ComplexQ, q.complex_idx.data)) return false;
        }
        if (!last && has_media(s)) {
            LAUNCH(wf_vol_shade, rare, threads, s, p, q.states.data, next, q.shadows.data, queues, depth,
                   q.vol_states.data, q.vol_work.data, q.shadow_media.data, q.light_q.data, q.shadow_meta.data);
        }
        if ((!last || has_transmissive_shadow(s)) && !prepare(ReplayQ, last ? ReplayQ : Walk)) return false;
        if (has_transmissive_shadow(s)) {
            LAUNCH(wf_manifold_replay, rare, threads, s, p, q.guides.data, q.slots.data, q.states.data, queues, depth,
                   q.replay_work.data, q.refract_anchors.data);
        }
        if (last) break;

        auto drain = [&] {
            if (p.num_lights) {
                auto shadow = [&](TraversalPass pass) {
                    LAUNCH(wf_shadow, (pass == TraversalPass::Deferred ? rare : blocks), threads, s, p, q.slots.data,
                           q.guides.data, q.states.data, rays, q.hits.data, q.shadows.data, q.media_idx.data, queues,
                           depth, q.shadow_media.data, q.paths.data, q.shadow_meta.data, q.manifold_work.data, pass);
                    return true;
                };
                if (!shadow(split_shadow(s) ? TraversalPass::Primary : TraversalPass::Unified)) return false;
                if (split_shadow(s) && (!prepare(MedShadowQ, MedShadowQ) || !shadow(TraversalPass::Deferred)))
                    return false;
            }
            if (has_facet_beams(s)) {
                LAUNCH(wf_facet_beams, rare, threads, s, p, q.slots.data, q.guides.data, q.states.data, rays,
                       q.hits.data, q.facet_work.data, queues, depth);
            }
            return true;
        };
        // Entry NEE shadows must drain while guides[slot].path still classifies the coat hit,
        // before wf_sss_step switches guides[slot].path = guides[slot].sss_path for exit NEE.
        if (!drain()) return false;
        if (has_sss(s)) {
            constexpr uint batches[] = {64u, 128u, 256u, 0u};
            for (uint pass = 0; pass < 4; ++pass) {
                if (pass && !prepare(Walk, Walk)) return false;
                LAUNCH(wf_sss_step, rare, threads, s, p, q.guides.data, q.states.data, next, q.shadows.data,
                       q.walks[pass & 1].data, q.walks[1 - (pass & 1)].data, queues, depth,
                       make_uint2(pass == 0, batches[pass]), q.vol_states.data, q.shadow_media.data,
                       q.shadow_meta.data, q.light_q.data, q.facet_work.data);
            }
            if (!prepare(Shadow, FacetQ) || !drain()) return false;
        }
    }
    if (manifold && (!prepare(ManifoldQ, ManifoldQ) || !solve())) return false;
    LAUNCH(wf_accumulate, roots, threads, s, p, q.beauty.data, q.albedo.data, q.normal.data, q.guides.data,
           q.split.data, q.slots.data, q.states.data, q.forks.data, q.adaptive_state.data, q.paths.data, count);
    return true;
}

} // namespace

struct CudaSession {
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    DeviceScene input;
    WaveBuffers wave;

    ~CudaSession() {
        // Also drain partial uploads and failed launches before freeing any referenced storage.
        if (stream) cudaStreamSynchronize(stream);
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (stream) cudaStreamDestroy(stream);
    }

    bool init(const CudaSceneView& view, const CudaWaveConfig& cfg, std::string& error) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const char* profile = std::getenv("LUCENT_CUDA_PROFILE");
        if (profile && std::strcmp(profile, "1") == 0) {
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));
        }
        if (!input.upload(stream, view, cfg, error) || !wave.allocate(input.scene, cfg, error)) return false;
        // The C++23 adapter may release the packed BVH and light tables on return.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }
};

CudaSession* create_session(const CudaSceneView& view, const CudaWaveConfig& cfg, std::string& error) {
    std::unique_ptr<CudaSession> session(new (std::nothrow) CudaSession);
    if (!session) {
        error = "cannot allocate CUDA session";
        return nullptr;
    }
    if (!session->init(view, cfg, error)) return nullptr;
    return session.release();
}

void destroy_session(CudaSession* session) noexcept { delete session; }

bool render_epoch(CudaSession& session, const CudaWaveConfig& cfg, CudaFilm film, std::string& error) {
    const auto stream = session.stream;
    const auto& s = session.input.scene;
    auto& q = session.wave;
    auto p = cfg.params;
    const size_t pixels = size_t(p.width) * p.height;
    constexpr size_t grid_bytes = vis::cell_count * sizeof(GpuVisCell);
    const bool restart = p.adaptive_epoch == LU_ADAPTIVE_REFINEMENT;
    const bool pilot = p.adaptive_epoch == LU_ADAPTIVE_BASE;
    const bool eye = p.integrator_kind == INTEGRATOR_ADAPTIVE;
    if (restart) {
        CUDA_CHECK(
            cudaMemcpyAsync(q.active_pixels.data, film.active, pixels * sizeof(uint), cudaMemcpyHostToDevice, stream));
        if (s.vis_cells) {
            CUDA_CHECK(cudaMemcpyAsync(s.vis_cells, film.visibility, grid_bytes, cudaMemcpyHostToDevice, stream));
        }
    }
    if (session.start) {
        CUDA_CHECK(cudaEventRecord(session.start, stream));
    }
    uint64_t samples = 0;
    if (!eye) {
        const uint blocks = uint(std::min<size_t>(65535, (pixels + threads - 1) / threads));
        LAUNCH(wf_trace_diag, blocks, threads, s, p, q.beauty.data, q.albedo.data, q.normal.data);
        samples = pixels * p.spp;
    } else {
        size_t active = pixels;
        for (p.sample_offset = 0; p.sample_offset < p.spp; ++p.sample_offset) {
            if (restart) {
                while (active && film.refinement_spp[film.active[active - 1]] <= p.sample_offset)
                    --active;
                if (!active) break;
            }
            samples += active;
            p.fork_policy = cfg.fork_policy[p.sample_offset & 1u];
            for (size_t base = 0; base < active;) {
                const auto count = uint(std::min<size_t>(cfg.roots, active - base));
                p.fork_stride = cfg.slots != cfg.roots ? count : 0u;
                if (!encode_wave(stream, s, p, q, uint(base), count, error)) return false;
                base += count;
            }
        }
    }
    if (session.stop) {
        CUDA_CHECK(cudaEventRecord(session.stop, stream));
    }

    // No counter readbacks: the only transport barriers are the pilot and final film.
    CUDA_CHECK(cudaMemcpyAsync(film.beauty, q.beauty.data, pixels * sizeof(float4), cudaMemcpyDeviceToHost, stream));
    if (p.output_aovs) {
        if (!pilot) {
            CUDA_CHECK(
                cudaMemcpyAsync(film.albedo, q.albedo.data, pixels * sizeof(float4), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(
                cudaMemcpyAsync(film.normal, q.normal.data, pixels * sizeof(float4), cudaMemcpyDeviceToHost, stream));
        }
        if (eye) {
            CUDA_CHECK(cudaMemcpyAsync(film.split, q.split.data, pixels * sizeof(GpuSplitAov), cudaMemcpyDeviceToHost,
                                       stream));
        }
    }
    if (pilot || (eye && p.output_aovs)) {
        CUDA_CHECK(cudaMemcpyAsync(film.states, q.adaptive_state.data, pixels * sizeof(GpuAdaptiveState),
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (pilot && s.vis_cells) {
        CUDA_CHECK(cudaMemcpyAsync(film.visibility, s.vis_cells, grid_bytes, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (session.stop) {
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, session.start, session.stop));
        std::fprintf(stderr, "[cuda-profile] epoch=%u samples=%llu elapsed=%.3f ms\n", unsigned(p.adaptive_epoch),
                     static_cast<unsigned long long>(samples), double(ms));
    }
    return true;
}

#undef LAUNCH
#undef CUDA_INVOKE
#undef CUDA_CHECK

} // namespace lucent::cuda_rt
