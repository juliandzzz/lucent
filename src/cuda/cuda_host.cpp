#include "cuda_bridge.h"

#include <lucent/accel/accel.hpp>
#include <lucent/cuda/cuda_backend.hpp>
#include <lucent/scene/mmlt.hpp>
#include <lucent/scene/render_config.hpp>
#include <lucent/scene/scene.hpp>
#include <lucent/scene/vis_cache.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <span>
#include <vector>

namespace lucent {

bool is_cuda_available() noexcept {
    cuda_rt::CudaDeviceSummary info{};
    return cuda_rt::device_summary(info);
}

CudaDeviceInfo get_cuda_device_info() {
    cuda_rt::CudaDeviceSummary info{};
    if (!cuda_rt::device_summary(info)) return {};
    return {true, info.name, info.vram_mb, info.sm_count, info.major, info.minor};
}

namespace {
using namespace cuda_rt;

std::unexpected<std::string> failure(std::string error) { return std::unexpected("CUDA: " + error); }

bool is_complex_material(uint32_t type) {
    return type == MAT_DIELECTRIC || type == MAT_ROUGH_DIELECTRIC || type == MAT_IRIDESCENT || type == MAT_SUBSURFACE ||
           type == MAT_FABRIC || type == MAT_MICROGRAIN || type == MAT_WAVE_OPTICS || type == MAT_HAIR ||
           type == MAT_PHASE_HG;
}

uint32_t scene_features(const CompiledScene& s, bool eye) {
    uint32_t flags = 0;
    const auto materials = scene_material_features(s);
    if (scene_has_media(s)) flags |= kHasMedia;
    if (materials.sss) flags |= kHasSSS;
    if (materials.hair) flags |= kHasHair;
    if (materials.fabric) flags |= kHasFabric;
    if (materials.micrograin) flags |= kHasMicrograin;
    if (materials.wave_optics) flags |= kHasWaveOptics;
    if (s.camera.type == CAM_REALISTIC_LENS) {
        flags |= kHasRealisticLens;
        if (eye) flags |= kHasExitPupil;
    }
    if (s.has_spectral_features || materials.wave_optics) flags |= kHasSpectral;
    if (eye && (s.has_thin_glass || s.has_refractive_casters)) flags |= kHasTransmissiveShadow;
    if (eye && s.has_facet_beams) flags |= kHasFacetBeams;
    if (eye && scene_has_local_lights(s)) flags |= kHasLocalLights;
    for (const auto& m : s.materials) {
        if (m.hair_params.w != 0 || m.type == MAT_HAIR) flags |= kHasTangentWork;
        if ((m.type == MAT_DIFFUSE || m.type == MAT_PRINCIPLED) &&
            (m.roughness_tex_idx != LU_INVALID_INDEX || m.roughness > 1e-4f))
            flags |= kHasRoughDiffuse;
        if (m.type == MAT_IRIDESCENT) flags |= kHasIridescent;
        if (m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC || m.type == MAT_SUBSURFACE)
            flags |= kHasDielectric;
    }
    for (const auto& inst : s.instances) {
        if (inst.normal_tex_idx != LU_INVALID_INDEX) flags |= kHasTangentWork;
        if (inst.alpha_tex_idx != LU_INVALID_INDEX) flags |= kHasAlphaMask;
        if (inst.flags & LU_INSTANCE_THIN_GLASS) flags |= kHasThinGlass;
        if (inst.shape_type == SHAPE_HAIR_CURVES) flags |= kHasProceduralHair;
        if (inst.shape_type == SHAPE_SDF) {
            flags |= kHasSdf;
            if (s.sdf_objects[inst.shape_idx].root_node >= 16) flags |= kHasLargeSdf;
        }
        if (inst.shape_type != SHAPE_TRIANGLE_MESH && inst.shape_type != SHAPE_RECTANGLE) flags |= kHasCustomShapes;
        if (inst.material_idx != LU_INVALID_INDEX && s.materials[inst.material_idx].alpha_tex_idx != LU_INVALID_INDEX)
            flags |= kHasAlphaMask;
        if (inst.flags & LU_INSTANCE_MEDIUM_BOUNDARY) continue;
        flags |= inst.material_idx != LU_INVALID_INDEX && is_complex_material(s.materials[inst.material_idx].type)
                     ? kHasComplex
                     : kHasSimple;
    }
    if (std::ranges::any_of(s.media,
                            [](const auto& m) { return m.type != MEDIUM_NONE && m.type != MEDIUM_HOMOGENEOUS; }))
        flags |= kHasHeterogeneousMedia;
    const auto clouds = size_t(std::ranges::count(s.media, MEDIUM_PROCEDURAL_CLOUDSCAPE, &GpuMedium::type));
    if (clouds) flags |= kHasProceduralCloud;
    if (clouds > cloud_slots) flags |= kHasAnalyticCloud;
    if ((flags & kHasMedia) && !(flags & (kHasSimple | kHasComplex | kHasAlphaMask))) {
        flags |= kVolumeOnly;
        if (clouds && clouds <= cloud_slots && clouds == s.media.size()) flags |= kHasBakedCloudOnly;
    }
    return flags;
}

Result<void> validate_resources(const CompiledScene& s) {
    const auto& c = s.camera;
    if (c.type == CAM_REALISTIC_LENS &&
        (!c.lens_element_count || size_t(c.lens_element_offset) + c.lens_element_count > s.lens_elements.size() ||
         s.lens_elements[c.lens_element_offset + c.lens_element_count - 1].thickness <= 0))
        return failure("invalid lens stack");
    auto tables = [](size_t w, size_t h, const auto& marginal, const auto& conditional) {
        return !w || !h || (marginal.size() > h && conditional.size() >= h * (w + 1));
    };
    if (!tables(c.bokeh_width, c.bokeh_height, s.bokeh_marginal_cdf, s.bokeh_cond_cdf) ||
        !tables(s.env_dist.width(), s.env_dist.height(), s.env_marginal_cdf, s.env_cond_cdf) ||
        s.env_pdf_table.size() < size_t(s.env_dist.width()) * s.env_dist.height())
        return failure("incomplete 2D sampling distribution");
    auto valid = [](uint32_t index, const auto& values) { return index == LU_INVALID_INDEX || index < values.size(); };
    if (!valid(s.global_medium_idx, s.media) || !valid(s.env_light_idx, s.lights))
        return failure("invalid global medium or environment");
    for (const auto& t : s.triangles)
        if (std::max({t.i0, t.i1, t.i2}) >= s.vertices.size()) return failure("invalid triangle vertex");
    for (const auto& mesh : s.meshes)
        if (!mesh.tri_count || size_t(mesh.tri_offset) + mesh.tri_count > s.triangles.size())
            return failure("invalid mesh range");
    for (const auto& hair : s.hair_sets)
        if (!hair.curve_count || size_t(hair.curve_offset) + hair.curve_count > s.hair_curves.size())
            return failure("invalid curve range");
    for (const auto& inst : s.instances) {
        if (!valid(inst.animated_idx, s.animated_transforms) ||
            (inst.shape_type == SHAPE_TRIANGLE_MESH && inst.shape_idx >= s.meshes.size()) ||
            (inst.shape_type == SHAPE_HAIR_CURVES && inst.shape_idx >= s.hair_sets.size()) ||
            (inst.shape_type == SHAPE_SDF && inst.shape_idx >= s.sdf_objects.size()))
            return failure("invalid geometry or motion index");
        if (inst.light_idx < s.lights.size() &&
            s.lights[inst.light_idx].instance_idx != size_t(&inst - s.instances.data()))
            return failure("inconsistent emissive instance");
        if (!valid(inst.material_idx, s.materials) || !valid(inst.light_idx, s.lights) ||
            !valid(inst.interior_medium_idx, s.media) || !valid(inst.exterior_medium_idx, s.media) ||
            !valid(inst.normal_tex_idx, s.textures) || !valid(inst.alpha_tex_idx, s.textures))
            return failure("invalid instance resource index");
    }
    for (const auto& mat : s.materials) {
        for (auto index :
             {mat.albedo_tex_idx, mat.alpha_tex_idx, mat.metallic_tex_idx, mat.roughness_tex_idx, mat.emission_tex_idx})
            if (!valid(index, s.textures)) return failure("invalid material texture index");
    }
    for (const auto& tex : s.textures) {
        if ((tex.type == TEX_IMAGE || tex.type == TEX_NORMAL) &&
            size_t(tex.width) * tex.height + tex.pixel_offset > s.texture_pixels.size())
            return failure("invalid texture pixel range");
    }
    for (const auto& l : s.lights) {
        if (l.type > LIGHT_PHYSICAL_SKY) return failure("invalid light type");
        if (l.type == LIGHT_POINT || l.type == LIGHT_DIRECTIONAL || l.type == LIGHT_PHYSICAL_SKY) continue;
        if (!valid(l.tex_idx, s.textures)) return failure("invalid emitter texture");
        if (l.type == LIGHT_ENVIRONMENT) continue;
        if (l.instance_idx >= s.instances.size()) return failure("invalid light instance");
        const auto& inst = s.instances[l.instance_idx];
        if (l.type == LIGHT_AREA_MESH &&
            (inst.shape_type != SHAPE_TRIANGLE_MESH || inst.shape_idx >= s.meshes.size() ||
             s.meshes[inst.shape_idx].tri_offset != l.tri_offset || s.meshes[inst.shape_idx].tri_count != l.tri_count))
            return failure("inconsistent emitter mesh");
        if (l.type == LIGHT_AREA_MESH && (!l.tri_count || size_t(l.tri_offset) + l.tri_count > s.triangles.size() ||
                                          size_t(l.cdf_offset) + l.tri_count >= s.mesh_light_cdfs.size()))
            return failure("invalid mesh light range");
    }
    if (s.volume_macro_minorants.size() != s.volume_macro_majorants.size())
        return failure("mismatched volume macro-grid bounds");
    for (const auto& m : s.media) {
        if (m.type > MEDIUM_HOMOGENEOUS && !valid(m.grid_idx, s.volume_grids)) return failure("invalid volume grid");
        if (m.macro_nx &&
            (!m.macro_ny || !m.macro_nz || m.macro_offset > s.volume_macro_majorants.size() ||
             size_t(m.macro_nx) * m.macro_ny > (s.volume_macro_majorants.size() - m.macro_offset) / m.macro_nz))
            return failure("invalid volume macro-grid range");
    }
    for (const auto& g : s.volume_grids) {
        auto fits = [&](size_t offset) {
            return offset <= s.volume_voxels.size() && size_t(g.nx) * g.ny <= (s.volume_voxels.size() - offset) / g.nz;
        };
        if (!g.nx || !g.ny || !g.nz || !fits(g.density_offset) ||
            (g.temperature_offset != LU_INVALID_INDEX && !fits(g.temperature_offset)))
            return failure("invalid volume range");
    }
    return {};
}

// Conservative 32-bin radial exit-pupil bounds for CAM_REALISTIC_LENS.
std::vector<lu_float4> compute_exit_pupils(const CompiledScene& s) {
    constexpr int kBins = 32;
    const auto& cam = s.camera;
    if (cam.type != CAM_REALISTIC_LENS || !cam.lens_element_count) return {lu_float4{-1, 1, -1, 1}};
    const GpuLensElement* stack = s.lens_elements.data() + cam.lens_element_offset;
    const int count = int(cam.lens_element_count);
    auto cauchy = [](float nd, float vd, float lam) -> float {
        if (vd <= 1.0f || lam <= 0.0f) return nd;
        constexpr float kInvD2 = 1.0f / (587.56f * 587.56f);
        constexpr float kInvF2 = 1.0f / (486.13f * 486.13f);
        constexpr float kInvC2 = 1.0f / (656.27f * 656.27f);
        constexpr float kInvSpan = 1.0f / (kInvF2 - kInvC2);
        float l = std::clamp(lam, 360.0f, 780.0f);
        return std::max(1.0001f, nd + ((nd - 1.0f) / vd) * (1.0f / (l * l) - kInvD2) * kInvSpan);
    };
    auto lens_idx = [&](const GpuLensElement& e, float lam) {
        return cauchy(e.ior > 0 ? e.ior : 1.0f, e.abbe_vd, lam);
    };
    auto lens_sag = [](const GpuLensElement& e, float x, float y, float& sag, Vec3f& grad) -> bool {
        const float u = x * x + y * y, c = e.curvature_radius != 0 ? 1.0f / e.curvature_radius : 0.0f;
        const float q = 1.0f - (1.0f + e.conic_k) * c * c * u;
        if (!(q > 0.0f)) return false;
        const float rad = std::sqrt(q);
        float slope = c / rad;
        sag = c * u / (1.0f + rad);
        if (e.flags & 2u) {
            const auto& a = e.asph_4_10;
            const auto& b = e.asph_12_16;
            sag += u * u * (a.x + u * (a.y + u * (a.z + u * (a.w + u * (b.x + u * (b.y + u * b.z))))));
            slope +=
                u * (4 * a.x +
                     u * (6 * a.y + u * (8 * a.z + u * (10 * a.w + u * (12 * b.x + u * (14 * b.y + u * 16 * b.z))))));
        }
        grad = {x * slope, y * slope, 1.0f};
        return true;
    };
    // Circumscribed factor so polygonal diaphragm corners are strictly bounded.
    const float poly_scale =
        cam.aperture_blades >= 5 ? 1.0f / (0.9f * std::cos(kPi / float(cam.aperture_blades)) + 0.1f) : 1.0f;
    auto lens_hit = [&](const GpuLensElement& e, float z, Vec3f& p, Vec3f d, Vec3f& n) -> bool {
        const Vec3f off = {p.x, p.y, p.z - z};
        const float r = e.curvature_radius;
        float t = -off.z / d.z;
        if (r != 0.0f) {
            const float b = dot(off, d) + r * d.z, c = dot(off, off) + 2.0f * r * off.z;
            const float det = b * b - c;
            if (det >= 0.0f) {
                const float rad = std::copysign(std::sqrt(det), r * d.z);
                t = b * rad > 0.0f ? -c / (b + rad) : rad - b;
            } else if (!(e.flags & 2u))
                return false;
        }
        if (e.flags & 2u) {
            for (int step = 0; step < 8; ++step) {
                const Vec3f q = off + d * t;
                float sag;
                if (!lens_sag(e, q.x, q.y, sag, n)) return false;
                const float err = q.z + sag;
                if (std::abs(err) < 1e-5f) break;
                const float deriv = dot(n, d);
                if (step == 7 || std::abs(deriv) < 1e-7f) return false;
                t -= err / deriv;
            }
        } else
            n = r == 0.0f ? Vec3f{0, 0, 1} : (off + d * t + Vec3f{0, 0, r}) / r;
        if (t < -1e-4f || !(n.z > 0.0f)) return false;
        p = p + d * t;
        n = normalize(n);
        const float ap = e.aperture_radius * ((e.flags & 1u) ? poly_scale : 1.0f);
        return p.x * p.x + p.y * p.y <= ap * ap;
    };
    auto trace_through = [&](Vec3f o, Vec3f d, float lam) -> bool {
        float z = stack[count - 1].thickness;
        for (int i = count - 1; i >= 0; --i) {
            const auto& e = stack[i];
            if (d.z <= 0.0f) return false;
            Vec3f n;
            if (!lens_hit(e, z, o, d, n)) return false;
            if (!(e.flags & 1u)) {
                const Vec3f facing = -n;
                const float c = -dot(facing, d);
                if (!(c > 0.0f)) return false;
                const float after = lens_idx(e, lam);
                const float before = i > 0 ? lens_idx(stack[i - 1], lam) : 1.0f;
                const float eta = after / before;
                const float t2 = 1.0f - eta * eta * (1.0f - c * c);
                if (t2 <= 0.0f) return false;
                d = normalize(d * eta + facing * (eta * c - std::sqrt(t2)));
            }
            if (i > 0) z += stack[i - 1].thickness;
        }
        return d.z > 0.0f;
    };
    float pupil_z = 0.0f, radius = 0.0f;
    int pupil = count - 1;
    for (; pupil >= 0; --pupil) {
        const auto& e = stack[pupil];
        if (e.flags & 4u) {
            pupil_z += e.thickness / lens_idx(e, 0.0f);
            continue;
        }
        pupil_z += e.thickness;
        radius = e.aperture_radius;
        float sag;
        Vec3f grad;
        if (pupil + 1 < count && lens_sag(e, radius, 0.0f, sag, grad)) pupil_z -= sag;
        break;
    }
    if (pupil < 0) {
        pupil_z = stack[count - 1].thickness;
        radius = stack[count - 1].aperture_radius;
    }
    const float aspect = float(cam.width) / float(cam.height);
    const float max_r = 0.5f * cam.sensor_width * std::sqrt(1.0f + 1.0f / (aspect * aspect));
    const float bound_r = radius * 1.05f;
    constexpr int kCoarse = 32;
    constexpr int kFine = 48;
    const float cstep = 2.0f * bound_r / float(kCoarse);
    const float lambdas_spec[3] = {400.0f, 587.56f, 700.0f};
    const float lambdas_mono[1] = {0.0f};
    const int n_lam = cam.spectral_lens ? 3 : 1;
    const float* lams = cam.spectral_lens ? lambdas_spec : lambdas_mono;
    // Each bin stores a tight conservative enclosing ellipse {center_x, rx, ry, 0} on the apparent pupil plane.
    std::vector<lu_float4> ellipses(kBins);
    auto ray_passes = [&](float rf, float px, float py) -> bool {
        const Vec3f o{rf, 0.0f, 0.0f};
        const Vec3f d = normalize(Vec3f{px - rf, py, pupil_z});
        for (int li = 0; li < n_lam; ++li) {
            if (trace_through(o, d, lams[li])) return true;
        }
        return false;
    };
    for (int b = 0; b < kBins; ++b) {
        const float r0 = (std::max(0.0f, float(b) - 0.5f) / float(kBins - 1)) * max_r;
        const float rm = (float(b) / float(kBins - 1)) * max_r;
        const float r1 = (std::min(float(kBins - 1), float(b) + 0.5f) / float(kBins - 1)) * max_r;
        const float rfs[3] = {r0, rm, r1};
        // Stage 1: coarse scan on upper half-disk (lens is y-symmetric) to bracket the true exit pupil.
        float cmin_x = 1e9f, cmax_x = -1e9f, cmax_y = -1.0f;
        for (float rf : rfs) {
            for (int iy = 0; iy <= kCoarse / 2; ++iy) {
                const float py = float(iy) * cstep;
                for (int ix = 0; ix <= kCoarse; ++ix) {
                    const float px = -bound_r + float(ix) * cstep;
                    if (px * px + py * py > bound_r * bound_r) continue;
                    if (ray_passes(rf, px, py)) {
                        cmin_x = std::min(cmin_x, px);
                        cmax_x = std::max(cmax_x, px);
                        cmax_y = std::max(cmax_y, py);
                    }
                }
            }
        }
        if (cmax_y < 0.0f) {
            ellipses[b] = {0.0f, radius, radius, 0.0f};
            continue;
        }
        // Stage 2: fine scan inside the padded coarse bracket for ~5-10x tighter step and margin.
        const float x_lo = std::max(-bound_r, cmin_x - 1.5f * cstep);
        const float x_hi = std::min(bound_r, cmax_x + 1.5f * cstep);
        const float y_hi = std::min(bound_r, cmax_y + 1.5f * cstep);
        const float step_x = std::max(1e-4f, (x_hi - x_lo) / float(kFine));
        const float step_y = std::max(1e-4f, y_hi / float(kFine / 2));
        float min_x = 1e9f, max_x = -1e9f, max_y = 0.0f;
        std::vector<std::pair<float, float>> hits;
        hits.reserve(kFine * (kFine / 2));
        for (float rf : rfs) {
            for (int iy = 0; iy <= kFine / 2; ++iy) {
                const float py = float(iy) * step_y;
                for (int ix = 0; ix <= kFine; ++ix) {
                    const float px = x_lo + float(ix) * step_x;
                    if (px * px + py * py > bound_r * bound_r) continue;
                    if (ray_passes(rf, px, py)) {
                        min_x = std::min(min_x, px);
                        max_x = std::max(max_x, px);
                        max_y = std::max(max_y, py);
                        hits.emplace_back(px, py);
                    }
                }
            }
        }
        if (hits.empty()) {
            ellipses[b] = {0.0f, radius, radius, 0.0f};
            continue;
        }
        const float cx = 0.5f * (min_x + max_x);
        float rx = std::max(step_x, 0.5f * (max_x - min_x) + 1.25f * step_x);
        float ry = std::max(step_y, max_y + 1.25f * step_y);
        // Scale ellipse so every fine-grid hit + one fine-cell corner lies strictly inside.
        float scale = 1.0f;
        for (const auto& [px, py] : hits) {
            const float dx = (std::abs(px - cx) + step_x) / rx;
            const float dy = (py + step_y) / ry;
            scale = std::max(scale, std::sqrt(dx * dx + dy * dy));
        }
        rx *= scale * 1.02f;
        ry *= scale * 1.02f;
        if (rx * ry >= radius * radius)
            ellipses[b] = {0.0f, radius, radius, 0.0f};
        else
            ellipses[b] = {cx, rx, ry, 0.0f};
    }
    return ellipses;
}
GpuRenderParams parameters(const CompiledScene& s, const RenderConfig& cfg, uint32_t flags) {
    const uint32_t w = s.camera.width, h = s.camera.height;
    const Vec3f world_center = s.world_bounds.is_empty() ? Vec3f{} : s.world_bounds.centroid();
    const float world_radius =
        s.world_bounds.is_empty() ? 1.0f : std::max(1e-3f, 0.5f * length(s.world_bounds.diagonal()));
    GpuRenderParams params{
        w,
        h,
        cfg.spp,
        cfg.max_depth,
        cfg.rr_start_depth,
        cfg.seed,
        uint32_t(cfg.sampler),
        static_cast<GpuIntegratorKind>(cfg.integrator),
        uint32_t(s.instances.size()),
        uint32_t(s.lights.size()),
        s.env_light_idx,
        s.env_dist.width(),
        s.env_dist.height(),
        s.env_dist.integral(),
        s.global_medium_idx,
        0,
        0,
        cfg.output_aovs,
        cfg.firefly_clamp,
        (flags & kHasSpectral) ? 1u : 0u,
        uint32_t(cfg.path_filter),
        LU_UNIFORM,
        ForkPolicy::Disabled,
        0u,
        {world_center.x, world_center.y, world_center.z, world_radius},
        s.has_facet_beams ? to_gpu4(s.facet_beam_bounds.min, 0.0f) : lu_float4{1e20f, 1e20f, 1e20f, 0.0f},
        s.has_facet_beams ? to_gpu4(s.facet_beam_bounds.max, 0.0f) : lu_float4{-1e20f, -1e20f, -1e20f, 0.0f},
        static_cast<uint32_t>(s.facet_beams.size()),
        (flags & kHasLocalLights) ? s.local_light_cats : 0u,
        (flags & kHasLocalLights) ? s.local_light_cont_slots : 0u,
        static_cast<uint32_t>(s.m06_nodes.size()),
        {},
        to_gpu4(s.sky_sun_direct, s.env_mean_lum),
        {s.sky_mean_upper, s.sky_mean_lower, 0.0f, 0.0f},
        0.0f,
        cfg.sobol_blue_noise,
        0u,
        0u};
    for (uint32_t i = 0; i < 16; ++i)
        params.local_light_slot_map[i / 4] |= uint32_t(s.local_light_slot_map[i]) << (8 * (i % 4));
    return params;
}

using Session = std::unique_ptr<CudaSession, decltype(&destroy_session)>;

Result<Session> upload(const CompiledScene& s, const RenderConfig& cfg, const AdaptiveEpochs& epochs,
                       CudaWaveConfig& wave) {
    auto bvh = AccelScene(s).pack_gpu_bvh();
    std::vector<CudaOffset> offsets(s.instances.size());
    for (size_t i = 0; i < offsets.size(); ++i) {
        const auto& inst = s.instances[i];
        if (inst.shape_type == SHAPE_TRIANGLE_MESH) offsets[i].x = s.meshes[inst.shape_idx].tri_offset;
        if (inst.shape_type == SHAPE_HAIR_CURVES) offsets[i].x = s.hair_sets[inst.shape_idx].curve_offset;
    }
    Distribution1D selection;
    if (s.light_dist.size() != s.lights.size()) {
        std::vector<float> weights;
        weights.reserve(s.lights.size());
        for (const auto& light : s.lights)
            weights.push_back(light.selection_prob);
        selection.build(weights);
    }
    const auto light_cdf = selection.empty() ? s.light_dist.cdf() : selection.cdf();
    const auto exit_pupils = compute_exit_pupils(s);
    sobol::Tables tables{};
    if (cfg.sampler == SamplerKind::Sobol) {
        if (epochs.pages) {
            tables.base = epochs.pages->base();
            tables.refinement = epochs.pages->refinement();
            wave.params.seed = tables.base.seed;
            wave.params.sobol_use_pages = 1;
        }
        if (cfg.sobol_blue_noise) tables.mask = sobol::blue_mask();
    }

    // Baked bounds append to both host ranges; excess cloudscapes stay analytic.
    CudaSceneView v{};
    auto media = s.media;
    const auto host_cells = s.volume_macro_majorants.size();
    for (auto& m : media) {
        if (m.type != MEDIUM_PROCEDURAL_CLOUDSCAPE) continue;
        m.grid_idx = LU_INVALID_INDEX;
        if (v.baked_clouds == cloud_slots) continue;
        if (host_cells > LU_INVALID_INDEX - (v.baked_clouds + 1) * cloud_macro_cells)
            return failure("volume macro-grid too large");
        m.grid_idx = v.baked_clouds++;
        m.macro_nx = m.macro_ny = m.macro_nz = cloud_macro_side;
        m.macro_offset = uint32_t(host_cells) + m.grid_idx * cloud_macro_cells;
    }
    auto view = [](const auto& data) { return CudaView{data.data(), data.size()}; };
    v.vertices = view(s.vertices);
    v.triangles = view(s.triangles);
    v.sdf_nodes = view(s.sdf_nodes);
    v.sdf_objects = view(s.sdf_objects);
    v.hair_curves = view(s.hair_curves);
    v.instances = view(s.instances);
    v.animated_transforms = view(s.animated_transforms);
    v.materials = view(s.materials);
    v.textures = view(s.textures);
    v.texture_pixels = view(s.texture_pixels);
    v.lights = view(s.lights);
    v.mesh_light_cdfs = view(s.mesh_light_cdfs);
    v.env_marginal_cdf = view(s.env_marginal_cdf);
    v.env_cond_cdf = view(s.env_cond_cdf);
    v.env_pdf_table = view(s.env_pdf_table);
    v.media = view(media);
    v.volume_grids = view(s.volume_grids);
    v.volume_voxels = view(s.volume_voxels);
    v.volume_macro_majorants = view(s.volume_macro_majorants);
    v.volume_macro_minorants = view(s.volume_macro_minorants);
    v.lens_elements = view(s.lens_elements);
    v.bokeh_marginal_cdf = view(s.bokeh_marginal_cdf);
    v.bokeh_cond_cdf = view(s.bokeh_cond_cdf);
    v.m06_nodes = view(s.m06_nodes);
    v.facet_planes = view(s.facet_planes);
    v.facet_beams = view(s.facet_beams);
    v.facet_grid_offsets = view(s.facet_grid_offsets);
    v.facet_grid_indices = view(s.facet_grid_indices);
    v.camera = {&s.camera, 1};
    v.offsets = view(offsets);
    v.light_cdf = view(light_cdf);
    v.exit_pupils = view(exit_pupils);
    if (cfg.sampler == SamplerKind::Sobol) v.sobol_tables = {&tables, 1};
    v.tlas_nodes = view(bvh.tlas_nodes);
    v.tlas_indices = view(bvh.tlas_indices);
    v.blas_nodes = view(bvh.blas_nodes);
    v.blas_indices = view(bvh.blas_indices);
    v.mesh_blas_root = view(bvh.mesh_blas_root);
    v.hair_blas_root = view(bvh.hair_blas_root);
    std::string error;
    Session session(create_session(v, wave, error), destroy_session);
    if (!session) return failure(error);
    return session;
}

} // namespace

Result<AovBuffers> render_cuda(const CompiledScene& s, const RenderConfig& cfg, AdaptiveStats* stats) {
    using namespace cuda_rt;
    const uint32_t w = s.camera.width, h = s.camera.height;
    const size_t count = size_t(w) * h;
    if (!count || count > UINT32_MAX || !cfg.spp) return failure("invalid resolution or sample count");
    const bool eye = cfg.integrator == IntegratorKind::Adaptive;
    if (!eye && cfg.integrator != IntegratorKind::Normals && cfg.integrator != IntegratorKind::Albedo &&
        cfg.integrator != IntegratorKind::Depth)
        return failure("unsupported integrator; CUDA supports adaptive, normals, albedo and depth");
    if (auto ok = validate_resources(s); !ok) return std::unexpected(ok.error());
    if (!is_cuda_available()) return failure("no CUDA device available");

    const AdaptiveEpochs epochs(cfg);
    const EyeForkPlan forks(cfg, s.materials);
    const bool adaptive = epochs.capacity != 0;
    CudaWaveConfig wave{};
    wave.features = scene_features(s, eye);
    wave.slots =
        uint32_t(mmlt::wavefront_capacity(std::max<size_t>(count, (forks.glass || forks.film) ? 3 : 1), false));
    wave.roots = uint32_t(forks.root_capacity(wave.slots));
    wave.fork_policy[0] = forks.policy(0);
    wave.fork_policy[1] = forks.policy(1);
    auto& params = wave.params;
    params = parameters(s, cfg, wave.features);
    params.spp = epochs.base;
    params.sample_batch = 1;
    if (adaptive) params.adaptive_epoch = LU_ADAPTIVE_BASE;

    const size_t aux = cfg.output_aovs ? count : 0;
    const bool cache = adaptive && vis::eligible(params.num_lights, params.local_light_cats);
    std::vector<lu_float4> beauty_raw(count), albedo_raw(aux), normal_raw(aux);
    std::vector<GpuSplitAov> split(eye ? aux : 0);
    std::vector<GpuAdaptiveState> states(eye && (adaptive || aux) ? count : 0);
    std::vector<GpuVisCell> visibility(cache ? vis::cell_count : 0);
    std::vector<uint32_t> active(adaptive ? count : 0), refinement_spp(active.size());
    CudaFilm film{beauty_raw.data(), albedo_raw.data(), normal_raw.data(), split.data(),
                  states.data(),     visibility.data(), active.data(),     refinement_spp.data()};
    // The session drains its stream on errors, before any borrowed film storage dies.
    auto session = upload(s, cfg, epochs, wave);
    if (!session) return std::unexpected(session.error());
    std::string error;
    if (!render_epoch(**session, wave, film, error)) return failure(error);
    AovBuffers result(w, h, cfg.output_aovs, eye);
    if (!eye) {
        for (size_t i = 0; i < count; ++i) {
            result.beauty.pixels()[i] = from_gpu_color(beauty_raw[i]) / float(cfg.spp);
            if (cfg.output_aovs)
                result.resolve_guides(i, albedo_raw[i].w, from_gpu_color(albedo_raw[i]), from_gpu_color(normal_raw[i]),
                                      {}, {}, {}, 0);
        }
        return result;
    }

    auto resolve_split = [&](size_t i, uint32_t samples, float previous_share) {
        const auto& passes = split[i];
        auto store = [&](Image& target, lu_float4 sum) {
            auto& pixel = target.pixels()[i];
            pixel = pixel * previous_share + (from_gpu_color(sum) / float(samples)) * (1 - previous_share);
        };
        store(result.diffuse, passes.diffuse);
        store(result.caustic, passes.caustic);
        store(result.transmission, passes.transmission);
        store(result.specular, passes.specular);
        store(result.volume, passes.volume);
        store(result.emission, passes.emission);
    };

    if (adaptive) {
        if (cache) vis::freeze(visibility.data(), params.local_light_cats);
        // Freeze every count before restarting the sampler. A descending list lets all
        // refinement waves consume prefixes without further CPU/GPU synchronization.
        const auto* passes = split.data();
        constexpr auto side = AdaptiveEpochs::tile_size;
        size_t start = 0;
        for (uint32_t y = 0; y < h; y += side) {
            for (uint32_t x = 0; x < w; x += side) {
                std::array<AdaptiveEpochs::Pilot, AdaptiveEpochs::tile_area> tile;
                size_t size = 0;
                for (uint32_t dy = 0; dy < std::min(side, h - y); ++dy) {
                    for (uint32_t dx = 0; dx < std::min(side, w - x); ++dx) {
                        const auto i = (y + dy) * w + x + dx;
                        result.beauty.pixels()[i] = from_gpu_color(beauty_raw[i]) / float(epochs.base);
                        if (cfg.output_aovs) resolve_split(i, epochs.base, 0);
                        const float hits = cfg.output_aovs ? passes[i].first_albedo.w : 0;
                        tile[size] = {states[i], result.hard_share(i), hits > 0 && hits < epochs.base};
                        active[start + size++] = i;
                    }
                }
                const auto counts = epochs.refinement_tile({tile.data(), size}, cfg.adaptive_threshold);
                for (size_t j = 0; j < size; ++j)
                    refinement_spp[active[start + j]] = counts[j];
                start += size;
            }
        }
        std::stable_sort(active.begin(), active.end(),
                         [&](uint32_t a, uint32_t b) { return refinement_spp[a] > refinement_spp[b]; });
        params.seed = epochs.seed;
        params.spp = epochs.capacity;
        params.adaptive_epoch = LU_ADAPTIVE_REFINEMENT;
        if (!render_epoch(**session, wave, film, error)) return failure(error);
    }
    uint64_t total_samples = 0;
    for (size_t i = 0; i < count; ++i) {
        auto& beauty = result.beauty.pixels()[i];
        const uint32_t refinement = adaptive ? refinement_spp[i] : 0;
        const float n = float(epochs.base + refinement);
        total_samples += epochs.base + refinement;
        if (adaptive) {
            const auto fresh = from_gpu_color(beauty_raw[i]) / float(refinement);
            beauty = beauty * epochs.base_share + fresh * (1 - epochs.base_share);
        } else {
            beauty = from_gpu_color(beauty_raw[i]) / n;
        }
        if (cfg.output_aovs) {
            resolve_split(i, adaptive ? refinement : epochs.base, adaptive ? epochs.base_share : 0);
            const auto& passes = split[i];
            result.resolve_guides(i, passes.first_albedo.w, from_gpu_color(albedo_raw[i]),
                                  from_gpu_color(normal_raw[i]), from_gpu_color(passes.first_albedo),
                                  from_gpu_color(passes.first_normal), {passes.diffuse.w, passes.emission.w},
                                  passes.first_normal.w / n);
            result.rse.pixels()[i] = Color3f(epochs.luminance_rse(states[i], beauty.luminance()));
        }
    }
    if (stats) {
        *stats = {};
        stats->total_samples = total_samples;
        stats->avg_spp = double(total_samples) / double(count);
    }
    return result;
}

} // namespace lucent
