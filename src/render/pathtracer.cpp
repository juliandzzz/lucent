#include <lucent/render/integrator.hpp>

#include <lucent/core/thread_pool.hpp>
#include <lucent/core/warp.hpp>
#include <lucent/render/bsdf.hpp>
#include <lucent/render/camera.hpp>
#include <lucent/scene/hwss.h>
#include <lucent/scene/mmlt.hpp>
#include <lucent/scene/vis_cache.h>
#include "bdpt_internal.hpp"
#include "mnee.hpp"
#include "subsurface.hpp"

#include <atomic>
#include <utility>

namespace lucent {

// A finite distance denotes a real collision; otherwise throughput is weighted for escape.
float sample_medium_segment(const CompiledScene&, uint32_t, const Ray&, float, Sampler&, Color3f& throughput,
                            Color3f& radiance) noexcept;

namespace {

struct Lighting {
    Color3f beauty, diffuse, caustic, transmission, specular, volume, emission;

    void add(const Lighting& c, float weight) {
        beauty += c.beauty * weight;
        diffuse += c.diffuse * weight;
        caustic += c.caustic * weight;
        transmission += c.transmission * weight;
        specular += c.specular * weight;
        volume += c.volume * weight;
        emission += c.emission * weight;
    }
};

struct PixelSum : Lighting {
    Color3f albedo, normal, first_albedo, first_normal;
    Vec2f first_luma_sums;
    float demod_weight = 0;
};

struct Pixel : PixelSum {
    bool has_aov = false;
    float spectral_response = 0;

    void record(Color3f c, GpuAovPath path) {
        switch (path) {
        case LU_AOV_CAMERA:
            emission += c;
            break;
        case LU_AOV_VOLUME:
            volume += c;
            break;
        case LU_AOV_DIFFUSE:
            diffuse += c;
            break;
        case LU_AOV_CAUSTIC:
            caustic += c;
            break;
        case LU_AOV_TRANSMISSION:
            transmission += c;
            break;
        default:
            specular += c;
            break;
        }
    }
};

uint32_t medium_on_side(const CompiledScene& scene, const SurfaceHit& hit, Vec3f direction) noexcept {
    const auto& instance = scene.instances[hit.instance_idx];
    if (dot(hit.geom_normal, direction) < 0) return instance.interior_medium_idx;
    return instance.exterior_medium_idx != LU_INVALID_INDEX ? instance.exterior_medium_idx : scene.global_medium_idx;
}

detail::WalkMedium walk_medium(const CompiledScene& scene, const SurfaceHit& entry) noexcept {
    const auto& m = scene.materials[entry.material_idx];
    const Color3f albedo = eval_bsdf_albedo(scene, entry);
    const Color3f mfp = from_gpu_color(m.sss_dispersion);
    Color3f sigma_t, alpha;
    for (int i = 0; i < 3; ++i) {
        const float a = clamp01(albedo[i]);
        const float s = 4.09712f + 4.20863f * a - std::sqrt(9.59217f + 41.6808f * a + 17.7126f * a * a);
        alpha[i] = std::clamp(1 - s * s, 0.01f, 0.999f);
        sigma_t[i] = 1 / std::max(mfp[i], 1e-4f);
    }
    return {sigma_t, alpha, m.k_extra.w};
}

} // namespace

SurfaceHit detail::subsurface_walk(const AccelScene& accel, Sampler& sampler, uint32_t instance,
                                   const WalkMedium& medium, Ray& ray, Color3f& throughput) noexcept {
    const auto& [sigma_t, alpha, g] = medium;
    for (uint32_t step = 0;; ++step) {
        // Choose a free-flight proposal in proportion to current RGB throughput.
        const float energy = throughput.average();
        const float u = sampler.next_1d() * (3 * energy);
        const int channel = u < throughput.r ? 0 : (u < throughput.r + throughput.g ? 1 : 2);
        ray.t_max = -std::log1p(-sampler.next_1d()) / sigma_t[channel];
        const auto boundary = accel.intersect(ray, &sampler);
        if (boundary.valid() && (boundary.instance_idx != instance || boundary.front_face)) return {};

        // Balance heuristic: the mixture PDF is the ratio of mean throughput after / before
        // applying the per-channel likelihood (Tr on escape, Tr * sigma_t otherwise).
        const float distance = boundary.valid() ? boundary.t : ray.t_max;
        throughput *= exp_color(sigma_t * -distance);
        if (!boundary.valid()) throughput *= sigma_t;
        const float likelihood = throughput.average() / energy;
        if (!(likelihood > 0)) return {};
        throughput /= likelihood;
        if (boundary.valid()) return boundary;

        throughput *= alpha;
        if (step >= 2) {
            const float survival = std::min(0.99f, throughput.max_component());
            if (sampler.next_1d() >= survival) return {};
            throughput /= survival;
        }
        ray.origin = ray.at(distance);
        ray.t_min = 0; // A volume collision, unlike a boundary, has no self-intersection.
        float pdf;
        ray.dir = sample_hg_phase(-ray.dir, g, sampler.next_2d(), pdf);
    }
}

namespace {

enum class Vertex { Surface, Volume, SubsurfaceExit };

using LocalLightCounts = vis::Replay;

struct VisibilityPass {
    GpuVisCell* cells = nullptr;
    Vec3f center{};
    uint32_t epoch = LU_UNIFORM;
};

float projected_quad_solid_angle(const Transform& tr, Vec3f ref, Vec3f n_eff, bool two_sided) noexcept {
    const Vec3f c[4] = {
        tr.apply_point({-1, -1, 0}) - ref,
        tr.apply_point({1, -1, 0}) - ref,
        tr.apply_point({1, 1, 0}) - ref,
        tr.apply_point({-1, 1, 0}) - ref,
    };
    if (two_sided) {
        // Unclipped spherical quad solid angle proxy (conservative for two-sided scattering).
        Vec3f u[4];
        for (int i = 0; i < 4; ++i) {
            const float l = length(c[i]);
            if (l < 1e-7f) return 0.0f;
            u[i] = c[i] / l;
        }
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const Vec3f a = u[i], b = u[(i + 1) & 3], d = u[(i + 3) & 3];
            const Vec3f n1 = cross(a, b), n2 = cross(a, d);
            const float l1 = length(n1), l2 = length(n2);
            if (l1 > 1e-7f && l2 > 1e-7f) s += std::acos(std::clamp(dot(n1, n2) / (l1 * l2), -1.0f, 1.0f));
        }
        return std::max(0.0f, s - kTwoPi);
    }
    // Clip polygon rays c[0..3] against horizon plane dot(n_eff, v) >= 0.
    Vec3f poly[8];
    int n_pts = 0;
    for (int i = 0; i < 4; ++i) {
        const Vec3f a = c[i], b = c[(i + 1) & 3];
        const float da = dot(n_eff, a), db = dot(n_eff, b);
        if (da >= 0.0f) poly[n_pts++] = a;
        if ((da >= 0.0f) != (db >= 0.0f)) {
            const float denom = da - db;
            if (std::abs(denom) > 1e-8f) poly[n_pts++] = a + (b - a) * (da / denom);
        }
    }
    if (n_pts < 3) return 0.0f;
    for (int i = 0; i < n_pts; ++i) {
        const float l = length(poly[i]);
        if (l < 1e-7f) return 0.0f;
        poly[i] /= l;
    }
    float acc = 0.0f;
    for (int i = 0; i < n_pts; ++i) {
        const Vec3f a = poly[i], b = poly[(i + 1) % n_pts];
        const Vec3f cr = cross(a, b);
        const float sin_t = length(cr);
        if (sin_t < 1e-7f) continue;
        const float ang = std::atan2(sin_t, dot(a, b));
        acc += dot(n_eff, cr / sin_t) * ang;
    }
    return 0.5f * std::abs(acc);
}

LightDirectSample sample_local_light(const CompiledScene& scene, const SurfaceHit& hit, const Ray& ray, Vec3f point,
                                     uint32_t medium, Vertex vertex, float select, Vec2f u,
                                     LocalLightCounts& out_counts, const VisibilityPass& cache,
                                     vis::Trial& trial) noexcept {
    if (!vis::eligible(uint32_t(scene.lights.size()), scene.local_light_cats)) {
        return sample_light_direct(scene, point, select, u, ray.time);
    }
    const uint32_t n_lights = static_cast<uint32_t>(scene.lights.size());
    const uint32_t J = scene.local_light_cats;
    float g[18]{}, score[18]{};
    uint8_t cat_light[18]{}, cat_sub[18]{}, cat_slot[18]{};

    bool two_sided = (vertex == Vertex::Volume);
    Vec3f n_eff = hit.shading_frame.normal;
    float rho = 1.0f;
    if (vertex == Vertex::SubsurfaceExit) {
        n_eff = hit.geom_normal;
        rho = 1.0f;
    } else if (vertex == Vertex::Surface) {
        const auto& m = scene.materials[hit.material_idx];
        if (dot(n_eff, -ray.dir) < 0.0f) n_eff = -n_eff;
        two_sided = (m.type == MAT_WAVE_OPTICS || m.type == MAT_ROUGH_DIELECTRIC || m.type == MAT_SUBSURFACE ||
                     m.type == MAT_HAIR || m.type == MAT_PHASE_HG ||
                     ((m.type == MAT_PRINCIPLED || m.type == MAT_FABRIC) && m.k_extra.y > 0.0f));
        rho = std::max(eval_bsdf_albedo(scene, hit).luminance(), 0.05f);
    }

    auto eval_response = [&](Vec3f w) noexcept -> Color3f {
        if (vertex == Vertex::Volume) {
            const auto& m = scene.media[medium];
            const float c = dot(ray.dir, w);
            const float ph = m.cloud_params.x > 0 ? eval_mie_cloud_phase(c, m.cloud_params.x) : eval_hg_phase(c, m.g);
            return Color3f{ph};
        }
        if (vertex == Vertex::SubsurfaceExit) {
            const float c = dot(hit.geom_normal, w);
            return c > 0.0f ? Color3f{c * kInvPi} : Color3f{};
        }
        const auto& frame = hit.shading_frame;
        const auto e = eval_bsdf(scene, hit, frame.to_local(-ray.dir), frame.to_local(w), TransportMode::Radiance,
                                 std::abs(ray.wavelength_nm));
        return e.is_valid() ? e.value : Color3f{};
    };

    uint32_t j = 0;
    double sum_s = 0.0;
    for (uint32_t li = 0; li < n_lights; ++li) {
        const auto& l = scene.lights[li];
        const float p_g = l.selection_prob;
        const uint8_t slot = scene.local_light_slot_map[li];
        if (l.type == LIGHT_PHYSICAL_SKY) {
            const Vec3f sun = from_gpu_vec3(l.dir_power);
            const float s_d = std::max(0.0f, (eval_response(sun) * scene.sky_sun_direct).luminance());
            const float cu = two_sided ? 0.5f : 0.5f * (1.0f + n_eff.y);
            const float cg = two_sided ? 0.5f : 0.5f * (1.0f - n_eff.y);
            const float s_u = std::max(0.0f, rho * scene.sky_mean_upper * cu);
            const float s_g = std::max(0.0f, rho * scene.sky_mean_lower * cg);
            const float g_sub[3] = {p_g * 0.4f, p_g * 0.5f, p_g * 0.1f};
            const float s_sub[3] = {s_d, s_u, s_g};
            for (uint32_t k = 0; k < 3u; ++k) {
                g[j] = g_sub[k];
                score[j] = std::isfinite(s_sub[k]) ? s_sub[k] : 0.0f;
                sum_s += double(score[j]);
                cat_light[j] = static_cast<uint8_t>(li);
                cat_sub[j] = static_cast<uint8_t>(k);
                cat_slot[j] = static_cast<uint8_t>(slot + k);
                ++j;
            }
            continue;
        }
        float sc = 0.0f;
        if (l.type == LIGHT_POINT) {
            const Vec3f d = from_gpu_vec3(l.position_radius) - point;
            const float r2 = std::max(length_squared(d), 1e-6f);
            const Vec3f w = d / std::sqrt(r2);
            sc = std::max(0.0f, (eval_response(w) * from_gpu_color(l.radiance)).luminance() * (kInv4Pi / r2));
        } else if (l.type == LIGHT_DIRECTIONAL) {
            const Vec3f w = from_gpu_vec3(l.dir_power);
            sc = std::max(0.0f, (eval_response(w) * from_gpu_color(l.radiance)).luminance());
        } else if (l.type == LIGHT_ENVIRONMENT) {
            sc = std::max(0.0f, rho * scene.env_mean_lum);
        } else if (l.type == LIGHT_AREA_RECT) {
            const auto tr = scene.instance_transform(l.instance_idx, ray.time);
            const Vec3f nl = tr.apply_normal({0, 0, 1});
            if (dot(point - tr.apply_point({}), nl) > 0.0f) {
                const float c_sa = projected_quad_solid_angle(tr, point, n_eff, two_sided);
                sc = std::max(0.0f, rho * from_gpu_color(l.radiance).luminance() * c_sa * kInvPi);
            }
        } else if (l.type == LIGHT_AREA_SPHERE) {
            const auto tr = scene.instance_transform(l.instance_idx, ray.time);
            const Vec3f center = tr.apply_point({});
            const Vec3f to_c = center - point;
            const float r2 = std::max(length_squared(to_c), 1e-6f);
            const Vec3f axis = to_c / std::sqrt(r2);
            const float cos_c = two_sided ? 0.5f : std::max(0.0f, dot(n_eff, axis));
            const Vec3f ax = tr.apply_vector({1, 0, 0}), ay = tr.apply_vector({0, 1, 0}),
                        az = tr.apply_vector({0, 0, 1});
            const float det_m = std::abs(dot(ax, cross(ay, az)));
            const float a_proj = kPi * det_m * length(tr.inverse_vector(axis));
            sc = std::max(0.0f,
                          rho * from_gpu_color(l.radiance).luminance() * std::min(a_proj / r2, kPi) * cos_c * kInvPi);
        } else {
            const auto& inst = scene.instances[l.instance_idx];
            const Vec3f to_c = from_gpu_vec3(inst.bound) - point;
            const float r2 = std::max(length_squared(to_c), sqr(inst.bound.w) + 1e-4f);
            const float cos_c = two_sided ? 0.5f : std::max(0.15f, dot(n_eff, to_c / std::sqrt(r2)));
            sc = std::max(0.0f,
                          rho * from_gpu_color(l.radiance).luminance() * std::min(l.area / r2, kPi) * cos_c * kInvPi);
        }
        g[j] = p_g;
        score[j] = std::isfinite(sc) ? sc : 0.0f;
        sum_s += double(score[j]);
        cat_light[j] = static_cast<uint8_t>(li);
        cat_sub[j] = 0u;
        cat_slot[j] = slot;
        ++j;
    }

    const float inv_s = (sum_s > 0.0 && std::isfinite(sum_s)) ? float(1.0 / sum_s) : 0.0f;
    const uint32_t normal = vertex == Vertex::Volume ? 6u : vis::face(n_eff);
    auto* cell = cache.cells ? &cache.cells[vis::index(point - cache.center, normal)] : nullptr;
    const auto draw = vis::select(J, g, score, inv_s, cat_slot, select, out_counts,
                                  cache.epoch == LU_ADAPTIVE_REFINEMENT ? cell : nullptr);
    if (cache.epoch == LU_ADAPTIVE_BASE) trial = vis::visit(*cell, normal, draw, inv_s);
    const uint32_t lid = cat_light[draw.category];
    const uint32_t sub = cat_sub[draw.category];
    const float cat_prob = draw.probability;
    float q_d = 0.0f, q_u = 0.0f, q_g = 0.0f;
    if (scene.lights[lid].type == LIGHT_PHYSICAL_SKY) {
        const uint8_t sl = scene.local_light_slot_map[lid];
        q_d = out_counts.pdf(sl);
        q_u = out_counts.pdf(sl + 1u);
        q_g = out_counts.pdf(sl + 2u);
    }
    return sample_light_direct_cat(scene, lid, sub, cat_prob, q_d, q_u, q_g, point, u, ray.time);
}

float eval_prev_sky_pdf(const CompiledScene& scene, const LocalLightCounts& prev_q, const Vec3f& dir) noexcept {
    const auto& env_l = scene.lights[scene.env_light_idx];
    if (scene.local_light_cats >= 2u && scene.env_light_idx < 16u) {
        const uint8_t sl = scene.local_light_slot_map[scene.env_light_idx];
        if (env_l.type == LIGHT_PHYSICAL_SKY && sl + 2u < 16u) {
            return eval_sky_local_pdf(env_l, dir, prev_q.pdf(sl), prev_q.pdf(sl + 1u), prev_q.pdf(sl + 2u));
        }
        if (sl < 16u) return prev_q.pdf(sl) * eval_envmap_pdf(scene, dir);
    }
    return env_l.selection_prob * eval_envmap_pdf(scene, dir);
}

float eval_prev_area_pdf(const CompiledScene& scene, const LocalLightCounts& prev_q, uint32_t light_idx,
                         const Vec3f& ref, const Vec3f& p, const Vec3f& n, const Vec3f& wi, float time) noexcept {
    if (scene.local_light_cats >= 2u && light_idx < 16u) {
        const uint8_t sl = scene.local_light_slot_map[light_idx];
        if (sl < 16u) {
            return prev_q.pdf(sl) * eval_light_direct_pdf_cond(scene, light_idx, ref, p, n, wi, time);
        }
    }
    return eval_light_direct_pdf(scene, light_idx, ref, p, n, wi, time);
}

struct DirectLighting {
    Color3f straight, manifold;
};

DirectLighting direct_light(const AccelScene& accel, Sampler& sampler, const SurfaceHit& hit, const Ray& ray,
                            Vec3f point, uint32_t medium, Vertex vertex, bool volumes, const HwssPacket& hwss,
                            LocalLightCounts& out_counts, uint32_t depth, bool p04,
                            const VisibilityPass& cache) noexcept {
    const auto& scene = accel.scene();
    const float select = sampler.at_1d(sobol::bounce(depth, sobol::Ticket));
    vis::Trial trial{};
    const auto light = sample_local_light(scene, hit, ray, point, medium, vertex, select,
                                          sampler.at_2d(sobol::bounce(depth, sobol::Light)), out_counts, cache, trial);
    if (light.pdf <= 0 || light.weight.is_black() || light.distance <= 2 * kShadowEpsilon) return {};
    Color3f bent{};
    if (!scene.m06_nodes.empty() && vertex != Vertex::Volume && scene.lights[light.light_idx].type == LIGHT_DIRECTIONAL)
        bent = mnee::eval_m06(accel, hit, ray, point, medium, vertex == Vertex::SubsurfaceExit, volumes, light, sampler,
                              p04) *
               hwss.rgb(ray.wavelength_nm);
    BsdfEval e;
    Color3f spectral_eval{};
    bool use_hwss_bsdf = false;
    uint32_t shadow_medium = medium;
    if (vertex == Vertex::Volume) {
        const auto& m = scene.media[medium];
        const float c = dot(ray.dir, light.wi);
        e.pdf = m.cloud_params.x > 0 ? eval_mie_cloud_phase(c, m.cloud_params.x) : eval_hg_phase(c, m.g);
        e.value = Color3f{e.pdf};
    } else if (vertex == Vertex::SubsurfaceExit) {
        e.pdf = dot(hit.geom_normal, light.wi) * kInvPi;
        if (e.pdf <= 0) return {{}, bent};
        e.value = Color3f{e.pdf};
    } else {
        const auto& frame = hit.shading_frame;
        const Vec3f wo_l = frame.to_local(-ray.dir);
        const Vec3f wi_l = frame.to_local(light.wi);
        const auto& mat = scene.materials[hit.material_idx];
        const bool mat_spec =
            mat.type == MAT_WAVE_OPTICS || (mat.type == MAT_ROUGH_DIELECTRIC && mat.sss_dispersion.w > 1.0f);
        if (hwss.active && ray.wavelength_nm > 0.0f && mat_spec) {
            const float denom = hwss.sum_pdf();
            if (!(denom > 0.0f)) return {{}, bent};
            float pdf_acc = 0.0f;
            for (uint32_t k = 0; k < 4; ++k) {
                if (hwss.pdf[k] <= 0.0f) continue;
                const float lam_k = hwss_lambda(ray.wavelength_nm, k);
                const auto ek = eval_bsdf(scene, hit, wo_l, wi_l, TransportMode::Radiance, lam_k);
                pdf_acc += hwss.pdf[k] * ek.pdf;
                if (hwss.w[k] > 0.0f && ek.is_valid()) spectral_eval += ek.value * wavelength_to_rgb(lam_k) * hwss.w[k];
            }
            e.pdf = pdf_acc / denom;
            spectral_eval /= denom;
            if (e.pdf <= 0.0f || spectral_eval.is_black()) return {{}, bent};
            use_hwss_bsdf = true;
        } else {
            e = eval_bsdf(scene, hit, wo_l, wi_l, TransportMode::Radiance, ray.wavelength_nm);
            if (!e.is_valid()) return {{}, bent};
        }
        if (volumes && dot(hit.geom_normal, ray.dir) * dot(hit.geom_normal, light.wi) > 0)
            shadow_medium = medium_on_side(scene, hit, light.wi);
    }
    const float seps = mnee::origin_eps(point);
    const Ray shadow{point, light.wi, seps, light.distance - seps, ray.time, ray.wavelength_nm};
    const float weight = light.is_delta ? 1 : warp::power_heuristic(light.pdf, e.pdf);
    const Color3f eval_val = use_hwss_bsdf ? spectral_eval : (e.value * hwss.rgb(ray.wavelength_nm));
    const Color3f contribution = eval_val * light.weight * weight;
    uint32_t caster_idx = LU_INVALID_INDEX;
    Vec3f caster_hit_pos{};
    const Color3f tr = mnee::shadow_visibility(accel, shadow, shadow_medium, volumes, sampler,
                                               scene.has_refractive_casters ? &caster_idx : nullptr,
                                               scene.has_refractive_casters ? &caster_hit_pos : nullptr);
    if (cache.epoch == LU_ADAPTIVE_BASE && !tr.is_black())
        vis::observe(cache.cells, point - cache.center, vis::encode(trial, contribution), tr);
    if (!tr.is_black()) return {contribution * tr, bent};
    if (scene.has_refractive_casters && caster_idx != LU_INVALID_INDEX && vertex != Vertex::Volume)
        bent += mnee::eval_mnee(accel, hit, ray, point, medium, vertex == Vertex::SubsurfaceExit, volumes, light,
                                caster_idx, caster_hit_pos, sampler) *
                hwss.rgb(ray.wavelength_nm);
    return {{}, bent};
}

struct EyePath {
    uint32_t medium;
    Ray ray;
    Color3f throughput;
    float eta_scale = 1, previous_pdf = 0;
    float max_gloss = 0, eye_weight = 1;
    uint32_t refract_chain_len = 0;
    mnee::RefractAnchor refract_anchor{};
    uint32_t refract_anchor_med;
    bool prev_is_volume = false;
    Vec3f previous;
    LocalLightCounts prev_light_q{};
    Pixel result;
    bool guide_pending;
    GpuAovPath path = LU_AOV_CAMERA;
    Color3f guide_throughput = Color3f::white();
    HwssPacket hwss;

    EyePath(CameraRaySample camera, uint32_t initial_medium, bool guides)
        : medium(initial_medium), ray(camera.ray), throughput(camera.weight), eta_scale(camera.rr_scale),
          refract_anchor_med(medium), previous(ray.origin), guide_pending(guides) {
        if (ray.wavelength_nm > 0) {
            hwss.active = true;
            hwss.collapse_hero();
        }
    }

    template <bool Nested>
    void trace(const AccelScene& accel, const RenderConfig& config, Sampler& sampler, bool volumes, bool p04,
               uint32_t* pilot_tag, const VisibilityPass& cache, ForkPolicy policy, uint32_t depth = 0) noexcept;
};

template <bool Nested>
void EyePath::trace(const AccelScene& accel, const RenderConfig& config, Sampler& sampler, bool volumes, bool p04,
                    uint32_t* pilot_tag, const VisibilityPass& cache, ForkPolicy policy, uint32_t depth) noexcept {
    const auto& scene = accel.scene();
    const auto camera_origin = ray.origin;
    const bool split = config.output_aovs && config.integrator == IntegratorKind::Adaptive;
    auto deposit = [&](Color3f c, GpuAovPath route) {
        result.beauty += c;
        if (split) result.record(c, route);
    };
    while (depth < config.max_depth) {
        const auto hit = accel.intersect(ray, &sampler);
        Color3f vol_emit{};
        const float distance = volumes && medium < scene.media.size()
                                   ? sample_medium_segment(scene, medium, ray, hit.t, sampler, throughput, vol_emit)
                                   : kInfinity;
        if (!vol_emit.is_black()) deposit(vol_emit * hwss.rgb(ray.wavelength_nm), LU_AOV_VOLUME);
        if (throughput.is_black() || !throughput.is_finite()) break;
        const bool scatter = distance < kInfinity;
        if (!scatter) {
            if (!hit.valid()) {
                if (config.integrator >= IntegratorKind::Normals) return;
                float weight = 1;
                auto route = path;
                if (previous_pdf > 0 && scene.env_light_idx < scene.lights.size()) {
                    const auto& env_l = scene.lights[scene.env_light_idx];
                    if (refract_chain_len == 0) {
                        const float pdf = eval_prev_sky_pdf(scene, prev_light_q, ray.dir);
                        weight = warp::power_heuristic(previous_pdf, pdf);
                    } else if (mnee::is_physical_sky_sun(env_l, ray.dir)) {
                        route = LU_AOV_CAUSTIC;
                        const float p_y = eval_prev_sky_pdf(scene, prev_light_q, ray.dir);
                        weight = mnee::paired_seed_pt_mis(accel, refract_anchor, ray.origin, scene.env_light_idx, {},
                                                          {}, ray.dir, p_y, true, false, ray.time, ray.wavelength_nm,
                                                          refract_chain_len, volumes, refract_anchor_med, sampler);
                    }
                }
                if constexpr (Nested) weight *= eye_weight;
                const auto sky = throughput * hwss.rgb(ray.wavelength_nm) * eval_envmap(scene, ray.dir) * weight;
                deposit(sky, route);
                break;
            }
            if (hit.is_medium_boundary) {
                medium = medium_on_side(scene, hit, ray.dir);
                if (hit.position == ray.origin) break;
                ray.origin = hit.position;
                continue; // A transparent boundary does not count as a scattering event.
            }
            if (pilot_tag && depth == 0) {
                const auto n = hit.geom_normal;
                *pilot_tag = lu_adaptive_tag(hit.material_idx, n.x, n.y, n.z, hit.t);
            }
            if (ray.wavelength_nm < 0 && hit.material_idx < scene.materials.size()) {
                const auto& m = scene.materials[hit.material_idx];
                if (m.type == MAT_WAVE_OPTICS ||
                    ((m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC) && m.sss_dispersion.w > 1.0f)) {
                    ray.wavelength_nm = -ray.wavelength_nm;
                    hwss.active = true;
                }
            }
            if (depth == 0 && config.integrator >= IntegratorKind::Normals) {
                const Vec3f n = hit.shading_frame.normal;
                result.albedo = eval_bsdf_albedo(scene, hit);
                result.normal = {n.x, n.y, n.z};
                result.has_aov = true;
                const float cost = float(hit.bvh_steps) / 64;
                switch (config.integrator) {
                case IntegratorKind::Normals:
                    result.beauty = 0.5f * (result.normal + Color3f::white());
                    return;
                case IntegratorKind::Albedo:
                    result.beauty = result.albedo;
                    return;
                case IntegratorKind::Depth:
                    result.beauty = Color3f{length(hit.position - camera_origin)};
                    return;
                case IntegratorKind::BvhCost:
                    result.beauty = {clamp01(cost), clamp01(1 - cost), 0};
                    return;
                default:
                    break;
                }
            }
            if (hit.light_idx < scene.lights.size()) {
                const auto le = eval_area_light_emission(scene, hit.light_idx, hit.uv, hit.geom_normal, -ray.dir);
                float weight = 1;
                if (previous_pdf > 0) {
                    if (refract_chain_len == 0) {
                        const float pdf = eval_prev_area_pdf(scene, prev_light_q, hit.light_idx, previous, hit.position,
                                                             hit.geom_normal, ray.dir, ray.time);
                        weight = warp::power_heuristic(previous_pdf, pdf);
                    } else {
                        const Vec3f d_l = hit.position - previous;
                        const float dist2 = length_squared(d_l);
                        const Vec3f chord_dir = dist2 > 1e-12f ? (d_l / std::sqrt(dist2)) : ray.dir;
                        const float pdf_sa = eval_prev_area_pdf(scene, prev_light_q, hit.light_idx, previous,
                                                                hit.position, hit.geom_normal, chord_dir, ray.time);
                        const float cos_l = dist2 > 1e-12f ? std::abs(dot(hit.geom_normal, chord_dir)) : 0.0f;
                        const float p_area = (dist2 > 1e-12f && cos_l > 1e-6f) ? (pdf_sa * cos_l / dist2) : 0.0f;
                        weight = mnee::paired_seed_pt_mis(accel, refract_anchor, ray.origin, hit.light_idx,
                                                          hit.position, hit.geom_normal, ray.dir, p_area, false, true,
                                                          ray.time, ray.wavelength_nm, refract_chain_len, volumes,
                                                          refract_anchor_med, sampler);
                    }
                }
                if constexpr (Nested) weight *= eye_weight;
                const auto emitted = throughput * hwss.rgb(ray.wavelength_nm) * le * weight;
                deposit(emitted, previous_pdf > 0 && refract_chain_len ? LU_AOV_CAUSTIC : path);
            }
        }
        float metallic = 0;
        if (split && !scatter && hit.material_idx < scene.materials.size() &&
            scene.materials[hit.material_idx].type == MAT_PRINCIPLED)
            metallic = eval_bsdf_metallic(scene, hit);
        auto record_guide = [&](const BsdfSample& sample) {
            const auto g = eval_denoising_guide(scene, hit, -ray.dir, sample, ray.wavelength_nm);
            if (!result.has_aov) {
                result.first_albedo = g.albedo;
                result.first_normal = {g.normal.x, g.normal.y, g.normal.z};
                if (hit.material_idx < scene.materials.size())
                    result.demod_weight = lu_demod_weight(scene.materials[hit.material_idx].type, metallic);
            }
            // Keep the first mirror as a fallback until the sampled branch reaches a rough surface.
            if (!result.has_aov || !g.continue_guide_chain) {
                result.albedo = guide_throughput * g.albedo;
                result.normal = {g.normal.x, g.normal.y, g.normal.z};
                result.has_aov = true;
            }
            guide_pending = g.continue_guide_chain;
            guide_throughput *= g.branch_tint;
        };
        if (scatter) {
            guide_pending = false;
            path = LU_AOV_VOLUME;
        }
        if (++depth == config.max_depth ||
            (!scatter && (hit.material_idx >= scene.materials.size() ||
                          scene.materials[hit.material_idx].type == MAT_EMISSIVE_ONLY))) {
            if (guide_pending) record_guide({});
            break;
        }
        std::optional<float> roughness;
        bool glossy = false;
        if (!scatter && (split || Nested)) {
            const auto& mat = scene.materials[hit.material_idx];
            roughness = eval_bsdf_roughness(scene, hit);
            const float alpha = sqr(mat.type == MAT_WAVE_OPTICS ? mat.k_extra.w : *roughness);
            glossy = lu_aov_glossy(mat.type, alpha, is_delta_material(mat), metallic);
            if constexpr (Nested) {
                // Hit emission ends the incoming path; NEE includes this scatter, even on an emissive surface.
                max_gloss = std::max(max_gloss, lu_nested_gloss(mat.type, *roughness));
                eye_weight = 1.0f - lu_nested_gate(max_gloss, depth, true);
            }
        }
        Vec3f point = scatter ? ray.at(distance) : hit.position;
        LocalLightCounts next_light_q{};
        bool has_next_light_q = false;
        auto illuminate = [&](const SurfaceHit& receiver, Vertex vertex, GpuAovPath route) {
            const auto light = direct_light(accel, sampler, receiver, ray, point, medium, vertex, volumes, hwss,
                                            next_light_q, vertex == Vertex::SubsurfaceExit ? 0u : depth,
                                            p04 && depth == 1 && vertex == Vertex::Surface, cache);
            // Preserve the estimator’s addition order even when both charts contribute.
            result.beauty += throughput * (light.manifold + light.straight) * eye_weight;
            if (split) {
                result.record(throughput * light.straight * eye_weight, route);
                result.caustic += throughput * light.manifold * eye_weight;
            }
            has_next_light_q = true;
            if (scene.has_facet_beams && vertex != Vertex::Volume)
                deposit(throughput * mnee::eval_facet_beams(accel, receiver, ray, point, medium,
                                                            vertex == Vertex::SubsurfaceExit, volumes, sampler, hwss),
                        LU_AOV_CAUSTIC);
        };
        if (!scene.lights.empty() && (scatter || !is_delta_material(scene.materials[hit.material_idx]))) {
            // NEE at an interface is a highlight, not light from the (as yet unknown) transmitted interior.
            illuminate(hit, scatter ? Vertex::Volume : Vertex::Surface,
                       scatter ? path : lu_aov_scatter(path, glossy, false));
        }

        auto advance = [&](Sampler& rng, ForkEvent event, float& weight) {
            Vec3f wi;
            bool preserve_prev = false;
            const Vec2f u = rng.at_2d(sobol::bounce(depth, sobol::Scatter));
            if (scatter) {
                const auto& m = scene.media[medium];
                wi = m.cloud_params.x > 0 ? sample_mie_cloud_phase(-ray.dir, m.cloud_params.x, u, previous_pdf)
                                          : sample_hg_phase(-ray.dir, m.g, u, previous_pdf);
                refract_chain_len = 0;
                prev_is_volume = true;
            } else {
                const auto& frame = hit.shading_frame;
                const Vec3f wo_l = frame.to_local(-ray.dir);
                const auto& mat = scene.materials[hit.material_idx];
                const float choice = rng.at_1d(sobol::bounce(depth, sobol::Coin));
                BsdfSample bs;
                if (event != ForkEvent::Ordinary) {
                    bs = sample_fork_bsdf(scene, hit, wo_l, u, choice, ray.wavelength_nm, event, weight);
                } else if (mat.type == MAT_DIELECTRIC && mat.sss_dispersion.w > 1 && hwss.active && !hwss.collapsed()) {
                    const auto step = hwss_delta::sample(hwss, ray.wavelength_nm, wo_l, eval_bsdf_albedo(scene, hit),
                                                         mat.eta.x, mat.sss_dispersion.w, choice, u.x);
                    bs = {step.wi, step.weight, 0, true, step.transmitted, step.transmitted ? step.eta : 1.f};
                    if (!bs.is_valid()) return false;
                    hwss = step.packet;
                    ray.wavelength_nm = step.lambda_nm;
                } else {
                    bs =
                        sample_bsdf(scene, hit, wo_l, u, choice, TransportMode::Radiance, ray.wavelength_nm, roughness);
                }
                if (split) path = lu_aov_scatter(path, glossy || bs.is_delta, bs.is_transmission);
                if (guide_pending) record_guide(bs);
                if (!bs.is_valid()) return false;
                if (hwss.active && ray.wavelength_nm > 0.0f &&
                    (mat.type == MAT_WAVE_OPTICS ||
                     (mat.type == MAT_ROUGH_DIELECTRIC && mat.sss_dispersion.w > 1.0f))) {
                    const Color3f albedo = eval_bsdf_albedo(scene, hit);
                    const float alb_max = albedo.max_component();
                    const float p_prev = hwss.sum_pdf();
                    if (alb_max <= 0.0f || !(p_prev > 0.0f)) return false;
                    for (uint32_t k = 0; k < 4; ++k) {
                        if (hwss.pdf[k] <= 0.0f) continue;
                        const float lam_k = hwss_lambda(ray.wavelength_nm, k);
                        const auto ek = eval_bsdf(scene, hit, wo_l, bs.wi, TransportMode::Radiance, lam_k);
                        hwss.w[k] *= ek.value.max_component() / alb_max;
                        hwss.pdf[k] *= ek.pdf;
                    }
                    if (!(hwss.pdf[0] > 0.0f)) return false;
                    bs.pdf = hwss.sum_pdf() / p_prev;
                    hwss.normalize();
                    throughput *= albedo;
                } else {
                    throughput *= bs.weight;
                }
                wi = normalize(frame.to_world(bs.wi));
                const uint32_t inst_flags = scene.instances[hit.instance_idx].flags;
                if (bs.is_transmission && mat.type == MAT_SUBSURFACE && hit.front_face) {
                    if (dot(wi, hit.geom_normal) >= 0) return false;
                    Ray inward{point, wi, kEpsilon, kInfinity, ray.time, ray.wavelength_nm};
                    const auto exit = detail::subsurface_walk(accel, rng, hit.instance_idx, walk_medium(scene, hit),
                                                              inward, throughput);
                    if (!exit.valid()) return false;
                    point = exit.position;
                    if (volumes) medium = medium_on_side(scene, exit, exit.geom_normal);
                    if (!scene.lights.empty()) illuminate(exit, Vertex::SubsurfaceExit, path);
                    const Vec3f local = warp::square_to_cosine_hemisphere(rng.next_2d());
                    wi = Frame::from_normal(exit.geom_normal).to_world(local);
                    previous_pdf = local.z * kInvPi;
                    refract_chain_len = 0;
                    prev_is_volume = false;
                } else if (bs.is_transmission) {
                    eta_scale *= sqr(bs.eta);
                    const uint32_t pre_medium = medium;
                    if (volumes) medium = medium_on_side(scene, hit, wi);
                    if ((inst_flags & LU_INSTANCE_THIN_GLASS) && dot(wi, ray.dir) > 0.99f) {
                        preserve_prev = true;
                    } else if ((inst_flags & LU_INSTANCE_REFRACTIVE_CASTER) && !prev_is_volume && previous_pdf > 0.0f &&
                               refract_chain_len < mnee::kMaxChain) {
                        if (refract_chain_len == 0) {
                            refract_anchor = {previous, point, previous_pdf, hit.instance_idx};
                            refract_anchor_med = pre_medium;
                        }
                        ++refract_chain_len;
                        preserve_prev = true;
                    } else {
                        previous_pdf = bs.is_delta ? 0 : bs.pdf;
                        refract_chain_len = 0;
                        prev_is_volume = false;
                    }
                } else {
                    previous_pdf = bs.is_delta ? 0 : bs.pdf;
                    refract_chain_len = 0;
                    prev_is_volume = false;
                }
            }
            if (depth >= config.rr_start_depth) {
                const auto w = hwss.rgb(ray.wavelength_nm);
                const float w_peak = w.max_component();
                const float rr_energy =
                    (hwss.active && hwss.collapsed())
                        ? (w_peak > 0.0f ? (throughput * (w / w_peak)).max_component() * w.luminance() : 0.0f)
                        : (throughput * w).max_component();
                const float survival = std::min(0.95f, rr_energy * eta_scale);
                if (rng.at_1d(sobol::bounce(depth, sobol::Roulette)) >= survival) return false;
                throughput /= survival;
            }
            if (!preserve_prev) previous = point;
            if (!preserve_prev && has_next_light_q) prev_light_q = next_light_q;
            ray = {point, wi, kEpsilon, kInfinity, ray.time, ray.wavelength_nm};
            return true;
        };

        float reflectance = 0, haze = 0;
        if (policy != ForkPolicy::Disabled && !scatter) {
            const auto& m = scene.materials[hit.material_idx];
            if (lu_split_glass(policy, depth - 1, m.type, m.sss_dispersion.w))
                reflectance = clear_reflectance(m, hit.shading_frame.to_local(-ray.dir).z);
            if (lu_split_film(m.type, m.k_extra.z)) haze = m.k_extra.z;
        }
        const auto first = lu_fork_event(reflectance, haze > 0, 0);
        if (first == ForkEvent::Ordinary) {
            float unused = 0;
            if (!advance(sampler, first, unused)) break;
            continue;
        }

        // One virtual old coin owns the non-radiometric guides, including a null draw.
        const float coin = sampler.at_1d(sobol::bounce(depth, sobol::Guide));
        const bool second_guide = haze > 0 ? coin < haze : coin >= reflectance;
        auto child_rng = sampler.fork();
        Lighting sum = result;
        static_cast<Lighting&>(result) = {};
        const EyePath prefix = *this;
        Pixel owner;
        for (uint32_t j = 0; j < 2; ++j) {
            if (j) *this = prefix;
            Sampler& stream = j ? child_rng : sampler;
            float weight = 0;
            if (advance(stream, lu_fork_event(reflectance, haze > 0, j), weight))
                trace<Nested>(accel, config, stream, volumes, false, nullptr, cache, ForkPolicy::Disabled, depth);
            sum.add(result, weight);
            if (j == uint32_t(second_guide)) owner = result;
        }
        result = owner;
        static_cast<Lighting&>(result) = sum;
        return;
    }
    if (config.firefly_clamp > 0 && hwss.active && hwss.collapsed()) {
        // Undo the posterior weight as well as the sensor response before applying a radiance clamp.
        const auto w = hwss.rgb(ray.wavelength_nm);
        result.spectral_response = std::max(w.r + w.g + w.b, 1.f);
    }
}

template <bool Adaptive, bool Nested>
uint64_t render_tiles(const AccelScene& accel, const RenderConfig& config, AovBuffers& film,
                      const AdaptiveEpochs& epochs) {
    const auto& scene = accel.scene();
    const bool volumes = config.integrator == IntegratorKind::Adaptive && scene_has_media(scene);
    const bool p04 = !scene.m06_nodes.empty() && config.max_depth > 1 &&
                     config.integrator == IntegratorKind::Adaptive && mnee::p04_camera(scene, volumes);
    const auto& camera = scene.camera;
    const EyeForkPlan forks(config, scene.materials);
    const bool split = film.has_split_aovs();
    const bool guided = Adaptive && scene_has_local_lights(scene) &&
                        vis::eligible(uint32_t(scene.lights.size()), scene.local_light_cats);
    std::vector<GpuVisCell> cells(guided ? vis::cell_count : 0);
    VisibilityPass cache;
    if (guided) {
        cache.cells = cells.data();
        if (!scene.world_bounds.is_empty()) cache.center = scene.world_bounds.centroid();
        cache.epoch = LU_ADAPTIVE_BASE;
    }
    auto eval_sample = [&](Sampler& sampler, uint32_t x, uint32_t y, uint32_t sample_idx, PixelSum& sum,
                           uint32_t& aov_hits, uint32_t* pilot_tag) -> float {
        sampler.start_pixel_sample({int32_t(x), int32_t(y)}, sample_idx);
        const Vec2f pixel = Vec2f{float(x), float(y)} + sampler.at_2d(sobol::Film);
        const Vec2f lens = sampler.at_2d(sobol::Pupil);
        const float shutter = sampler.at_1d(sobol::Shutter);
        const float lambda = scene.has_spectral_features ? lerp(380.f, 750.f, sampler.at_1d(sobol::Wavelength)) : 0;
        const float ghost = camera.ghost_intensity > 0 ? sampler.at_1d(sobol::Ghost) : 0.5f;
        sampler.start_auxiliary();
        const bool lens_spectral = lambda > 0 && camera.spectral_lens != 0;
        auto primary = generate_camera_ray(scene, pixel, lens, shutter, lens_spectral ? lambda : 0, ghost);
        float luminance = 0;
        if (primary.valid) {
            if (lens_spectral) {
                primary.ray.wavelength_nm = lambda;
            } else if (lambda > 0) {
                primary.ray.wavelength_nm = -lambda;
            }
            EyePath eye(primary, scene.global_medium_idx, split);
            eye.template trace<Nested>(accel, config, sampler, volumes, p04, pilot_tag, cache,
                                       forks.policy(sample_idx));
            auto& sample = eye.result;
            if (p04) {
                const auto splat = mnee::splat_p04(accel, x, y, primary.ray.time, lens, sampler);
                sample.beauty += splat;
                sample.caustic += splat;
            }
            float scale = 1;
            if (config.firefly_clamp > 0) {
                const float metric =
                    sample.spectral_response > 0
                        ? (sample.beauty.r + sample.beauty.g + sample.beauty.b) / sample.spectral_response
                        : sample.beauty.luminance();
                if (metric > config.firefly_clamp) {
                    scale = config.firefly_clamp / metric;
                    sample.beauty *= scale;
                }
            }
            if (sample.beauty.is_finite()) {
                sum.beauty += sample.beauty;
                if (split) {
                    sum.diffuse += sample.diffuse * scale;
                    sum.caustic += sample.caustic * scale;
                    sum.transmission += sample.transmission * scale;
                    sum.specular += sample.specular * scale;
                    sum.volume += sample.volume * scale;
                    sum.emission += sample.emission * scale;
                }
                if (Adaptive || split) luminance = sample.beauty.luminance();
            }
            if (sample.has_aov) {
                sum.albedo += sample.albedo;
                sum.normal += sample.normal;
                sum.first_albedo += sample.first_albedo;
                sum.first_normal += sample.first_normal;
                const float y_a = sample.first_albedo.luminance();
                sum.first_luma_sums += Vec2f{y_a, sqr(y_a)};
                sum.demod_weight += sample.demod_weight;
                ++aov_hits;
            }
        }
        return luminance;
    };

    struct Accumulator : PixelSum {
        uint32_t hits = 0;
    };
    auto trace_epoch = [&](Sampler& sampler, uint32_t x, uint32_t y, uint32_t n, float previous_share, Accumulator& sum,
                           GpuAdaptiveState& state) {
        for (uint32_t j = 0; j < n; ++j) {
            auto* tag = Adaptive && previous_share == 0 && j == 0 ? &state.tag : nullptr;
            const float luminance = eval_sample(sampler, x, y, j, sum, sum.hits, tag);
            if (split || (Adaptive && previous_share == 0)) state = lu_update_luminance(state, luminance);
        }
        auto store = [&](Image& target, Color3f& value) {
            auto& pixel = target.at(x, y);
            pixel = pixel * previous_share + (value / float(n)) * (1 - previous_share);
            value = {};
        };
        store(film.beauty, sum.beauty);
        if (split) {
            store(film.diffuse, sum.diffuse);
            store(film.caustic, sum.caustic);
            store(film.transmission, sum.transmission);
            store(film.specular, sum.specular);
            store(film.volume, sum.volume);
            store(film.emission, sum.emission);
        }
    };
    auto resolve_guides = [&](size_t i, const Accumulator& sum, const GpuAdaptiveState& state) {
        if (config.output_aovs) {
            film.resolve_guides(i, float(sum.hits), sum.albedo, sum.normal, sum.first_albedo, sum.first_normal,
                                sum.first_luma_sums, split ? sum.demod_weight / state.samples : 0);
            if (split) film.rse.pixels()[i] = Color3f(epochs.luminance_rse(state, film.beauty.pixels()[i].luminance()));
        }
    };

    // Only a world-space proposal needs a second tile sweep. Park raw guide sums
    // in the film until refinement so guide normalization still happens just once.
    struct GuideMoments {
        GpuAdaptiveState state;
        Vec2f first_luma_sums;
        uint32_t hits;
    };
    std::vector<uint32_t> refinement(guided ? film.beauty.pixel_count() : 0);
    std::vector<GuideMoments> moments(split ? refinement.size() : 0);
    auto exchange_guides = [&](size_t i, Accumulator& sum, GpuAdaptiveState& state) {
        if (!split) return;
        std::swap(film.albedo.pixels()[i], sum.albedo);
        std::swap(film.normal.pixels()[i], sum.normal);
        std::swap(film.first_albedo.pixels()[i], sum.first_albedo);
        std::swap(film.first_normal.pixels()[i], sum.first_normal);
        std::swap(film.demod_weight[i], sum.demod_weight);
        std::swap(moments[i].first_luma_sums, sum.first_luma_sums);
        std::swap(moments[i].hits, sum.hits);
        std::swap(moments[i].state, state);
    };

    std::atomic<uint64_t> total_samples{0};
    auto trace_tiles = [&] {
        parallel_for_tiles(
            camera.width, camera.height, Adaptive ? AdaptiveEpochs::tile_size : 32,
            [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t) {
                auto for_pixels = [&](const auto& visit) {
                    size_t j = 0;
                    for (uint32_t y = y0; y < y1; ++y)
                        for (uint32_t x = x0; x < x1; ++x)
                            visit(x, y, size_t(y) * camera.width + x, j++);
                };
                Sampler sampler = epochs.pages
                                      ? Sampler(epochs.pages->base(), config.sobol_blue_noise)
                                      : Sampler(config.sampler, config.seed, epochs.base, config.sobol_blue_noise);
                if constexpr (!Adaptive) {
                    for_pixels([&](uint32_t x, uint32_t y, size_t i, size_t) {
                        Accumulator sum;
                        GpuAdaptiveState state{};
                        trace_epoch(sampler, x, y, epochs.base, 0, sum, state);
                        resolve_guides(i, sum, state);
                    });
                } else {
                    std::array<Accumulator, AdaptiveEpochs::tile_area> sums;
                    std::array<AdaptiveEpochs::Pilot, AdaptiveEpochs::tile_area> tile;
                    std::array<uint32_t, AdaptiveEpochs::tile_area> counts;
                    if (cache.epoch == LU_ADAPTIVE_REFINEMENT) {
                        for_pixels([&](uint32_t, uint32_t, size_t i, size_t j) {
                            counts[j] = refinement[i];
                            exchange_guides(i, sums[j], tile[j].state);
                        });
                    } else {
                        for_pixels([&](uint32_t x, uint32_t y, size_t i, size_t j) {
                            trace_epoch(sampler, x, y, epochs.base, 0, sums[j], tile[j].state);
                            tile[j].hard_share = film.hard_share(i);
                            tile[j].partial_coverage = sums[j].hits > 0 && sums[j].hits < epochs.base;
                        });
                        // The tile owns all its pilots. Freeze every count before any fresh draw.
                        const auto size = (x1 - x0) * (y1 - y0);
                        counts = epochs.refinement_tile({tile.data(), size}, config.adaptive_threshold);
                        if (cache.epoch == LU_ADAPTIVE_BASE) {
                            for_pixels([&](uint32_t, uint32_t, size_t i, size_t j) {
                                refinement[i] = counts[j];
                                exchange_guides(i, sums[j], tile[j].state);
                            });
                            return;
                        }
                    }
                    Sampler fresh =
                        epochs.pages ? Sampler(epochs.pages->refinement(), config.sobol_blue_noise)
                                     : Sampler(config.sampler, epochs.seed, epochs.capacity, config.sobol_blue_noise);
                    uint64_t tile_samples = 0;
                    for_pixels([&](uint32_t x, uint32_t y, size_t i, size_t j) {
                        trace_epoch(fresh, x, y, counts[j], epochs.base_share, sums[j], tile[j].state);
                        resolve_guides(i, sums[j], tile[j].state);
                        tile_samples += epochs.base + counts[j];
                    });
                    total_samples.fetch_add(tile_samples, std::memory_order_relaxed);
                }
            },
            config.num_threads);
    };
    trace_tiles();
    if (guided) {
        vis::freeze(cache.cells, scene.local_light_cats);
        cache.epoch = LU_ADAPTIVE_REFINEMENT;
        trace_tiles();
    }
    if constexpr (Adaptive) return total_samples.load(std::memory_order_relaxed);
    return uint64_t(film.beauty.pixel_count()) * config.spp;
}

template <bool Nested>
AovBuffers render_pathtracer(const AccelScene& accel, const RenderConfig& config, AdaptiveStats* stats) {
    const auto& camera = accel.scene().camera;
    AovBuffers film(camera.width, camera.height, config.output_aovs, config.integrator == IntegratorKind::Adaptive);
    if (stats) *stats = {};
    if (!config.spp || !config.max_depth || film.beauty.empty()) return film;
    const AdaptiveEpochs epochs(config);
    const auto samples = epochs.capacity ? render_tiles<true, Nested>(accel, config, film, epochs)
                                         : render_tiles<false, Nested>(accel, config, film, epochs);
    if (stats) {
        stats->total_samples = samples;
        stats->avg_spp = double(samples) / double(film.beauty.pixel_count());
    }
    return film;
}

} // namespace

AovBuffers render_pathtracer_cpu(const AccelScene& accel, const RenderConfig& config, AdaptiveStats* stats) {
    if (config.path_filter == PathFilter::NestedEye) return render_pathtracer<true>(accel, config, stats);
    return render_pathtracer<false>(accel, config, stats);
}

AovBuffers render_cpu(const AccelScene& accel, const RenderConfig& config, AdaptiveStats* stats) {
    switch (config.integrator) {
    case IntegratorKind::Adaptive:
        if (scene_eligible_for_nested_bidirectional(accel.scene(), config))
            return detail::render_nested_cpu(accel, config, stats);
        [[fallthrough]];
    case IntegratorKind::Normals:
    case IntegratorKind::Albedo:
    case IntegratorKind::Depth:
    case IntegratorKind::BvhCost:
        return render_pathtracer<false>(accel, config, stats);
    case IntegratorKind::BDPT:
        return render_bdpt_cpu(accel, config);
    case IntegratorKind::LightTracer:
        return render_bdpt_cpu(accel, config, true);
    case IntegratorKind::MMLT:
        return render_mmlt_cpu(accel, config);
    case IntegratorKind::Hybrid:
        return render_hybrid_cpu(accel, config, stats);
    }
    std::unreachable();
}

} // namespace lucent
