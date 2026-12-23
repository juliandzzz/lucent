#include <lucent/render/integrator.hpp>

#include "bdpt_internal.hpp"

#include <lucent/core/thread_pool.hpp>
#include <lucent/render/bsdf.hpp>
#include <lucent/render/camera.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace lucent {

namespace detail {
float track_medium(const CompiledScene&, uint32_t, const Ray&, float start, float end, Sampler&, Color3f& weight,
                   MediumSamplePoint* hit, int channel) noexcept;
}

float sample_medium_segment(const CompiledScene&, uint32_t, const Ray&, float, Sampler&, Color3f& throughput,
                            Color3f& radiance) noexcept;

namespace {

enum class VertexType { Camera, Light, Surface, Medium };

// Forward and reverse distance densities for one edge, including all null boundaries.
// Heterogeneous pieces use a unit survival proxy in MIS only. Local mean extinction at a volume
// vertex is common to every split and cancels. Feeding noisy visibility into the power heuristic
// instead would correlate the weights with the shadow estimator and bias the sum.
struct FlightPdf {
    float forward = 1.0f, reverse = 1.0f;

    FlightPdf reversed() const { return {reverse, forward}; }

    static FlightPdf segment(Color3f extinction, Color3f tr, bool starts_in_volume, bool ends_in_volume) {
        const float survival = tr.average();
        const float collision = (extinction * tr).average();
        return {ends_in_volume ? collision : survival, starts_in_volume ? collision : survival};
    }

    void append(FlightPdf segment, float common = 1.0f) {
        forward *= segment.forward * common;
        reverse *= segment.reverse * common;
    }
};

struct PathVertex {
    VertexType type{};
    SurfaceHit hit{};
    Vec3f wo{}; // Toward the preceding vertex, or into the scene for an infinite light.
    Color3f beta{};
    float pdf_fwd = 0.0f; // Density here when sampled from the preceding vertex.
    float pdf_rev = 0.0f; // Density here when sampled from the following vertex.
    bool is_delta = false;
    bool is_specular_like = false;
    float gloss = 0;
    bool is_infinite_light = false;
    uint32_t light_idx = LU_INVALID_INDEX;
    std::optional<float> roughness{};
    uint32_t medium_idx = LU_INVALID_INDEX; // Medium on the side facing wo.
    FlightPdf flight{};                     // From the preceding walk vertex to this vertex.
};

using Subpath = std::span<const PathVertex>;

float area_pdf(float pdf, const PathVertex& source, const PathVertex& target, Vec3f wi) {
    if (target.is_infinite_light) return pdf;
    float projected = target.type == VertexType::Medium ? pdf : pdf * std::abs(dot(target.hit.geom_normal, wi));
    if (source.is_infinite_light) return projected;
    float d2 = length_squared(target.hit.position - source.hit.position);
    return d2 > 0.0f ? projected / d2 : 0.0f;
}

float disk_pdf(const CompiledScene& scene) {
    float radius = scene.world_bounds.is_empty() ? 1.0f : std::max(1e-3f, 0.5f * length(scene.world_bounds.diagonal()));
    return kInvPi / sqr(radius);
}

// BSDF values include the shading-frame cosine. The adjoint walk must preserve
// projected area measured with the geometric normal at both ends of a bounce.
float adjoint_cosine(const SurfaceHit& hit, Vec3f wo, Vec3f wi) {
    const auto& ns = hit.shading_frame.normal;
    const auto& ng = hit.geom_normal;
    if (ns == ng) return 1.0f;
    float denominator = dot(wo, ng) * dot(wi, ns);
    return denominator != 0.0f ? std::abs(dot(wo, ns) * dot(wi, ng) / denominator) : 0.0f;
}

BsdfEval scatter(const CompiledScene& scene, const PathVertex& v, Vec3f wo, Vec3f wi, TransportMode mode,
                 float wavelength_nm) {
    if (v.type == VertexType::Medium) {
        const auto& m = scene.media[v.medium_idx];
        const float cosine = dot(-wo, wi);
        const float p =
            m.cloud_params.x > 0 ? eval_mie_cloud_phase(cosine, m.cloud_params.x) : eval_hg_phase(cosine, m.g);
        return {Color3f{p}, p};
    }
    const auto& frame = v.hit.shading_frame;
    auto f = eval_bsdf(scene, v.hit, frame.to_local(wo), frame.to_local(wi), mode, wavelength_nm, v.roughness);
    if (mode == TransportMode::Importance) f.value *= adjoint_cosine(v.hit, wo, wi);
    return f;
}

// Alpha and ratio tracking share an auxiliary PCG in MMLT, never the primary stream.
struct WalkSamples {
    Sampler& auxiliary;
    const float* primary = nullptr;
    Color3f* volume_emission = nullptr;
    PathFilter filter = PathFilter::All;

    float next_1d() { return primary ? *primary++ : auxiliary.next_1d(); }
    Vec2f next_2d() { return primary ? Vec2f{next_1d(), next_1d()} : auxiliary.next_2d(); }
};

constexpr unsigned kMaxBoundaries = 16;

uint32_t medium_on_side(const CompiledScene& scene, const SurfaceHit& hit, Vec3f direction) {
    const auto& instance = scene.instances[hit.instance_idx];
    if (dot(hit.geom_normal, direction) < 0) return instance.interior_medium_idx;
    return instance.exterior_medium_idx != LU_INVALID_INDEX ? instance.exterior_medium_idx : scene.global_medium_idx;
}

uint32_t outgoing_medium(const CompiledScene& scene, const PathVertex& v, Vec3f wi) {
    const auto& hit = v.hit;
    if (!scene.media.empty() && v.type == VertexType::Surface &&
        dot(hit.geom_normal, v.wo) * dot(hit.geom_normal, wi) < 0 &&
        mmlt::has_medium_interface(scene.instances[hit.instance_idx]))
        return medium_on_side(scene, hit, wi);
    return v.medium_idx;
}

uint32_t initial_medium(const AccelScene& accel, Ray ray) {
    const auto& scene = accel.scene();
    if (scene.media.empty()) return LU_INVALID_INDEX;
    // A lens or emitter can start inside a bounded volume. Look through ordinary
    // geometry without consuming the path sampler, up to the first declared interface.
    ray.t_max = kInfinity;
    for (unsigned i = 0; i < kMaxBoundaries; ++i) {
        const auto hit = accel.intersect(ray);
        if (!hit.valid()) break;
        if (mmlt::has_medium_interface(scene.instances[hit.instance_idx])) return medium_on_side(scene, hit, -ray.dir);
        ray.t_min = hit.t + std::max(kEpsilon, hit.t * std::numeric_limits<float>::epsilon());
    }
    return scene.global_medium_idx;
}

Color3f attenuation(Color3f extinction, float distance) {
    Color3f tr;
    for (size_t i = 0; i < 3; ++i)
        tr[i] = extinction[i] > 0 ? std::exp(-extinction[i] * distance) : 1.0f;
    return tr;
}

float sample_free_flight(const GpuMedium& m, float end, float& r, bool from_medium, Color3f& beta, FlightPdf& flight,
                         Color3f& emission) {
    const Color3f scattering = from_gpu_color(m.sigma_s);
    const Color3f extinction = from_gpu_color(m.sigma_a) + scattering;
    const float x = 3.0f * r;
    const int channel = std::min(2, int(x));
    const float u = x - channel;
    const float rate = extinction[channel];
    const float t = rate > 0 ? -std::log1p(-u) / rate : kInfinity;
    const float distance = std::min(t, end);
    // The common exponential cancels in throughput, but not in MIS densities.
    const float minimum = std::min({extinction.r, extinction.g, extinction.b});
    const auto relative = attenuation(extinction - Color3f{minimum}, distance);
    const float common = minimum > 0 ? std::exp(-minimum * distance) : 1.0f;
    const auto density = FlightPdf::segment(extinction, relative, from_medium, t < end);
    if (!(density.forward > 0)) {
        beta = {};
        return kInfinity;
    }
    flight.append(density, common);
    if (t < end) {
        emission += beta * relative * from_gpu_color(m.emission) / density.forward;
        beta *= relative * scattering / density.forward;
        return t;
    }
    if (extinction.is_black() && std::isfinite(end)) emission += beta * from_gpu_color(m.emission) * end;
    beta *= relative / density.forward;
    // Conditional on survival, the residual variate is uniform for the next piece.
    r = rate > 0 ? std::min(-std::expm1(-rate * (t - end)), kOneMinusEpsilon) : u;
    return kInfinity;
}

bool sample_edge(const AccelScene& accel, WalkSamples& rng, Ray ray, const PathVertex& source, PathVertex& target,
                 Color3f& beta, Color3f& emission) {
    const auto& scene = accel.scene();
    uint32_t medium = outgoing_medium(scene, source, ray.dir);
    // Flight is the first of four slots on every MMLT edge, even in vacuum.
    const float* slot = rng.primary ? rng.primary++ : nullptr;
    float r = -1.0f;
    target = {};
    for (unsigned piece = 0; piece <= kMaxBoundaries; ++piece) {
        auto hit = accel.intersect(ray, &rng.auxiliary);
        target.medium_idx = medium;
        if (medium < scene.media.size() && scene.media[medium].type != MEDIUM_NONE) {
            if (r < 0.0f) r = slot ? *slot : rng.next_1d();
            float t;
            if (scene.media[medium].type == MEDIUM_HOMOGENEOUS) {
                const bool from_medium = piece == 0 && source.type == VertexType::Medium;
                t = sample_free_flight(scene.media[medium], hit.t, r, from_medium, beta, target.flight, emission);
            } else {
                // One edge coordinate seeds arbitrarily many null collisions. On escape draw a
                // fresh residual for the next piece, including a possible homogeneous interface.
                Sampler tracking;
                tracking.seed_raw(static_cast<uint32_t>(r * 0x1p24f), piece + 2u);
                t = sample_medium_segment(scene, medium, ray, hit.t, tracking, beta, emission);
                r = tracking.next_1d();
            }
            if (beta.is_black() || !beta.is_finite()) return false;
            if (t < hit.t) {
                target.type = VertexType::Medium;
                target.hit.position = ray.at(t);
                return true;
            }
        }
        if (!hit.valid()) {
            target.type = VertexType::Light;
            target.is_infinite_light = true;
            target.light_idx = scene.env_light_idx;
            return true;
        }
        if (!hit.is_medium_boundary) {
            target.type = VertexType::Surface;
            target.hit = hit;
            target.light_idx = hit.light_idx;
            return true;
        }
        if (hit.position == ray.origin) return false;
        medium = medium_on_side(scene, hit, ray.dir);
        ray.origin = hit.position;
    }
    return false;
}

Subpath extend_path(const AccelScene& accel, WalkSamples rng, std::span<PathVertex> path, TransportMode mode, Ray ray,
                    Color3f beta, float pdf) {
    size_t count = 1;
    unsigned specular = 0;
    const auto& scene = accel.scene();
    bool camera = mode == TransportMode::Radiance;
    auto reverse_mode = camera ? TransportMode::Importance : TransportMode::Radiance;
    if (path.size() > 1) path.front().medium_idx = initial_medium(accel, ray);
    while (count < path.size() && !beta.is_black() && beta.is_finite()) {
        auto& prev = path[count - 1];
        auto& v = path[count];
        Color3f emission;
        const bool reached = sample_edge(accel, rng, ray, prev, v, beta, emission);
        // An absorbing collision may emit without producing a continuation vertex. MMLT
        // samples one depth, so only its last camera edge belongs to the selected s=0 path.
        specular += prev.is_specular_like;
        if (rng.volume_emission && (!rng.primary || count + 1 == path.size()) &&
            (rng.filter == PathFilter::All || (specular >= 2) == (rng.filter == PathFilter::HardOnly)))
            *rng.volume_emission += emission;
        if (!reached) break;
        if (v.is_infinite_light && (!camera || v.light_idx == LU_INVALID_INDEX)) break;
        ++count;
        v.wo = -ray.dir;
        v.beta = beta;
        v.pdf_fwd = area_pdf(pdf, prev, v, ray.dir);
        if (v.is_infinite_light) break;
        const auto& hit = v.hit;
        if (v.type == VertexType::Medium) {
            if (count == path.size()) break;
            const auto& m = scene.media[v.medium_idx];
            const auto wi = m.cloud_params.x > 0 ? sample_mie_cloud_phase(v.wo, m.cloud_params.x, rng.next_2d(), pdf)
                                                 : sample_hg_phase(v.wo, m.g, rng.next_2d(), pdf);
            if (rng.primary) ++rng.primary; // Reserve the unused BSDF component slot.
            prev.pdf_rev = area_pdf(pdf, v, prev, v.wo);
            ray = {hit.position, wi, kEpsilon, kInfinity, ray.time, ray.wavelength_nm};
            continue;
        }
        if (hit.material_idx < scene.materials.size()) {
            const auto& m = scene.materials[hit.material_idx];
            v.is_delta = is_delta_material(m);
            // Even the last vertex of a truncated walk can be interior after connection.
            if (m.type == MAT_ROUGH_CONDUCTOR || m.type == MAT_ROUGH_DIELECTRIC || m.type == MAT_IRIDESCENT)
                v.roughness = eval_bsdf_roughness(scene, hit);
            const float roughness = v.roughness.value_or(m.roughness);
            v.is_specular_like = v.is_delta || lu_specular_like(m.type, roughness);
            v.gloss = lu_nested_gloss(m.type, roughness);
        }
        if (count == path.size()) break;

        const auto& frame = hit.shading_frame;
        Vec2f u = rng.next_2d();
        auto sample =
            sample_bsdf(scene, hit, frame.to_local(v.wo), u, rng.next_1d(), mode, ray.wavelength_nm, v.roughness);
        if (!sample.is_valid()) break;
        Vec3f wi = normalize(frame.to_world(sample.wi));
        v.is_delta = sample.is_delta;
        v.is_specular_like |= v.is_delta;
        if (!v.is_delta) {
            float reverse = scatter(scene, v, wi, v.wo, reverse_mode, ray.wavelength_nm).pdf;
            prev.pdf_rev = area_pdf(reverse, v, prev, v.wo);
        }
        pdf = sample.pdf;
        beta *= sample.weight;
        if (!camera) beta *= adjoint_cosine(hit, v.wo, wi);
        ray = {hit.position, wi, kEpsilon, kInfinity, ray.time, ray.wavelength_nm};
    }
    return path.first(count);
}

Subpath generate_camera_subpath(const AccelScene& accel, WalkSamples rng, const CameraRaySample& camera,
                                std::span<PathVertex> path) {
    auto& lens = path.front();
    lens = {.type = VertexType::Camera};
    lens.hit.position = camera.ray.origin;
    lens.pdf_fwd = camera.pdf_pos;
    lens.beta = camera.weight;
    if (!camera.valid) return path.first(1);
    return extend_path(accel, rng, path, TransportMode::Radiance, camera.ray, camera.weight, camera.pdf_dir);
}

Subpath generate_light_subpath(const AccelScene& accel, WalkSamples rng, float time, float wavelength_nm,
                               std::span<PathVertex> path) {
    if (path.empty() || accel.scene().lights.empty()) return {};
    float select = rng.next_1d();
    Vec2f pos = rng.next_2d();
    auto e = sample_light_emission(accel.scene(), select, pos, rng.next_2d(), time);
    e.ray.wavelength_nm = wavelength_nm;
    if (!(e.pdf_pos > 0.0f && e.pdf_dir > 0.0f)) return {};
    auto& light = path.front();
    light = {.type = VertexType::Light};
    light.light_idx = e.light_idx;
    light.hit.position = e.ray.origin;
    light.hit.geom_normal = e.light_normal;
    light.is_delta = e.is_delta_pos || e.is_delta_dir;
    light.is_infinite_light = e.is_infinite;
    light.wo = e.ray.dir;
    light.beta = e.radiance / e.pdf_pos;
    // Infinite endpoints live in directional measure. The launch disk samples the first surface.
    light.pdf_fwd = e.is_infinite ? accel.scene().lights[e.light_idx].selection_prob * e.pdf_dir : e.pdf_pos;
    float cosine = e.is_infinite || e.is_delta_pos ? 1.0f : std::abs(dot(e.light_normal, e.ray.dir));
    return extend_path(accel, rng, path, TransportMode::Importance, e.ray, light.beta * (cosine / e.pdf_dir),
                       e.is_infinite ? disk_pdf(accel.scene()) : e.pdf_dir);
}

// Index the connected path from emitter to camera. Only the PDFs at the cut and its
// immediate neighbors depend on the new edge; the rest were cached by the walks.
struct ConnectedPath {
    const CompiledScene& scene;
    Subpath light;
    Subpath camera;
    float time;
    float wavelength_nm;
    FlightPdf connection{};

    const PathVertex& operator[](size_t i) const {
        return i < light.size() ? light[i] : camera[light.size() + camera.size() - 1 - i];
    }

    bool is_hard() const {
        // The emitter can be the last camera-walk surface (s=0); count by connected index.
        unsigned count = 0;
        for (size_t i = 1; i + 1 < light.size() + camera.size(); ++i) {
            if ((*this)[i].is_specular_like && ++count == 2) return true;
        }
        return false;
    }

    Vec3f direction(size_t from, size_t to) const {
        const auto& a = (*this)[from];
        const auto& b = (*this)[to];
        if (a.is_infinite_light) return a.wo;
        if (b.is_infinite_light) return -b.wo;
        return normalize(b.hit.position - a.hit.position);
    }

    // Orient every edge j-1 -> j from emitter to camera. Camera-walk edges
    // were sampled in the opposite direction and are stored on their arrivals.
    FlightPdf flight(size_t j) const {
        if (j < light.size()) return light[j].flight;
        if (j > light.size()) return camera[light.size() + camera.size() - j].flight.reversed();
        return connection;
    }

    float from_light(size_t i) const { return flight(i).forward * geometric_from_light(i); }
    float from_camera(size_t i) const { return flight(i + 1).reverse * geometric_from_camera(i); }

    float geometric_from_light(size_t i) const {
        const auto& src = (*this)[i - 1];
        const auto& dst = (*this)[i];
        if (i > 1 && src.is_delta) return 1.0f;
        if (i < light.size()) return dst.pdf_fwd;
        if (i > light.size() + 1) return dst.pdf_rev;
        Vec3f wi = direction(i - 1, i);
        float pdf;
        if (i == 1) {
            if (src.is_infinite_light)
                pdf = disk_pdf(scene);
            else if (scene.lights[src.light_idx].type == LIGHT_POINT)
                pdf = kInv4Pi;
            else
                pdf = std::max(0.0f, dot(src.hit.geom_normal, wi)) * kInvPi;
        } else {
            pdf = scatter(scene, src, direction(i - 1, i - 2), wi, TransportMode::Importance, wavelength_nm).pdf;
        }
        return area_pdf(pdf, src, dst, wi);
    }

    float geometric_from_camera(size_t i) const {
        const auto& src = (*this)[i + 1];
        const auto& dst = (*this)[i];
        if (src.is_delta) return 1.0f;
        if (i >= light.size()) return dst.pdf_fwd;
        if (i + 2 < light.size()) return dst.pdf_rev;
        Vec3f wi = direction(i + 1, i);
        float pdf;
        if (src.type == VertexType::Camera) {
            float pos;
            eval_camera_pdf(scene, Ray{src.hit.position, wi, kEpsilon, kInfinity, time, wavelength_nm}, pos, pdf);
        } else {
            pdf = scatter(scene, src, direction(i + 1, i + 2), wi, TransportMode::Radiance, wavelength_nm).pdf;
        }
        return area_pdf(pdf, src, dst, wi);
    }

    // Mesh and infinite light endpoints have the same marginal under direct and
    // emission sampling. Rectangles and spheres use solid-angle proposals for NEE
    // but launch photons uniformly in local area, including at animated scales.
    float emission_pdf(const GpuLight& emitter, float direct) const {
        const auto& source = (*this)[0];
        if (light.size() >= 2 || (light.size() == 1 && camera.size() == 1)) return source.pdf_fwd;
        if (emitter.type != LIGHT_AREA_RECT && emitter.type != LIGHT_AREA_SPHERE) return direct;
        auto tr = scene.instance_transform(emitter.instance_idx, time);
        bool sphere = emitter.type == LIGHT_AREA_SPHERE;
        auto n = sphere ? normalize(tr.inverse_point(source.hit.position)) : Vec3f{0, 0, 1};
        auto frame = Frame::from_normal(n);
        float scale = length(cross(tr.apply_vector(frame.tangent), tr.apply_vector(frame.bitangent)));
        return emitter.selection_prob * (sphere ? kInv4Pi : 0.25f) / scale;
    }

    float mis_weight() const {
        size_t s = light.size();
        size_t n = s + camera.size() - 1;
        if (n == 1) {
            const auto& source = (*this)[0];
            const auto& emitter = scene.lights[source.light_idx];
            if (source.is_infinite_light || emitter.type == LIGHT_POINT) return 1.0f;
            const double hit = from_camera(0);
            double direct = 0.0;
            if (emitter.type == LIGHT_AREA_MESH) {
                Vec3f wi = direction(1, 0);
                float pdf = eval_light_direct_pdf(scene, source.light_idx, (*this)[1].hit.position, source.hit.position,
                                                  source.hit.geom_normal, wi, time);
                direct = area_pdf(pdf, (*this)[1], source, wi);
            }
            const double emit = emission_pdf(emitter, static_cast<float>(direct));
            const double chosen = s == 0 ? hit : emit;
            const double other = s == 0 ? emit : hit;
            if (!(chosen > 0.0)) return 0.0f;
            const double r = other / chosen;
            return static_cast<float>(1.0 / (1.0 + r * r));
        }
        const auto& source = (*this)[0];
        const auto& first = (*this)[1];
        const auto& emitter = scene.lights[source.light_idx];
        bool singular = emitter.type == LIGHT_POINT || emitter.type == LIGHT_DIRECTIONAL;
        float hit = singular ? 0.0f : from_camera(0);
        float direct = emitter.selection_prob;
        if (s == 1)
            direct = source.pdf_fwd;
        else if (!singular) {
            Vec3f wi = direction(1, 0);
            float pdf = eval_light_direct_pdf(scene, source.light_idx, first.hit.position, source.hit.position,
                                              source.hit.geom_normal, wi, time);
            direct = area_pdf(pdf, first, source, wi);
        }
        float emission = emission_pdf(emitter, direct);

        // Veach power heuristic: move the split one vertex at a time in each direction.
        // A sampled delta has unit discrete density but neither adjacent split is legal.
        auto legal = [&](size_t k) { return !(*this)[k - 1].is_delta && !(*this)[k].is_delta; };
        double sum = 1.0;
        double ratio = 1.0;
        for (size_t k = s; k >= 2; --k) {
            ratio *= static_cast<double>(from_camera(k - 1)) / from_light(k - 1);
            if (k > 2 && legal(k - 1)) sum += ratio * ratio;
        }
        // NEE samples a conditional position (e.g. a visible sphere cap), not the
        // emission distribution. Factor this change out of the interior recurrence.
        double base = ratio / (s == 0 ? hit : s == 1 ? direct : emission);
        if (s != 0 && !singular) sum += (base * hit) * (base * hit);
        if (s != 1 && !first.is_delta) sum += (base * direct) * (base * direct);
        ratio = s < 2 ? base * emission : 1.0;
        for (size_t k = std::max<size_t>(1, s); k < n; ++k) {
            ratio *= static_cast<double>(from_light(k)) / from_camera(k);
            if (legal(k + 1)) sum += ratio * ratio;
        }
        return static_cast<float>(1.0 / sum);
    }
};

bool clip_to_grid(const GpuMedium& medium, const Ray& ray, float& start, float& end) noexcept {
    const Vec3f lo = from_gpu_vec3(medium.bounds_min), hi = from_gpu_vec3(medium.bounds_max);
    for (int i = 0; i < 3; ++i) {
        if (ray.dir[i] == 0) {
            if (ray.origin[i] < lo[i] || ray.origin[i] > hi[i]) return false;
        } else {
            const float a = (lo[i] - ray.origin[i]) / ray.dir[i];
            const float b = (hi[i] - ray.origin[i]) / ray.dir[i];
            start = std::max(start, std::min(a, b));
            end = std::min(end, std::max(a, b));
        }
    }
    return start < end;
}

Color3f connection_transmittance(const AccelScene& accel, Sampler& rng, Ray ray, const PathVertex& source,
                                 const PathVertex& target, FlightPdf& flight) {
    const auto& scene = accel.scene();
    float remaining = ray.t_max;
    ray.t_max -= kShadowEpsilon;
    if (ray.t_max <= ray.t_min) return {};
    if (scene.media.empty()) return accel.occluded(ray, &rng) ? Color3f{} : Color3f::white();

    uint32_t medium =
        source.type == VertexType::Light ? initial_medium(accel, ray) : outgoing_medium(scene, source, ray.dir);
    Color3f tr = Color3f::white();
    for (unsigned piece = 0; piece <= kMaxBoundaries; ++piece) {
        auto hit = accel.intersect(ray, &rng);
        if (hit.valid() && !hit.is_medium_boundary) return {};
        if (medium < scene.media.size() && scene.media[medium].type == MEDIUM_HOMOGENEOUS) {
            const auto& m = scene.media[medium];
            const auto extinction = from_gpu_color(m.sigma_s) + from_gpu_color(m.sigma_a);
            // Shorten visibility queries, never the physical distance in Beer attenuation.
            const auto segment = attenuation(extinction, hit.valid() ? hit.t : remaining);
            tr *= segment;
            if (tr.is_black()) return {};
            flight.append(FlightPdf::segment(extinction, segment, piece == 0 && source.type == VertexType::Medium,
                                             !hit.valid() && target.type == VertexType::Medium));
        } else if (medium < scene.media.size() && scene.media[medium].type > MEDIUM_HOMOGENEOUS) {
            const auto& m = scene.media[medium];
            float start = 0, end = hit.valid() ? hit.t : remaining;
            if (m.sigma_s.w > 0 && clip_to_grid(m, ray, start, end)) {
                detail::track_medium(scene, medium, ray, start, end, rng, tr, nullptr, 0);
                if (tr.is_black()) return {};
            }
        }
        if (!hit.valid()) return tr;
        if (hit.position == ray.origin) return {};
        medium = medium_on_side(scene, hit, ray.dir);
        remaining -= hit.t;
        ray.origin = hit.position;
        ray.t_max = remaining - kShadowEpsilon;
    }
    return {};
}

Color3f connect_bdpt(const AccelScene& accel, WalkSamples rng, float time, float wavelength_nm, size_t s, Subpath light,
                     Subpath camera, bool light_tracer_only, PathFilter filter, Vec2f& raster, float b_tilde) {
    const auto& scene = accel.scene();
    const auto& c = camera.back();
    PathVertex endpoint;
    Color3f value;
    Ray shadow{};
    shadow.time = time;
    shadow.wavelength_nm = wavelength_nm;
    if (s == 0) {
        if (c.light_idx == LU_INVALID_INDEX) return {};
        if (light_tracer_only && !c.is_infinite_light) return {};
        value = c.beta * (c.is_infinite_light
                              ? eval_envmap(scene, -c.wo)
                              : eval_area_light_emission(scene, c.light_idx, c.hit.uv, c.hit.geom_normal, c.wo));
    } else if (s == 1 && camera.size() == 1) {
        light = light.first(1);
        const auto& l = light[0];
        if (l.is_infinite_light) return {};
        const auto ltype = scene.lights[l.light_idx].type;
        if (ltype == LIGHT_POINT && scene.camera.type == CAM_PERSPECTIVE) return {};
        auto lens = sample_camera_wi(scene, l.hit.position, rng.next_2d(), time, wavelength_nm);
        if (!lens.valid) return {};
        if (ltype == LIGHT_POINT) {
            value = l.beta * lens.weight;
        } else {
            float cos_l = dot(l.hit.geom_normal, lens.wi);
            if (cos_l <= 0.0f) return {};
            value = l.beta * cos_l * lens.weight;
        }
        shadow.origin = l.hit.position;
        shadow.dir = lens.wi;
        shadow.t_max = lens.distance;
        raster = lens.raster_pos;
        endpoint.type = VertexType::Camera;
        endpoint.hit.position = lens.lens_pos;
        camera = {&endpoint, 1};
    } else if (s == 1) {
        if (scene.lights.empty() || c.is_delta || (c.type != VertexType::Surface && c.type != VertexType::Medium))
            return {};
        float select = rng.next_1d();
        auto d = sample_light_direct(scene, c.hit.position, select, rng.next_2d(), time);
        if (!(d.pdf > 0.0f) || d.weight.is_black()) return {};
        auto f = scatter(scene, c, c.wo, d.wi, TransportMode::Radiance, wavelength_nm);
        value = c.beta * f.value * d.weight;
        shadow.origin = c.hit.position;
        shadow.dir = d.wi;
        shadow.t_max = d.distance;
        endpoint.type = VertexType::Light;
        endpoint.hit.position = d.light_pos;
        endpoint.hit.geom_normal = d.light_normal;
        endpoint.wo = -d.wi;
        endpoint.is_delta = d.is_delta;
        endpoint.light_idx = d.light_idx;
        endpoint.is_infinite_light = d.distance == kInfinity;
        endpoint.pdf_fwd = d.is_delta ? d.pdf : area_pdf(d.pdf, c, endpoint, d.wi);
        light = {&endpoint, 1};
    } else {
        light = light.first(s);
        const auto& l = light.back();
        if (l.is_delta) return {};
        shadow.origin = l.hit.position;
        if (camera.size() == 1) {
            auto lens = sample_camera_wi(scene, l.hit.position, rng.next_2d(), time, wavelength_nm);
            if (!lens.valid) return {};
            shadow.dir = lens.wi;
            shadow.t_max = lens.distance;
            value =
                l.beta * scatter(scene, l, l.wo, lens.wi, TransportMode::Importance, wavelength_nm).value * lens.weight;
            raster = lens.raster_pos;
            endpoint.type = VertexType::Camera;
            endpoint.hit.position = lens.lens_pos;
            camera = {&endpoint, 1};
        } else {
            if (c.is_delta || (c.type != VertexType::Surface && c.type != VertexType::Medium)) return {};
            Vec3f d = c.hit.position - l.hit.position;
            float d2 = length_squared(d);
            if (d2 <= sqr(kEpsilon)) return {};
            float dist = std::sqrt(d2);
            shadow.dir = d / dist;
            shadow.t_max = dist;
            auto fl = scatter(scene, l, l.wo, shadow.dir, TransportMode::Importance, wavelength_nm);
            auto fc = scatter(scene, c, c.wo, -shadow.dir, TransportMode::Radiance, wavelength_nm);
            // Surface BSDFs include their cosine. Volume phase functions have none.
            value = l.beta * fl.value * fc.value * c.beta / d2;
        }
    }
    if (value.is_black() || !value.is_finite()) return {};
    ConnectedPath path{scene, light, camera, time, wavelength_nm};

    if (s > 0) {
        // NEE traces camera -> light, opposite the orientation used by MIS.
        const bool nee = s == 1 && camera.size() > 1;
        const auto& src = nee ? camera.back() : light.back();
        const auto& dst = nee ? light.back() : camera.back();
        value *= connection_transmittance(accel, rng.auxiliary, shadow, src, dst, path.connection);
        if (value.is_black()) return {};
        if (nee) path.connection = path.connection.reversed();
    }
    // Filter after visibility so both classes advance the same stochastic shadow stream.
    if ((filter == PathFilter::SmoothOnly || filter == PathFilter::HardOnly) &&
        path.is_hard() != (filter == PathFilter::HardOnly))
        return {};
    if (light_tracer_only) return value;
    value *= path.mis_weight();
    if (filter == PathFilter::NestedBdpt || filter == PathFilter::NestedMmlt) {
        const auto vertices = uint32_t(light.size() + camera.size());
        float gloss = 0;
        for (uint32_t i = 1; i + 1 < vertices; ++i)
            gloss = std::max(gloss, path[i].gloss);
        value *= lu_nested_share(uint32_t(filter), gloss, vertices, value.luminance(), b_tilde);
    }
    return value;
}

Color3f clamp_sample(Color3f c, float limit) {
    if (!c.is_finite()) return {};
    float y = c.luminance();
    return limit > 0.0f && y > limit ? c * (limit / y) : c;
}

} // namespace

detail::MmltContribution detail::evaluate_mmlt_strategy(const AccelScene& accel, uint32_t depth, uint32_t strategies,
                                                        const MmltSamples& u, PathFilter filter, float b_tilde) {
    const auto& scene = accel.scene();
    const auto& cam = scene.camera;
    const auto s = std::min(strategies - 1, static_cast<uint32_t>(u[140] * strategies));
    const auto t = depth + 2 - s;
    const float wavelength = scene.has_spectral_features ? lerp(380.0f, 750.0f, u[5]) : 0.0f;
    const float time = lerp(cam.shutter_open, cam.shutter_close, u[4]);
    Vec2f raster{u[0] * cam.width, u[1] * cam.height};
    Sampler auxiliary;
    auxiliary.seed_raw(static_cast<uint32_t>(u[71] * 16777216.0f));

    std::array<PathVertex, mmlt::max_depths + 1> vertices;
    auto storage = std::span(vertices);
    // A lens connection samples its own raster position, independent of the primary ray.
    Color3f value;
    Subpath camera = storage.first(1);
    if (t > 1) {
        auto ray = generate_camera_ray(scene, raster, {u[2], u[3]}, u[4], wavelength, u[6]);
        camera = generate_camera_subpath(accel, {auxiliary, u.data() + 7, s == 0 ? &value : nullptr, filter}, ray,
                                         storage.first(t));
        if (camera.size() != t && s != 0) return {};
    }
    Subpath light;
    if (s >= 2 || t == 1) {
        light = generate_light_subpath(accel, {auxiliary, u.data() + 72}, time, wavelength, storage.subspan(t, s));
        if (light.size() != s) return {};
    }

    // NEE (s=1, t>1) draws a fresh light pick followed by UV. A lens only needs UV.
    WalkSamples connection{auxiliary, u.data() + (t == 1 ? 142 : 141)};
    if (camera.size() == t)
        value += connect_bdpt(accel, connection, time, wavelength, s, light, camera, false, filter, raster, b_tilde);
    if (value.is_black() || !(raster.x >= 0 && raster.x < cam.width && raster.y >= 0 && raster.y < cam.height))
        return {};
    value *= static_cast<float>(strategies);
    if (scene.has_spectral_features) value *= wavelength_to_rgb(wavelength);
    const float intensity = scene.has_spectral_features ? (value.r + value.g + value.b) / 3.0f : value.luminance();
    if (!value.is_finite() || !(intensity > 0) || !std::isfinite(intensity)) return {};
    const size_t pixel = static_cast<size_t>(raster.y) * cam.width + static_cast<size_t>(raster.x);
    return {pixel, value, intensity};
}

AovBuffers render_bdpt_cpu(const AccelScene& accel, const RenderConfig& config, bool light_tracer_only) {
    const auto& scene = accel.scene();
    const auto width = scene.camera.width, height = scene.camera.height;
    AovBuffers result(width, height, config.output_aovs);
    if (!config.spp || !config.max_depth || result.beauty.empty()) return result;
    std::vector<std::atomic<float>> splats(3 * result.beauty.pixel_count());
    const float inv_spp = 1.0f / static_cast<float>(config.spp);
    const size_t depth = config.max_depth;
    parallel_for_tiles(
        width, height, 8,
        [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t) {
            Sampler rng(config.sampler, config.seed, config.spp, config.sobol_blue_noise);
            Sampler light_rng(config.sampler, lu_bdpt_light_seed(config.seed), config.spp, false);
            std::vector<PathVertex> camera_storage(light_tracer_only ? 2 : depth + 1), light_storage(depth);
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    Color3f beauty, albedo, normal;
                    const Vec2i pixel_id{static_cast<int32_t>(x), static_cast<int32_t>(y)};
                    for (uint32_t i = 0; i < config.spp; ++i) {
                        rng.start_pixel_sample(pixel_id, i);
                        light_rng.start_pixel_sample(pixel_id, i);
                        Vec2f pixel = Vec2f{static_cast<float>(x), static_cast<float>(y)} + rng.next_2d();
                        Vec2f lens = rng.next_2d();
                        float shutter = rng.next_1d();
                        const float wavelength_nm = scene.has_spectral_features ? lerp(380.f, 750.f, rng.next_1d()) : 0;
                        const auto sensitivity =
                            wavelength_nm > 0 ? wavelength_to_rgb(wavelength_nm) : Color3f::white();
                        const float ghost = scene.camera.ghost_intensity > 0 ? rng.next_1d() : 0.5f;
                        auto ray = generate_camera_ray(scene, pixel, lens, shutter, wavelength_nm, ghost);
                        float time = lerp(scene.camera.shutter_open, scene.camera.shutter_close, shutter);
                        Color3f sample;
                        auto camera = generate_camera_subpath(accel, {rng, nullptr, &sample, config.path_filter}, ray,
                                                              camera_storage);
                        if (config.output_aovs && camera.size() > 1 && camera[1].type == VertexType::Surface) {
                            const auto& hit = camera[1].hit;
                            albedo += eval_bsdf_albedo(scene, hit);
                            Vec3f n = hit.shading_frame.normal;
                            normal += Color3f{n.x, n.y, n.z};
                        }
                        auto light = generate_light_subpath(accel, {light_rng}, time, wavelength_nm, light_storage);
                        Vec2f raster;
                        for (size_t s = 1; s <= light.size(); ++s) {
                            Color3f value =
                                connect_bdpt(accel, {light_rng}, time, wavelength_nm, s, light, camera.first(1),
                                             light_tracer_only, config.path_filter, raster, config.nested_b_tilde);
                            if (value.is_black()) continue;
                            if (raster.x < 0.0f || raster.y < 0.0f) continue;
                            size_t rx = static_cast<size_t>(raster.x), ry = static_cast<size_t>(raster.y);
                            if (rx >= width || ry >= height) continue;
                            size_t index = ry * width + rx;
                            value = clamp_sample(value, config.firefly_clamp) * sensitivity;
                            for (size_t k = 0; k < 3; ++k)
                                atomic_add_float(splats[3 * index + k], value[k]);
                        }

                        for (size_t t = 2; t <= camera.size(); ++t) {
                            auto eye = camera.first(t);
                            sample += connect_bdpt(accel, {rng}, time, wavelength_nm, 0, {}, eye, light_tracer_only,
                                                   config.path_filter, raster, config.nested_b_tilde);
                            if (light_tracer_only || t > depth) continue;
                            // NEE uses a fresh light even when the independent emission sample failed.
                            sample += connect_bdpt(accel, {rng}, time, wavelength_nm, 1, {}, eye, false,
                                                   config.path_filter, raster, config.nested_b_tilde);
                            for (size_t s = 2; s <= light.size() && s + t <= depth + 1; ++s) {
                                sample += connect_bdpt(accel, {rng}, time, wavelength_nm, s, light, eye, false,
                                                       config.path_filter, raster, config.nested_b_tilde);
                            }
                        }
                        beauty += clamp_sample(sample, config.firefly_clamp) * sensitivity;
                    }
                    result.beauty.at(x, y) = beauty * inv_spp;
                    if (config.output_aovs) {
                        result.albedo.at(x, y) = albedo * inv_spp;
                        result.normal.at(x, y) = normal * inv_spp;
                    }
                }
            }
        },
        config.num_threads);

    // Camera importance is normalized over the whole raster. A pass launches W*H
    // light paths, so the per-pixel splat sum needs only the reciprocal pass count.
    for (size_t i = 0; i < result.beauty.pixel_count(); ++i) {
        for (size_t k = 0; k < 3; ++k) {
            result.beauty.pixels()[i][k] += splats[3 * i + k].load(std::memory_order_relaxed) * inv_spp;
        }
    }
    return result;
}

} // namespace lucent
