#include <lucent/scene/scene.hpp>
#include <lucent/core/warp.hpp>

namespace lucent {
namespace {

Color3f intensity(const CompiledScene& s, const GpuLight& l, Vec2f uv) noexcept {
    auto le = from_gpu_color(l.radiance);
    return l.tex_idx == LU_INVALID_INDEX ? le : le * eval_texture(s, l.tex_idx, uv);
}

// Mixture in solid angle: even the ground needs support for light tracing.
constexpr float sun_prob = 0.4f, sky_prob = 0.5f, ground_prob = 1 - sun_prob - sky_prob;

float solar_cap(const GpuLight& l) noexcept {
    // 1 - cos(radius) without cancellation for small apparent solar disks.
    return 2 * sqr(std::sin(0.5f * std::clamp(l.dir_power.w, 1e-6f, kHalfPi)));
}

bool in_sun(const GpuLight& l, Vec3f d) noexcept {
    return length_squared(d - from_gpu_vec3(l.dir_power)) <= 2 * solar_cap(l);
}

float sky_pdf(const GpuLight& l, Vec3f d) noexcept {
    float density = d.y >= 0 ? sky_prob : ground_prob;
    if (in_sun(l, d)) density += sun_prob / solar_cap(l);
    return kInv2Pi * density;
}

Vec3f sky_direction(const GpuLight& l, Vec2f u) noexcept {
    const float phi = kTwoPi * u.y;
    if (u.x < sun_prob) {
        float h = solar_cap(l) * (u.x / sun_prob);
        float r = safe_sqrt(h * (2 - h));
        return Frame::from_normal(from_gpu_vec3(l.dir_power)).to_world({r * std::cos(phi), r * std::sin(phi), 1 - h});
    }
    float y = u.x < sun_prob + sky_prob ? (u.x - sun_prob) / sky_prob : (u.x - 1) / ground_prob;
    float r = safe_sqrt(1 - y * y);
    return {r * std::cos(phi), y, r * std::sin(phi)};
}

bool is_environment(const GpuLight& l) noexcept { return l.type == LIGHT_ENVIRONMENT || l.type == LIGHT_PHYSICAL_SKY; }

Vec3f environment_direction(const CompiledScene& s, Vec2f u) noexcept {
    const auto& l = s.lights[s.env_light_idx];
    if (l.type == LIGHT_PHYSICAL_SKY) return sky_direction(l, u);
    if (s.env_dist.empty()) return warp::square_to_uniform_sphere(u);
    auto uv = s.env_dist.sample_continuous(u);
    uv.y = std::clamp(uv.y, 1e-6f, 1 - 1e-6f);
    return warp::equirect_uv_to_direction(uv);
}

struct AreaPoint {
    Vec3f p, n;
    Vec2f uv;
};

// Ureña et al., 2013: spherical rectangle inversion. Integrating out Y gives
// F(X) = asin(b0*c) + asin(b1*c), c = X/sqrt(X^2+Z^2). Double precision
// avoids subtractive cancellation when the shading point is far off axis.
struct SphQuad {
    double x0, y0, x1, y1, z, b0, b1, start, omega = 0;

    SphQuad(const Transform& tr, Vec3f ref) noexcept {
        Vec3f corner = tr.apply_point({-1, -1, 0});
        Vec3f dx = tr.apply_vector({2, 0, 0});
        Vec3f dy = tr.apply_vector({0, 2, 0});
        auto x = normalize(dx), y = normalize(dy);
        if (std::abs(dot(x, y)) > 1e-5f) return;
        auto d = corner - ref;
        x0 = dot(d, x);
        x1 = x0 + length(dx);
        y0 = dot(d, y);
        y1 = y0 + length(dy);
        z = std::abs(dot(d, cross(x, y)));
        if (z < 1e-8 || x1 <= x0 || y1 <= y0) return;
        b0 = -y0 / std::hypot(y0, z);
        b1 = y1 / std::hypot(y1, z);
        auto integral = [&](double t) {
            double c = t / std::hypot(t, z);
            return std::asin(b0 * c) + std::asin(b1 * c);
        };
        start = integral(x0);
        omega = integral(x1) - start;
        if (!(omega > 1e-9)) omega = 0;
    }

    Vec2f sample(Vec2f u) const noexcept {
        if (!omega) return u;
        double a = start + omega * u.x;
        double f = b1 + b0 * std::cos(a), s = std::sin(a);
        double x = std::clamp(z * s / std::sqrt(std::max(1e-30, f * f + (b0 * b0 - 1) * s * s)), x0, x1);
        double d = std::hypot(x, z);
        double h = std::lerp(y0 / std::hypot(d, y0), y1 / std::hypot(d, y1), double(u.y));
        double y = std::clamp(h * d / std::sqrt(std::max(1e-30, 1 - h * h)), y0, y1);
        return {float((x - x0) / (x1 - x0)), float((y - y0) / (y1 - y0))};
    }
};

struct Sphere {
    Vec3f center;
    float radius;
    bool round;

    explicit Sphere(const Transform& tr) noexcept
        : center(tr.apply_point({})), radius(length(tr.apply_vector({1, 0, 0}))) {
        auto x = tr.apply_vector({1, 0, 0}), y = tr.apply_vector({0, 1, 0}), z = tr.apply_vector({0, 0, 1});
        float eps = 1e-5f * sqr(radius);
        round = std::abs(length_squared(y) - sqr(radius)) < eps && std::abs(length_squared(z) - sqr(radius)) < eps &&
                std::abs(dot(x, y)) < eps && std::abs(dot(x, z)) < eps && std::abs(dot(y, z)) < eps;
    }

    // Stable 1-cos(thetaMax); a negative value denotes an interior reference.
    float cap(Vec3f ref) const noexcept {
        float d2 = length_squared(center - ref);
        if (d2 < sqr(radius)) return -1;
        float s2 = sqr(radius) / d2;
        return s2 / (1 + safe_sqrt(1 - s2));
    }

    AreaPoint sample(const Transform& tr, Vec3f ref, Vec2f u) const noexcept {
        float width = cap(ref);
        Vec3f d = center - ref, wi;
        if (width < 0)
            wi = warp::square_to_uniform_sphere(u);
        else {
            float h = u.x * width, sine = safe_sqrt(h * (2 - h));
            wi = Frame::from_normal(d).to_world({sine * std::cos(kTwoPi * u.y), sine * std::sin(kTwoPi * u.y), 1 - h});
        }
        float projection = dot(wi, d);
        float dt = safe_sqrt(sqr(radius) - length_squared(cross(wi, d)));
        float t = projection + (width < 0 ? dt : -dt);
        Vec3f p = ref + t * wi;
        return {p, normalize(p - center), warp::direction_to_equirect_uv(normalize(tr.inverse_point(p)))};
    }
};

float area_scale(const Transform& tr, Vec3f n) noexcept {
    auto f = Frame::from_normal(n);
    return length(cross(tr.apply_vector(f.tangent), tr.apply_vector(f.bitangent)));
}

bool resizing(const CompiledScene& s, const GpuLight& l) noexcept {
    auto idx = s.instances[l.instance_idx].animated_idx;
    if (idx == LU_INVALID_INDEX) return false;
    const auto& a = s.animated_transforms[idx];
    return from_gpu_vec3(a.s0) != from_gpu_vec3(a.s1);
}

float triangle_area(const CompiledScene& s, const Transform& tr, uint32_t i) noexcept {
    const auto& t = s.triangles[i];
    auto v = [&](uint32_t j) { return from_gpu_vec3(s.vertices[j].pos_u); };
    return 0.5f * length(cross(tr.apply_vector(v(t.i1) - v(t.i0)), tr.apply_vector(v(t.i2) - v(t.i0))));
}

float mesh_area(const CompiledScene& s, const GpuLight& l, const Transform& tr) noexcept {
    if (!resizing(s, l)) return l.area;
    double area = 0;
    for (uint32_t i = 0; i < l.tri_count; ++i)
        area += triangle_area(s, tr, l.tri_offset + i);
    return float(area);
}

AreaPoint sample_area(const CompiledScene& s, const GpuLight& l, const Transform& tr, Vec2f u, float& pdf) noexcept {
    if (l.type == LIGHT_AREA_RECT) {
        pdf = 1 / (4 * area_scale(tr, {0, 0, 1}));
        return {tr.apply_point({2 * u.x - 1, 2 * u.y - 1, 0}), tr.apply_normal({0, 0, 1}), u};
    }
    if (l.type == LIGHT_AREA_SPHERE) {
        auto n = warp::square_to_uniform_sphere(u);
        pdf = kInv4Pi / area_scale(tr, n);
        return {tr.apply_point(n), tr.apply_normal(n), warp::direction_to_equirect_uv(n)};
    }
    u.x = std::clamp(u.x, 0.f, kOneMinusEpsilon);
    uint32_t idx = 0;
    if (!resizing(s, l)) {
        auto first = s.mesh_light_cdfs.begin() + l.cdf_offset;
        idx = std::upper_bound(first, first + l.tri_count + 1, u.x) - first - 1;
        u.x = (u.x - first[idx]) / (first[idx + 1] - first[idx]);
        pdf = 1 / l.area;
    } else {
        // Non-rigid motion changes the relative triangle areas after compilation.
        float area = mesh_area(s, l, tr);
        pdf = 1 / area;
        double target = u.x * double(area);
        for (; idx < l.tri_count; ++idx) {
            float a = triangle_area(s, tr, l.tri_offset + idx);
            if (target < a) {
                u.x = float(target / a);
                break;
            }
            target -= a;
        }
        if (idx == l.tri_count) return {};
    }
    const auto& t = s.triangles[l.tri_offset + idx];
    auto vertex = [&](uint32_t i) { return from_gpu_vec3(s.vertices[i].pos_u); };
    auto uv = [&](uint32_t i) { return Vec2f{s.vertices[i].pos_u.w, s.vertices[i].normal_v.w}; };
    float r = safe_sqrt(u.x), a = 1 - r, b = r * (1 - u.y), c = r * u.y;
    Vec3f p = vertex(t.i0), q = vertex(t.i1), v = vertex(t.i2);
    return {tr.apply_point(a * p + b * q + c * v), tr.apply_normal(cross(q - p, v - p)),
            a * uv(t.i0) + b * uv(t.i1) + c * uv(t.i2)};
}

} // namespace

Color3f eval_envmap(const CompiledScene& s, const Vec3f& dir) noexcept {
    if (s.env_light_idx >= s.lights.size()) return {};
    const auto& l = s.lights[s.env_light_idx];
    if (l.type == LIGHT_PHYSICAL_SKY) return eval_physical_sky(l, dir);
    return intensity(s, l, warp::direction_to_equirect_uv(dir)) * l.radiance.w;
}

// Conditional solid-angle density. Only direct-light PDFs include selection_prob.
float eval_envmap_pdf(const CompiledScene& s, const Vec3f& dir) noexcept {
    if (s.env_light_idx >= s.lights.size()) return 0;
    const auto& l = s.lights[s.env_light_idx];
    if (l.type == LIGHT_PHYSICAL_SKY) return sky_pdf(l, dir);
    if (s.env_dist.empty()) return kInv4Pi;
    float sin_theta = std::hypot(dir.x, dir.z);
    return sin_theta > 0 ? s.env_dist.pdf(warp::direction_to_equirect_uv(dir)) / (2 * kPi * kPi * sin_theta) : 0;
}

Color3f eval_area_light_emission(const CompiledScene& s, uint32_t id, Vec2f uv, const Vec3f& n,
                                 const Vec3f& wo) noexcept {
    if (id >= s.lights.size() || dot(n, wo) <= 0) return {};
    return intensity(s, s.lights[id], uv);
}

float eval_sky_local_pdf(const GpuLight& sky, const Vec3f& dir, float q_d, float q_u, float q_g) noexcept {
    float density = (dir.y >= 0.0f ? q_u : q_g) * kInv2Pi;
    if (in_sun(sky, dir)) density += q_d / (kTwoPi * solar_cap(sky));
    return density;
}

float eval_light_direct_pdf_cond(const CompiledScene& s, uint32_t id, const Vec3f& ref, const Vec3f& p, const Vec3f& n,
                                 const Vec3f& wi, float time) noexcept {
    if (id >= s.lights.size()) return 0;
    const auto& l = s.lights[id];
    if (is_environment(l)) return eval_envmap_pdf(s, wi);
    if (l.type == LIGHT_POINT || l.type == LIGHT_DIRECTIONAL) return 0;
    auto tr = s.instance_transform(l.instance_idx, time);
    float density;
    if (l.type == LIGHT_AREA_RECT) {
        SphQuad q(tr, ref);
        if (q.omega) return float(1.0 / q.omega);
        density = 1 / (4 * area_scale(tr, {0, 0, 1}));
    } else if (l.type == LIGHT_AREA_SPHERE) {
        Sphere sphere(tr);
        if (sphere.round) {
            float width = sphere.cap(ref);
            return width < 0 ? kInv4Pi : kInv2Pi / width;
        }
        density = kInv4Pi / area_scale(tr, normalize(tr.inverse_point(p)));
    } else
        density = 1 / mesh_area(s, l, tr);
    float cosine = std::abs(dot(wi, n));
    return cosine > 0 ? density * length_squared(p - ref) / cosine : 0;
}

float eval_light_direct_pdf(const CompiledScene& s, uint32_t id, const Vec3f& ref, const Vec3f& p, const Vec3f& n,
                            const Vec3f& wi, float time) noexcept {
    if (id >= s.lights.size()) return 0;
    return s.lights[id].selection_prob * eval_light_direct_pdf_cond(s, id, ref, p, n, wi, time);
}

LightDirectSample sample_light_direct_cat(const CompiledScene& s, uint32_t light_idx, uint32_t sky_sub, float cat_prob,
                                          float q_d, float q_u, float q_g, const Vec3f& ref, Vec2f u,
                                          float time) noexcept {
    LightDirectSample d{};
    if (light_idx >= s.lights.size() || !(cat_prob > 0.0f)) return d;
    d.light_idx = light_idx;
    const auto& l = s.lights[light_idx];
    d.pdf = cat_prob;
    if (l.type == LIGHT_PHYSICAL_SKY) {
        d.distance = kInfinity;
        const float phi = kTwoPi * u.y;
        if (sky_sub == 0u) {
            const float h = solar_cap(l) * u.x;
            const float r = safe_sqrt(h * (2.0f - h));
            d.wi = Frame::from_normal(from_gpu_vec3(l.dir_power))
                       .to_world({r * std::cos(phi), r * std::sin(phi), 1.0f - h});
        } else {
            // sky_sub == 1: upper [0, 1); sky_sub == 2: lower [-1, 0) strictly negative to match dir.y >= 0 split.
            const float y = (sky_sub == 1u) ? u.x : (u.x - 1.0f);
            const float r = safe_sqrt(1.0f - y * y);
            d.wi = {r * std::cos(phi), y, r * std::sin(phi)};
        }
        d.light_pos = ref + d.wi * 1e10f;
        d.radiance = eval_physical_sky(l, d.wi);
        d.pdf = eval_sky_local_pdf(l, d.wi, q_d, q_u, q_g);
    } else if (l.type == LIGHT_ENVIRONMENT || l.type == LIGHT_DIRECTIONAL) {
        d.distance = kInfinity;
        d.is_delta = l.type == LIGHT_DIRECTIONAL;
        d.wi = d.is_delta ? from_gpu_vec3(l.dir_power) : environment_direction(s, u);
        d.light_pos = ref + d.wi * 1e10f;
        d.radiance = d.is_delta ? from_gpu_color(l.radiance) : eval_envmap(s, d.wi);
        if (!d.is_delta) d.pdf *= eval_envmap_pdf(s, d.wi);
    } else if (l.type == LIGHT_POINT) {
        d.light_pos = from_gpu_vec3(l.position_radius);
        d.distance = length(d.light_pos - ref);
        if (!d.distance) return {};
        d.is_delta = true;
        d.wi = (d.light_pos - ref) / d.distance;
        d.radiance = from_gpu_color(l.radiance) * (kInv4Pi / sqr(d.distance));
    } else {
        auto tr = s.instance_transform(l.instance_idx, time);
        AreaPoint a{};
        float pdf_area = 0;
        if (l.type == LIGHT_AREA_RECT) {
            SphQuad q(tr, ref);
            a = sample_area(s, l, tr, q.sample(u), pdf_area);
            if (q.omega) {
                d.pdf /= q.omega;
                pdf_area = 0;
            }
        } else if (l.type == LIGHT_AREA_SPHERE && Sphere(tr).round) {
            Sphere sphere(tr);
            a = sphere.sample(tr, ref, u);
            float width = sphere.cap(ref);
            d.pdf *= width < 0 ? kInv4Pi : kInv2Pi / width;
        } else
            a = sample_area(s, l, tr, u, pdf_area);
        d.light_pos = a.p;
        d.light_normal = a.n;
        d.distance = length(a.p - ref);
        if (!d.distance) return {};
        d.wi = (a.p - ref) / d.distance;
        if (pdf_area > 0) {
            float cos = std::abs(dot(a.n, d.wi));
            if (!cos) return {};
            d.pdf *= pdf_area * sqr(d.distance) / cos;
        }
        d.radiance = eval_area_light_emission(s, d.light_idx, a.uv, a.n, -d.wi);
    }
    if (d.pdf > 0) d.weight = d.radiance / d.pdf;
    return d;
}

LightDirectSample sample_light_direct(const CompiledScene& s, const Vec3f& ref, float select, Vec2f u,
                                      float time) noexcept {
    if (s.lights.empty()) return {};
    const uint32_t light_idx = s.light_dist.sample_discrete(select);
    const auto& l = s.lights[light_idx];
    if (l.type == LIGHT_PHYSICAL_SKY) {
        LightDirectSample d{};
        d.light_idx = light_idx;
        d.distance = kInfinity;
        d.wi = sky_direction(l, u);
        d.light_pos = ref + d.wi * 1e10f;
        d.radiance = eval_physical_sky(l, d.wi);
        d.pdf = l.selection_prob * sky_pdf(l, d.wi);
        if (d.pdf > 0) d.weight = d.radiance / d.pdf;
        return d;
    }
    return sample_light_direct_cat(s, light_idx, 0u, l.selection_prob, 0.0f, 0.0f, 0.0f, ref, u, time);
}

LightEmitSample sample_light_emission(const CompiledScene& s, float select, Vec2f pos, Vec2f dir, float time) noexcept {
    LightEmitSample e{};
    if (s.lights.empty()) return e;
    e.light_idx = s.light_dist.sample_discrete(select);
    const auto& l = s.lights[e.light_idx];
    e.ray.time = time;
    e.pdf_pos = l.selection_prob;
    if (l.type == LIGHT_POINT) {
        e.ray.origin = from_gpu_vec3(l.position_radius);
        e.ray.dir = warp::square_to_uniform_sphere(dir);
        e.is_delta_pos = true;
        e.pdf_dir = kInv4Pi;
        e.radiance = from_gpu_color(l.radiance) * kInv4Pi;
    } else if (l.type == LIGHT_DIRECTIONAL || is_environment(l)) {
        e.is_infinite = true;
        e.is_delta_dir = l.type == LIGHT_DIRECTIONAL;
        auto wi = e.is_delta_dir ? from_gpu_vec3(l.dir_power) : environment_direction(s, dir);
        e.ray.dir = -wi;
        e.light_normal = -wi;
        e.pdf_dir = e.is_delta_dir ? 1 : eval_envmap_pdf(s, wi);
        e.radiance = e.is_delta_dir ? from_gpu_color(l.radiance) : eval_envmap(s, wi);
        const auto& b = s.world_bounds;
        float radius = b.is_empty() ? 1 : std::max(1e-3f, 0.5f * length(b.diagonal()));
        Vec2f q = warp::square_to_concentric_disk(pos);
        e.ray.origin =
            (b.is_empty() ? Vec3f{} : b.centroid()) + radius * Frame::from_normal(wi).to_world({q.x, q.y, 1});
        e.pdf_pos *= kInvPi / sqr(radius);
    } else {
        float pdf_area;
        auto a = sample_area(s, l, s.instance_transform(l.instance_idx, time), pos, pdf_area);
        e.ray.origin = a.p;
        e.light_normal = a.n;
        auto w = warp::square_to_cosine_hemisphere(dir);
        e.ray.dir = Frame::from_normal(a.n).to_world(w);
        e.pdf_pos *= pdf_area;
        e.pdf_dir = warp::cosine_hemisphere_pdf(w.z);
        e.radiance = intensity(s, l, a.uv);
    }
    return e;
}

Vec3f sample_env_direction(const CompiledScene& s, Vec2f u) noexcept {
    if (s.env_light_idx >= s.lights.size()) return warp::square_to_uniform_sphere(u);
    return environment_direction(s, u);
}

bool sample_area_light_surface(const CompiledScene& s, uint32_t light_idx, Vec2f u, float time, Vec3f& pos,
                               Vec3f& normal, Color3f& le, float& pdf_area) noexcept {
    if (light_idx >= s.lights.size()) return false;
    const auto& l = s.lights[light_idx];
    const auto a = sample_area(s, l, s.instance_transform(l.instance_idx, time), u, pdf_area);
    if (!(pdf_area > 0.0f)) return false;
    pos = a.p;
    normal = a.n;
    le = intensity(s, l, a.uv);
    return true;
}

Color3f eval_physical_sky(const GpuLight& sky, const Vec3f& dir) noexcept {
    const Vec3f sun = from_gpu_vec3(sky.dir_power);
    const float mu = std::clamp(dot(dir, sun), -1.f, 1.f);
    const Color3f sunlight = from_gpu_color(sky.radiance) * sky.position_radius.w;
    const Color3f irradiance = sunlight * (kTwoPi * solar_cap(sky));

    // Vertical optical depths at representative RGB wavelengths. A finite slant
    // column approximates atmospheric curvature at grazing incidence.
    const Color3f rayleigh{0.058f, 0.135f, 0.33f};
    const Color3f mie{0.021f * std::clamp(sky.radiance.w, 1.f, 12.f)};
    const Color3f tau = rayleigh + mie;
    auto air_mass = [](float y) { return 1.f / std::sqrt(sqr(std::max(y, 0.f)) + 0.001f); };
    const float solar_mass = air_mass(sun.y);
    const Color3f direct = exp_color(tau * -solar_mass);
    const Color3f scattering = Color3f::white() - exp_color(tau * -air_mass(dir.y));
    const float phase_r = 0.75f * kInv4Pi * (1 + mu * mu);
    constexpr float g = 0.78f;
    const float denom = 1 + g * g - 2 * g * mu;
    const float phase_m = kInv4Pi * (1 - g * g) / (denom * std::sqrt(denom));
    // Mid-column sunlight travels through roughly half the incident optical depth.
    const Color3f incident = irradiance * exp_color(tau * (-0.5f * solar_mass)) * clamp01(1 + 8 * sun.y);
    Color3f sky_le = incident * scattering * (rayleigh * phase_r + mie * phase_m) / tau;
    if (dir.y >= 0 && in_sun(sky, dir)) sky_le += sunlight * direct;
    if (dir.y >= 0) return sky_le;
    const Color3f ground =
        from_gpu_color(sky.position_radius) * kInvPi * (irradiance * direct * std::max(0.f, sun.y) + incident * 0.1f);
    const float fade = clamp01(-dir.y * 16);
    return lerp(sky_le, ground, fade * fade * (3 - 2 * fade));
}

} // namespace lucent
