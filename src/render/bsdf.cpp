#include <lucent/render/bsdf.hpp>
#include <lucent/core/warp.hpp>
#include <lucent/scene/wave_optics.h>

#include <array>
#include <complex>

namespace lucent {

float eval_hg_phase(float cos_theta, float g) noexcept {
    // cos_theta measures deflection from the incident ray, not from wo.
    const float c = std::clamp(cos_theta, -1.f, 1.f) * std::copysign(1.f, g);
    const float d = sqr(1 - std::abs(g)) + 2 * std::abs(g) * (1 - c);
    return kInv4Pi * (1 - g) * (1 + g) / (d * std::sqrt(d));
}

namespace {

float hg_cosine(float g, float u) noexcept {
    // Cancel g analytically in the inverse CDF so it is well-conditioned at isotropy.
    const double x = 2.0 * u - 1.0, a = g;
    const double n = 2 * x + a * (3 + x * x + a * (2 * x + a * (x * x - 1)));
    return std::clamp(float(n / (2 * (1 + a * x) * (1 + a * x))), -1.f, 1.f);
}

Vec3f phase_direction(Vec3f wo, float c, float azimuth) noexcept {
    const float s = safe_sqrt(1 - c * c), phi = kTwoPi * azimuth;
    return Frame::from_normal(-wo).to_world({s * std::cos(phi), s * std::sin(phi), c});
}

// Jendersie & d'Eon (2023): forward HG peak plus Draine side/backscatter.
struct CloudPhase {
    float g_hg, g_d, alpha, w_d;

    explicit CloudPhase(float diameter_um) noexcept {
        const float d = std::clamp(diameter_um, 5.f, 50.f);
        g_hg = std::exp(-0.0990567f / (d - 1.67154f));
        g_d = std::exp(-2.20679f / (d + 3.91029f)) - 0.428934f;
        alpha = std::exp(3.62489f - 8.29288f / (d + 5.52825f));
        w_d = std::exp(-0.599085f / (d - 0.641583f)) - 0.665888f;
    }

    float eval(float c) const noexcept {
        c = std::clamp(c, -1.f, 1.f);
        const float draine = eval_hg_phase(c, g_d) * (1 + alpha * c * c) / (1 + alpha * (1 + 2 * g_d * g_d) / 3);
        return lerp(eval_hg_phase(c, g_hg), draine, w_d);
    }

    float draine_cosine(double u) const noexcept {
        // v = sqrt(1 + g^2 - 2g cos(theta)). The unnormalized CDF has derivative
        // -(1 + b (q - v^2)^2) / v^2; its endpoint difference supplies the normalization.
        const double g = g_d, q = 1 + g * g, b = alpha / (4 * g * g);
        const auto cdf = [q, b](double v) { return (1 + b * q * q) / v + b * v * (2 * q - v * v / 3); };
        double lo = 1 - g, hi = 1 + g;
        const double target = std::lerp(cdf(hi), cdf(lo), u);
        double v = (1 - g * g) / (1 + g * (2 * u - 1)); // HG quantile
        for (int i = 0; i < 16; ++i) {
            const double error = cdf(v) - target;
            if (std::abs(error) < 1e-10) break;
            if (error > 0)
                lo = v;
            else
                hi = v;
            const double p = q - v * v;
            const double next = v + error * v * v / (1 + b * p * p);
            v = next > lo && next < hi ? next : (lo + hi) / 2;
        }
        return std::clamp(float((q - v * v) / (2 * g)), -1.f, 1.f);
    }
};

} // namespace

Vec3f sample_hg_phase(const Vec3f& wo, float g, Vec2f u, float& pdf) noexcept {
    const Vec3f wi = phase_direction(wo, hg_cosine(g, u.x), u.y);
    pdf = eval_hg_phase(dot(-wo, wi), g);
    return wi;
}

float eval_mie_cloud_phase(float cos_theta, float droplet_diameter_um) noexcept {
    return CloudPhase(droplet_diameter_um).eval(cos_theta);
}

Vec3f sample_mie_cloud_phase(const Vec3f& wo, float droplet_diameter_um, Vec2f u, float& pdf) noexcept {
    const CloudPhase phase(droplet_diameter_um);
    const float c = u.x < phase.w_d ? phase.draine_cosine(double(u.x) / phase.w_d)
                                    : hg_cosine(phase.g_hg, (u.x - phase.w_d) / (1 - phase.w_d));
    const Vec3f wi = phase_direction(wo, c, u.y);
    pdf = phase.eval(dot(-wo, wi));
    return wi;
}

namespace {

using Complex = std::complex<float>;
using Spectrum = std::array<Complex, 3>;

// Belcour & Barla: Fourier transforms of the Gaussian XYZ fits in reciprocal wavelength.
// Normalize against the DC response so achromatic, incoherent reflection stays neutral.
Spectrum sensitivity(float opd_nm) noexcept {
    const float phase = kTwoPi * opd_nm * 1e-3f;
    auto gaussian = [phase](float amplitude, float mean, float variance) {
        return std::polar(amplitude * std::sqrt(kTwoPi * variance) * std::exp(-0.5f * variance * sqr(phase)),
                          mean * phase);
    };
    const Complex x = gaussian(0.54856f, 1.6810f, 0.0043278f) + gaussian(0.09747f, 2.2399f, 0.0045282f);
    const Complex y = gaussian(0.44201f, 1.7953f, 0.0093046f);
    const Complex z = gaussian(0.52481f, 2.2084f, 0.0066121f);
    return {3.2406f * x - 1.5372f * y - 0.4986f * z, -0.9689f * x + 1.8758f * y + 0.0415f * z,
            0.0557f * x - 0.2040f * y + 1.0570f * z};
}

// Fresnel amplitudes for s and p polarization. q = n cos(theta) can be complex.
std::array<Complex, 2> amplitudes(float n1, float c1, Complex n2, float sin2) noexcept {
    if (n2 == Complex{}) return {Complex{-1}, Complex{-1}};
    const Complex q = std::sqrt(n2 * n2 - sin2);
    const Complex p = n2 * n2 * c1;
    return {(n1 * c1 - q) / (n1 * c1 + q), (p - n1 * q) / (p + n1 * q)};
}

float dielectric(float c, float eta) noexcept {
    if (eta == 1) return 0;
    const float t = safe_sqrt(1 - (1 - c * c) / sqr(eta));
    if (t == 0) return 1;
    return 0.5f * (sqr((c - eta * t) / (c + eta * t)) + sqr((eta * c - t) / (eta * c + t)));
}

float pow5(float x) noexcept { return sqr(sqr(x)) * x; }

Color3f conductor(float c, Color3f eta, Color3f k, Color3f albedo) noexcept {
    if (eta.is_black()) return lerp(albedo, Color3f::white(), pow5(1 - c));
    Color3f f;
    for (int j = 0; j < 3; ++j) {
        const auto [rs, rp] = amplitudes(1, c, {eta[j], k[j]}, 1 - c * c);
        f[j] = 0.5f * (std::norm(rs) + std::norm(rp));
    }
    return f;
}

} // namespace

Color3f eval_thin_film_fresnel(float cos_theta_i, float ext_ior, float film_ior, float thickness, Color3f eta,
                               Color3f k, bool metal) noexcept {
    const float c = clamp01(std::abs(cos_theta_i));
    if (c == 0) return Color3f::white();
    if (thickness <= 0 || film_ior == ext_ior) {
        return metal ? conductor(c, eta / ext_ior, k / ext_ior, Color3f::white())
                     : Color3f{dielectric(c, eta.r / ext_ior)};
    }
    const float sin2 = sqr(ext_ior) * (1 - c * c);
    if (!metal && sin2 >= sqr(eta.r)) return Color3f::white();
    const float ct = safe_sqrt(1 - sin2 / sqr(film_ior));
    if (ct == 0) return Color3f::white();
    const auto first = amplitudes(ext_ior, c, film_ior, sin2);
    const float opd = 2 * film_ior * thickness * ct;
    static const Spectrum dc = sensitivity(0);
    // Airy intensity Fourier coefficients: R0 + 2 Re[(R0-1) sum_m (-r12 r23)^m exp(i m phase)].
    std::array<Spectrum, 2> ratios{}, coefficients{};
    Color3f result;
    for (int j = 0; j < 3; ++j) {
        const Complex substrate = metal ? Complex{eta[j], k[j]} : Complex{eta.r};
        const auto second = amplitudes(film_ior, ct, substrate, sin2);
        for (int pol = 0; pol < 2; ++pol) {
            const float a = std::norm(first[pol]), b = std::norm(second[pol]);
            const float mean = a + sqr(1 - a) * b / std::max(1e-8f, 1 - a * b);
            result[j] += 0.5f * mean;
            ratios[pol][j] = -first[pol] * second[pol];
            coefficients[pol][j] = mean - 1;
        }
    }
    for (int m = 1; m <= 16 && m * opd < 12000; ++m) {
        const Spectrum response = sensitivity(m * opd);
        float peak = 0;
        for (int j = 0; j < 3; ++j) {
            Complex coeff{};
            for (int pol = 0; pol < 2; ++pol) {
                coefficients[pol][j] *= ratios[pol][j];
                coeff += coefficients[pol][j];
                peak = std::max(peak, std::abs(coefficients[pol][j]));
            }
            result[j] += (response[j] * coeff).real() / dc[j].real();
        }
        if (peak < 1e-5f) break;
    }
    return {clamp01(result.r), clamp01(result.g), clamp01(result.b)};
}

namespace {

// A rotationally symmetric spherical Gaussian marginalized over azimuth (Marschner M_p).
float longitudinal(float si, float ci, float so, float co, float v) noexcept {
    const double a = double(ci) * co / v;
    const double b = double(si) * so / v;
    double log_i0;
    if (a > 12) {
        const double t = 1 / (8 * a);
        log_i0 = a - 0.5 * std::log(kTwoPi * a) + std::log1p(t * (1 + t * (4.5 + t * 37.5)));
    } else {
        double term = 1, sum = 1;
        for (int i = 1; i < 24; ++i) {
            term *= a * a / (4 * i * i);
            sum += term;
            if (term < 1e-8 * sum) break;
        }
        log_i0 = std::log(sum);
    }
    return float(std::exp(log_i0 - b - 1.0 / v) / (-v * std::expm1(-2.0 / v)));
}

struct Hair {
    struct Lobe {
        float variance, sin_o, cos_o, phi;
        Color3f attenuation;
        float probability;
    };

    Frame axis;
    std::array<Lobe, 4> lobes; // R, TT, TRT and the geometric tail of internal reflections
    float scale, cdf_min;

    Hair(const SurfaceHit& hit, const GpuMaterial& m, Color3f albedo, Vec3f wo) noexcept {
        const Vec3f tangent = hit.shading_frame.to_local(hit.hair_tangent);
        axis = Frame::from_normal(length_squared(tangent) > 0 ? tangent : Vec3f{1, 0, 0});
        wo = axis.to_local(wo);
        const float bm = std::clamp(m.hair_params.x, 0.01f, 1.f);
        const float bn = std::clamp(m.hair_params.y, 0.01f, 1.f);
        const float v = sqr(0.726f * bm + 0.812f * sqr(bm) + 3.7f * std::pow(bm, 20.f));
        scale = 0.6266571f * (0.265f * bn + 1.194f * sqr(bn) + 5.372f * std::pow(bn, 22.f));
        const float e = std::exp(-kPi / scale);
        cdf_min = e / (1 + e);

        const float h = std::clamp(hit.hair_v, -1.f, 1.f);
        const float eta = m.eta.x > 1 ? m.eta.x : 1.55f;
        const float cos_o = Frame::sin_theta(wo), cos_t = safe_sqrt(1 - sqr(wo.z / eta));
        const float gamma_t = std::asin(h * cos_o / (eta * cos_t));
        const float f = dielectric(cos_o * safe_sqrt(1 - h * h), eta);
        // Chiang et al.: convert artist reflectance to per-diameter absorption.
        const float d = 5.969f + bn * (-0.215f + bn * (2.532f + bn * (-10.73f + bn * (5.574f + 0.245f * bn))));
        Color3f transmittance;
        for (int j = 0; j < 3; ++j) {
            const float absorption = sqr(std::log(std::max(albedo[j], 1e-8f)) / d);
            transmittance[j] = std::exp(-2 * absorption * std::cos(gamma_t) / cos_t);
        }
        const Color3f internal = transmittance * f;
        lobes[0].attenuation = Color3f{f};
        lobes[1].attenuation = transmittance * sqr(1 - f);
        lobes[2].attenuation = lobes[1].attenuation * internal;
        lobes[3].attenuation = f < 1 ? lobes[2].attenuation * internal / (Color3f::white() - internal) : Color3f{};
        const float phi = std::atan2(wo.y, wo.x) - 2 * std::asin(h);
        const float theta = std::atan2(wo.z, cos_o);
        constexpr std::array tilts{-2.f, 1.f, 4.f, 0.f};
        constexpr std::array variances{1.f, 0.25f, 4.f, 4.f};
        float sum = 0;
        for (int p = 0; p < 4; ++p) {
            auto& l = lobes[p];
            l.variance = v * variances[p];
            const float angle = theta + tilts[p] * m.hair_params.z;
            l.sin_o = std::sin(angle);
            l.cos_o = std::abs(std::cos(angle));
            l.phi = phi + p * (2 * gamma_t + kPi);
            l.probability = l.attenuation.luminance();
            sum += l.probability;
        }
        for (auto& l : lobes)
            l.probability /= sum;
    }

    BsdfEval eval(Vec3f wi) const noexcept {
        wi = axis.to_local(wi);
        const float phi = std::atan2(wi.y, wi.x);
        BsdfEval result;
        for (int p = 0; p < 4; ++p) {
            const auto& l = lobes[p];
            float azimuthal = kInv2Pi;
            if (p < 3) {
                const float d = std::remainder(phi - l.phi, kTwoPi);
                const float e = std::exp(-std::abs(d) / scale);
                azimuthal = e / (scale * sqr(1 + e) * (1 - 2 * cdf_min));
            }
            const float density = longitudinal(wi.z, Frame::sin_theta(wi), l.sin_o, l.cos_o, l.variance) * azimuthal;
            result.value += l.attenuation * density;
            result.pdf += l.probability * density;
        }
        return result;
    }

    Vec3f sample(Vec2f u, float choice) const noexcept {
        int p = 0;
        while (p < 3 && choice >= lobes[p].probability)
            choice -= lobes[p++].probability;
        const auto& l = lobes[p];
        const float c = 1 + l.variance * std::log(lerp(std::exp(-2 / l.variance), 1.f, std::max(u.x, 1e-8f)));
        const float si = -c * l.sin_o + safe_sqrt(1 - c * c) * std::cos(kTwoPi * u.y) * l.cos_o;
        const float ci = safe_sqrt(1 - si * si);
        const float r = clamp01(choice / std::max(l.probability, 1e-30f));
        const float t = std::clamp(lerp(cdf_min, 1 - cdf_min, r), 1e-8f, kOneMinusEpsilon);
        const float phi = p == 3 ? kTwoPi * r : l.phi + scale * std::log(t / (1 - t));
        return axis.to_world({ci * std::cos(phi), ci * std::sin(phi), si});
    }
};

// Return f*pi so the cosine sampler's weight is exactly rho in the Lambert limit.
Color3f eval_eon(Color3f rho, float roughness, Vec3f wo, Vec3f wi) noexcept {
    const float r = clamp01(roughness);
    if (r <= 1e-4f) return rho;
    constexpr float k1 = 0.5f - 2 / (3 * kPi), k2 = 2.f / 3 - 28 / (15 * kPi);
    const float af = 1 / (1 + k1 * r), avg = af * (1 + k2 * r);
    const float s = dot(wi, wo) - wi.z * wo.z;
    const float t = s > 0 ? std::max(std::abs(wi.z), std::abs(wo.z)) : 1;
    const Color3f single = rho * (af * (1 + r * s / t));
    const auto loss = [af, r](float cosine) {
        // The FON directional-albedo fit is in 1 - mu, not mu: G vanishes at normal incidence.
        const float x = 1 - std::abs(cosine);
        const float g = x * (0.0571085289f + x * (0.491881867f + x * (-0.332181442f + x * 0.0714429953f)));
        return std::max(0.f, 1 - af * (1 + r * g));
    };
    const Color3f multiple = rho * rho * avg / (Color3f::white() - rho * (1 - avg));
    return single + multiple * (loss(wo.z) * loss(wi.z) / std::max(1e-6f, 1 - avg));
}

float pdf_eon(Vec3f wi) noexcept { return std::abs(wi.z) * kInvPi; }

Vec3f sample_eon(Vec3f wo, Vec2f u) noexcept { return warp::square_to_cosine_hemisphere(u) * std::copysign(1.f, wo.z); }

struct Ggx {
    float ax, ay;

    explicit Ggx(float alpha) noexcept : ax(alpha), ay(alpha) {}

    Ggx(float roughness, float anisotropy) noexcept {
        const float aspect = std::sqrt(1 - 0.9f * std::clamp(anisotropy, -1.f, 1.f));
        ax = std::max(1e-3f, sqr(roughness) / aspect);
        ay = std::max(1e-3f, sqr(roughness) * aspect);
    }

    float distribution(Vec3f m) const noexcept {
        return kInvPi / (ax * ay * sqr(sqr(m.x / ax) + sqr(m.y / ay) + sqr(m.z)));
    }

    float lambda(Vec3f v) const noexcept {
        return 0.5f * (std::sqrt(1 + (sqr(ax * v.x) + sqr(ay * v.y)) / sqr(v.z)) - 1);
    }

    // Heitz (2018): stretch the view, sample the projected visible disk, unstretch.
    Vec3f sample_ggx_vndf(Vec3f wo, Vec2f u) const noexcept {
        const float side = std::copysign(1.f, wo.z);
        const Vec3f v = normalize(Vec3f{ax * wo.x, ay * wo.y, wo.z} * side);
        const Vec3f t = v.x == 0 && v.y == 0 ? Vec3f{1, 0, 0} : normalize(Vec3f{-v.y, v.x, 0});
        const float r = std::sqrt(u.x), phi = kTwoPi * u.y;
        const float x = r * std::cos(phi);
        const float y = lerp(safe_sqrt(1 - x * x), r * std::sin(phi), 0.5f * (1 + v.z));
        const Vec3f m = t * x + cross(v, t) * y + v * safe_sqrt(1 - x * x - y * y);
        return normalize(Vec3f{ax * m.x, ay * m.y, std::max(0.f, m.z)}) * side;
    }
};

struct Interface {
    Color3f reflection, transmission;
    float reflect_prob;
};

struct Surface {
    const GpuMaterial& m;
    Color3f color;
    float roughness, metallic, eta;
    Ggx ggx;

    Surface(const CompiledScene& scene, const SurfaceHit& hit, float cos_o, float wavelength_nm,
            std::optional<float> cached_roughness) noexcept
        : m(scene.materials[hit.material_idx]), color(eval_bsdf_albedo(scene, hit)),
          roughness(eval_bsdf_roughness(scene, hit, cached_roughness)), metallic(eval_bsdf_metallic(scene, hit)),
          eta(m.eta.x > 0 ? m.eta.x : 1.5f), ggx(roughness, m.hair_params.w) {
        if (m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC)
            eta = cauchy_ior(eta, m.sss_dispersion.w, wavelength_nm);
        if (cos_o < 0) eta = 1 / eta;
    }

    bool delta() const noexcept {
        return m.type == MAT_CONDUCTOR || m.type == MAT_DIELECTRIC || (m.type == MAT_IRIDESCENT && roughness < 0.01f) ||
               (m.type == MAT_ROUGH_DIELECTRIC && eta == 1);
    }

    bool transmissive() const noexcept {
        return m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC || m.type == MAT_SUBSURFACE ||
               (m.type == MAT_IRIDESCENT && metallic < 1);
    }

    float diffuse_probability() const noexcept {
        if (m.type != MAT_PRINCIPLED) return 0;
        const float diffuse = (1 - metallic) * color.luminance();
        const float spec = lerp(0.08f * m.albedo_const.w, color.luminance(), metallic);
        return std::clamp(diffuse / std::max(1e-6f, diffuse + spec), 0.f, 0.95f);
    }

    Interface fresnel(float c, bool entering) const noexcept {
        c = clamp01(c);
        const auto n = from_gpu_color(m.eta), k = from_gpu_color(m.k_extra);
        switch (m.type) {
        case MAT_DIELECTRIC:
        case MAT_ROUGH_DIELECTRIC:
        case MAT_SUBSURFACE: {
            const float f = dielectric(c, eta);
            return {Color3f{f}, (m.type == MAT_SUBSURFACE ? Color3f::white() : color) * (1 - f), f};
        }
        case MAT_PRINCIPLED: {
            const Color3f f0 = lerp(Color3f{0.08f * m.albedo_const.w}, color, metallic);
            return {lerp(f0, Color3f::white(), pow5(1 - c)), {}, 1};
        }
        case MAT_IRIDESCENT: {
            Color3f f, t;
            if (metallic < 1) {
                const float ext = entering ? 1 : 1 / eta;
                const auto film = eval_thin_film_fresnel(c, ext, m.eta.w, m.k_extra.w, Color3f{ext * eta}, {}, false);
                f = (1 - metallic) * film;
                t = (1 - metallic) * (Color3f::white() - film) * color;
            }
            if (metallic > 0) {
                Color3f absorption = k;
                if (n.is_black()) {
                    // Match F0 at normal incidence with a unit real refractive index.
                    for (int j = 0; j < 3; ++j)
                        absorption[j] = 2 * safe_sqrt(color[j] / std::max(1e-7f, 1 - color[j]));
                }
                f += metallic * eval_thin_film_fresnel(c, 1, m.eta.w, m.k_extra.w, n.is_black() ? Color3f::white() : n,
                                                       absorption, true);
            }
            const float sum = f.luminance() + t.luminance();
            return {f, t, t.is_black() ? 1 : f.luminance() / sum};
        }
        default:
            return {conductor(c, n, k, color), {}, 1};
        }
    }

    BsdfEval eval(Vec3f wo, Vec3f wi, TransportMode mode) const noexcept {
        if (wi.z == 0 || wo.z == 0 || delta()) return {};
        const bool transmit = !Frame::same_hemisphere(wo, wi);
        if (transmit && (!transmissive() || eta == 1)) return {};
        Vec3f wm = normalize(wo + wi * (transmit ? eta : 1));
        if (wm.z * wo.z < 0) wm = -wm;
        const float co = dot(wo, wm), ci = dot(wi, wm);
        if (co <= 0 || wm.z == 0 || (transmit ? ci >= 0 : ci <= 0)) return {};
        const auto f = fresnel(co, wo.z > 0);
        const float lambda_o = ggx.lambda(wo);
        const float d = ggx.distribution(wm);
        const float g1 = 1 / (1 + lambda_o), g2 = 1 / (1 + lambda_o + ggx.lambda(wi));
        // Both Walter BSDF*cos and visible-normal density share D |wo.m| / |wo.z| and the Jacobian.
        const float denom = co + eta * ci;
        if (transmit && denom == 0) return {};
        const float jacobian = transmit ? std::abs(ci) * sqr(eta) / sqr(denom) : 0.25f / co;
        const float density = d * co * jacobian / std::abs(wo.z);
        const float p = diffuse_probability();
        const float select = transmit ? 1 - f.reflect_prob : f.reflect_prob;
        Color3f value = (transmit ? f.transmission : f.reflection) * (density * g2);
        float pdf = (1 - p) * select * density * g1;

        if (transmit && mode == TransportMode::Radiance) value /= sqr(eta);
        if (m.type == MAT_PRINCIPLED) {
            const float transmission = (1 - pow5(1 - std::abs(wi.z))) * (1 - pow5(1 - std::abs(wo.z)));
            const float body = (1 - metallic) * (1 - 0.08f * m.albedo_const.w) * transmission;
            value += eval_eon(color, roughness, wo, wi) * (body * pdf_eon(wi));
            pdf += p * pdf_eon(wi);
        }
        return {value, pdf};
    }

    BsdfSample sample(Vec3f wo, Vec2f u, float choice, TransportMode mode,
                      ForkEvent event = ForkEvent::Ordinary) const noexcept {
        if (wo.z == 0) return {};
        const float side = std::copysign(1.f, wo.z);
        BsdfSample out;
        if (choice < diffuse_probability()) {
            out.wi = sample_eon(wo, u);
        } else {
            const Vec3f wm = delta() ? Vec3f{0, 0, side} : ggx.sample_ggx_vndf(wo, u);
            const float co = dot(wo, wm);
            if (co <= 0) return {};
            const auto f = fresnel(co, wo.z > 0);
            out.is_transmission = event == ForkEvent::Transmit ||
                                  (event == ForkEvent::Ordinary && choice >= f.reflect_prob && f.reflect_prob < 1);
            if (out.is_transmission) {
                const float ct = safe_sqrt(1 - (1 - co * co) / sqr(eta));
                if (ct == 0) return {};
                out.wi = eta == 1 ? -wo : normalize((co * wm - wo) / eta - ct * wm);
                out.eta = eta;
            } else {
                out.wi = reflect(wo, wm);
            }
            // Masked facets give a null sample, not the opposite physical event.
            if (Frame::same_hemisphere(wo, out.wi) == out.is_transmission) return {};
            if (delta() || (out.is_transmission && eta == 1)) {
                out.is_delta = true;
                out.weight =
                    out.is_transmission ? f.transmission / (1 - f.reflect_prob) : f.reflection / f.reflect_prob;
                if (out.is_transmission && mode == TransportMode::Radiance) out.weight /= sqr(eta);
                return out;
            }
        }
        const auto e = eval(wo, out.wi, mode);
        if (e.pdf <= 0) return {};
        out.weight = out.is_transmission && m.type == MAT_SUBSURFACE ? Color3f::white() : e.value / e.pdf;
        out.pdf = e.pdf;
        return out;
    }
};

// Scalar GGX reflection without Fresnel, shared by both layers and by the thin pane.
struct GgxReflection {
    float value, pdf;

    GgxReflection(const Ggx& ggx, Vec3f wo, Vec3f wi, Vec3f wm) noexcept {
        const float density = 0.25f * ggx.distribution(wm) / std::abs(wo.z);
        const float masking = 1 + ggx.lambda(wo);
        value = density / (masking + ggx.lambda(wi));
        pdf = density / masking;
    }
};

// Square-root coordinates resolve the directional albedo peak at grazing incidence.
float charlie_albedo(float alpha, float mu) noexcept {
    const float a = clamp01((std::sqrt(alpha) - 0.2f) / 0.8f) * 15;
    const float u = std::sqrt(clamp01(mu)) * 31;
    const int i = std::min(int(a), 14), j = std::min(int(u), 30);
    const float lo = lerp(kCharlieAlbedo[i][j], kCharlieAlbedo[i][j + 1], u - j);
    const float hi = lerp(kCharlieAlbedo[i + 1][j], kCharlieAlbedo[i + 1][j + 1], u - j);
    return lerp(lo, hi, a - i);
}

// Estevez & Kulla (2017), with the symmetric terminator softening on both legs.
float charlie_log_fit(float x, float t) noexcept {
    const float a = lerp(21.5473f, 25.3245f, t), b = lerp(3.82987f, 3.32435f, t);
    const float c = lerp(0.19823f, 0.16801f, t), d = lerp(-1.97760f, -1.27393f, t);
    return a / (1 + b * std::pow(std::max(x, 1e-6f), c)) + d * x + lerp(-4.32054f, -4.85967f, t);
}

float charlie_lambda(float mu, float t) noexcept {
    const float l = mu < 0.5f ? charlie_log_fit(mu, t) : 2 * charlie_log_fit(0.5f, t) - charlie_log_fit(1 - mu, t);
    return std::exp(l * (1 + 2 * sqr(sqr(sqr(1 - mu)))));
}

float charlie_reflection(float alpha, float hz, float mu_o, float mu_i) noexcept {
    const float inv = 1 / alpha, t = sqr(1 - alpha);
    const float d = (2 + inv) * std::pow(std::max(1 - hz * hz, 1e-12f), 0.5f * inv) * kInv2Pi;
    return d / (4 * mu_o * (1 + charlie_lambda(mu_o, t) + charlie_lambda(mu_i, t)));
}

struct Fabric {
    Color3f rho, sheen;
    float roughness, alpha, trans, yarn, warp_fraction;
    Ggx warp_ggx, weft_ggx;
    float scale, albedo_o, p_trans, p_sheen, p_yarn, p_diff;

    Fabric(const Surface& s, Vec3f wo) noexcept
        : rho{clamp01(s.color.r), clamp01(s.color.g), clamp01(s.color.b)}, sheen(from_gpu_color(s.m.eta) * s.m.eta.w),
          roughness(s.roughness), alpha(std::clamp(s.m.k_extra.x, 0.04f, 1.f)), trans(s.m.k_extra.y),
          yarn(s.m.k_extra.z), warp_fraction(s.m.hair_params.x), warp_ggx(sqr(std::clamp(s.m.k_extra.w, 0.06f, 0.95f))),
          weft_ggx(warp_ggx) {
        warp_ggx.ax = weft_ggx.ay = std::max(0.0025f, warp_ggx.ay * (1 - 0.85f * s.m.hair_params.y));
        scale = sheen.max_component();
        albedo_o = charlie_albedo(alpha, std::abs(wo.z));
        p_trans = std::clamp(trans * (1 - scale * albedo_o), 0.f, 0.8f);
        p_sheen = (1 - p_trans) * std::clamp(scale * (0.15f + 0.85f * albedo_o), 0.f, 0.5f);
        p_yarn = (1 - p_trans) * std::clamp(yarn * 0.5f, 0.f, 0.35f);
        p_diff = 1 - p_trans - p_sheen - p_yarn;
    }

    BsdfEval eval(Vec3f wo, Vec3f wi) const noexcept {
        if (wo.z == 0 || wi.z == 0) return {};
        const float mu_o = std::abs(wo.z), mu_i = std::abs(wi.z);
        const float ts = clamp01(1 - scale * std::max(albedo_o, charlie_albedo(alpha, mu_i)));
        const float ty = 1 - yarn * (0.04f + 0.96f * pow5(1 - std::min(mu_o, mu_i)));
        const float cosine = pdf_eon(wi);
        if (!Frame::same_hemisphere(wo, wi)) return {rho * (trans * ts * ty * cosine), p_trans * cosine};

        const Vec3f h = normalize(wo + wi);
        Color3f value = eval_eon(rho, roughness, wo, wi) * ((1 - trans) * ts * ty * cosine);
        float pdf = p_diff * cosine + p_sheen * kInv2Pi;
        if (scale > 0) value += sheen * charlie_reflection(alpha, h.z, mu_o, mu_i);
        if (yarn > 0) {
            const GgxReflection warp_lobe(warp_ggx, wo, wi, h), weft_lobe(weft_ggx, wo, wi, h);
            const float f = 0.04f + 0.96f * pow5(1 - clamp01(dot(wo, h)));
            value += Color3f{ts * yarn * f * lerp(weft_lobe.value, warp_lobe.value, warp_fraction)};
            pdf += p_yarn * lerp(weft_lobe.pdf, warp_lobe.pdf, warp_fraction);
        }
        return {value, pdf};
    }

    BsdfSample sample(Vec3f wo, Vec2f u, float choice) const noexcept {
        if (wo.z == 0) return {};
        Vec3f wi;
        if (choice < p_trans) {
            wi = sample_eon(-wo, u);
        } else if (choice < p_trans + p_sheen) {
            wi = warp::square_to_uniform_hemisphere(u) * std::copysign(1.f, wo.z);
        } else if (choice < p_trans + p_sheen + p_yarn) {
            const Ggx& ggx = choice < p_trans + p_sheen + p_yarn * warp_fraction ? warp_ggx : weft_ggx;
            wi = reflect(wo, ggx.sample_ggx_vndf(wo, u));
            // A rejected VNDF reflection is not a sample of the transmission lobe.
            if (!Frame::same_hemisphere(wo, wi)) return {};
        } else {
            wi = sample_eon(wo, u);
        }
        const auto e = eval(wo, wi);
        if (e.pdf <= 0) return {};
        return {wi, e.value / e.pdf, e.pdf, false, choice < p_trans};
    }
};

struct Micrograin {
    struct Layer {
        Color3f color;
        float roughness, metallic, ior;
        Ggx ggx;

        float diffuse_probability() const noexcept {
            const float diffuse = (1 - metallic) * color.luminance();
            const float spec = lerp(sqr((ior - 1) / (ior + 1)), color.luminance(), metallic);
            return std::min(0.9f, diffuse / std::max(1e-6f, diffuse + spec));
        }

        BsdfEval eval(Vec3f wo, Vec3f wi, Vec3f wm) const noexcept {
            const GgxReflection reflection(ggx, wo, wi, wm);
            const float c = clamp01(dot(wo, wm));
            const auto f = lerp(Color3f{dielectric(c, ior)}, conductor(c, {}, {}, color), metallic);
            const float body =
                (1 - metallic) * (1 - dielectric(std::abs(wo.z), ior)) * (1 - dielectric(std::abs(wi.z), ior));
            const Color3f diffuse = eval_eon(color, roughness, wo, wi) * (body * pdf_eon(wi));
            const float p = diffuse_probability();
            return {f * reflection.value + diffuse, (1 - p) * reflection.pdf + p * pdf_eon(wi)};
        }
    };

    Layer grain, substrate;
    float beta, aspect;

    explicit Micrograin(const Surface& s) noexcept
        : grain{s.color, s.roughness, s.metallic, s.m.k_extra.y,
                Ggx(std::clamp(sqr(s.roughness) / std::max(0.25f, s.m.k_extra.w), 0.002f, 1.f))},
          substrate{from_gpu_color(s.m.eta), s.m.eta.w, s.m.k_extra.x, s.m.k_extra.z, Ggx(s.m.eta.w, 0)},
          beta(-std::log1p(-std::clamp(s.m.albedo_const.w, 0.f, 0.9999f))), aspect(s.m.k_extra.w) {}

    float transmittance(float mu) const noexcept {
        const float k = std::sqrt(1 + sqr(aspect) * (1 - sqr(mu)) / std::max(1e-4f, sqr(mu)));
        return std::exp(-beta * k);
    }

    BsdfEval eval(Vec3f wo, Vec3f wi) const noexcept {
        if (!Frame::same_hemisphere(wo, wi)) return {};
        const Vec3f wm = normalize(wo + wi);
        const auto g = grain.eval(wo, wi, wm), s = substrate.eval(wo, wi, wm);
        const float to = transmittance(wo.z), ti = transmittance(wi.z);
        // Only paths visible on BOTH legs survive. Complementing min(to, ti) would let
        // a broad grain lobe spend energy already reflected by a sharp substrate.
        return {s.value * std::min(to, ti) + g.value * (1 - std::max(to, ti)), s.pdf * to + g.pdf * (1 - to)};
    }

    BsdfSample sample(Vec3f wo, Vec2f u, float choice) const noexcept {
        if (wo.z == 0) return {};
        const float to = transmittance(wo.z);
        const bool sub = choice < to;
        const Layer& layer = sub ? substrate : grain;
        const float diffuse_end = (sub ? 0.f : to) + (sub ? to : 1 - to) * layer.diffuse_probability();
        const Vec3f wi = choice < diffuse_end ? sample_eon(wo, u) : reflect(wo, layer.ggx.sample_ggx_vndf(wo, u));
        const auto e = eval(wo, wi);
        if (e.pdf <= 0) return {};
        return {wi, e.value / e.pdf, e.pdf};
    }
};

// Squared jinc. Factoring out the first two J1 zeros keeps the Chebyshev fit
// well-conditioned in float; beyond 8 use the asymptotic sine/cosine expansion.
float airy(float x) noexcept {
    if (x < 8) {
        const float z = sqr(x), t = z / 32 - 1;
        const float p =
            0.281807970f +
            t * (-0.389858892f +
                 t * (0.229216553f +
                      t * (-0.078159131f + t * (0.017692980f + t * (-0.0028744465f +
                                                                    t * (0.0003529896f + t * (-0.0000343768f +
                                                                                              t * 0.00000266075f)))))));
        return sqr((1 - z / 14.68197064f) * (1 - z / 49.21845632f) * p);
    }
    const float y = 8 / x, z = y * y;
    const float p = 1 + z * (0.00183105f + z * (-0.000035163965f + z * (0.00000245752f - z * 0.000000240337f)));
    const float q =
        0.046875f + z * (-0.00020026909f + z * (0.0000084492f + z * (-0.00000088229f + z * 0.00000010579f)));
    const float c = std::cos(x), s = std::sin(x);
    return 4 * kInvPi * sqr(((s - c) * p + (s + c) * y * q) / x) / x;
}

float percus_yevick(float u, float e) noexcept {
    const float inv = 1 / sqr(sqr(1 - e));
    const float a = sqr(1 + 2 * e) * inv, b = -6 * e * sqr(1 + 0.5f * e) * inv, c = 0.5f * e * a;
    const float z = sqr(u);
    float g;
    if (u < 2) {
        // Expand sinc before integrating the hard-sphere direct correlation; the
        // trigonometric expression cancels through order u^5 at the origin.
        const auto moment = [=](float n) { return a / (3 + n) + b / (4 + n) + c / (6 + n); };
        g = moment(0) -
            z * (moment(2) / 6 -
                 z * (moment(4) / 120 -
                      z * (moment(6) / 5040 -
                           z * (moment(8) / 362880 - z * (moment(10) / 39916800 - z * moment(12) / 6227020800.f)))));
    } else {
        const float s = std::sin(u), d = std::cos(u);
        const float g1 = (s - u * d) / (z * u);
        const float g2 = (2 * u * s - (z - 2) * d - 2) / sqr(z);
        const float g3 = (-sqr(z) * d + 4 * ((3 * z - 6) * d + (z - 6) * u * s + 6)) / (sqr(z) * z);
        g = a * g1 + b * g2 + c * g3;
    }
    return 1 / std::max(1e-3f, 1 + 24 * e * g);
}

// Plane mass relative to uncorrelated monodisperse Airy: integral x I(x) S(2x) dx / 2.
// Tensor Chebyshev interpolation (5 x 4 nodes in packing [0,.55] and p^2 [0,.35^2]),
// with a +.001 upper margin. Integrate I*(S-1) to x=100 and add the analytic Airy tail.
float diffraction_mass(float e, float p) noexcept {
    const float a = 1.0008674f + e * (-2.5553416f + e * (2.7450072f + e * (-2.0201353f + e * 1.0298973f)));
    const float b = 1.2022183f + e * (0.5368399f + e * (0.7443185f + e * (0.7348092f + e * 0.7907988f)));
    const float c = 1.9056150f + e * (-1.4371489f + e * (-10.428784f + e * (18.957375f - e * 53.334824f)));
    const float d = 3.9248441f + e * (2.5183471f + e * (43.234062f + e * (-114.89433f + e * 246.01160f)));
    return a + sqr(p) * (b + sqr(p) * (c + sqr(p) * d));
}

wave_optics::Ballistic wave_ballistic(const GpuMaterial& m, float c, float wavelength_nm) noexcept {
    const float trans = clamp01(m.albedo_const.w);
    if (!lu_wave_coated(m.eta)) {
        const float t = trans * (1 - dielectric(c, m.eta.x));
        return {Color3f{1 - t}, Color3f{t}, t};
    }
    const float glass = cauchy_ior(m.eta.x, m.sss_dispersion.w, wavelength_nm);
    const Color3f r = wavelength_nm > 0 ? Color3f{wave_optics::reflectance(c, m.eta.y, m.eta.z, glass, wavelength_nm)}
                                        : eval_thin_film_fresnel(c, 1, m.eta.y, m.eta.z, Color3f{glass}, {}, false);
    return wave_optics::coated(r, trans);
}

struct WaveOptics {
    Color3f tint;
    const GpuMaterial& material;
    float trans, lambda_nm, kr, packing, spread, haze;
    Ggx ggx;

    WaveOptics(const GpuMaterial& m, Color3f color, float wavelength_nm) noexcept
        : tint(color), material(m), trans(clamp01(m.albedo_const.w)), lambda_nm(wavelength_nm),
          kr(kTwoPi * m.eta.w / (wavelength_nm > 0 ? wavelength_nm * 1e-3f : 0.55f)), packing(m.k_extra.x),
          spread(m.k_extra.y), haze(m.k_extra.z), ggx(m.k_extra.w, 0) {}

    float diffraction(float x) const noexcept {
        float intensity = airy(x);
        if (spread > 0) intensity = 0.6f * intensity + 0.2f * (airy(x * (1 - spread)) + airy(x * (1 + spread)));
        return intensity * percus_yevick(2 * x, packing) * kInv4Pi / diffraction_mass(packing, spread);
    }

    // In x = kr |wi.xy + wo.xy| space, sample a Gaussian core, a folded Gaussian in
    // x^2 (constant area Jacobian), and a Cauchy tail for the x^-3 Airy envelope.
    static constexpr float core = 0.45f, ring = 0.2f, tail = 0.3f, cosine = 0.05f;

    static float plane_pdf(float r2) noexcept {
        const float center = std::exp(-r2 / 8) * (kInv2Pi / 4);
        const auto gaussian = [](float t) { return std::exp(-sqr(t) / 32) * (0.39894228f / 4); };
        const float annulus = kInvPi * (gaussian(r2 - sqr(kPi)) + gaussian(r2 + sqr(kPi)));
        const float wide = 4 * kInv2Pi / ((16 + r2) * std::sqrt(16 + r2));
        return core * center + ring * annulus + tail * wide;
    }

    Vec3f sample_diffraction(Vec3f wo, Vec2f u, float choice) const noexcept {
        if (choice >= core + ring + tail) return sample_eon(wo, u);
        float phi = kTwoPi * u.y, r;
        if (choice < core) {
            r = std::sqrt(-8 * std::log(1 - u.x));
        } else if (choice < core + ring) {
            const float normal = std::sqrt(-2 * std::log(1 - u.x)) * std::cos(phi);
            r = std::sqrt(std::abs(sqr(kPi) + 4 * normal));
            phi = kTwoPi * (choice - core) / ring;
        } else {
            r = 4 * std::sqrt(1 / sqr(1 - u.x) - 1);
        }
        const float x = r / kr * std::cos(phi) - wo.x, y = r / kr * std::sin(phi) - wo.y;
        // Outside the projected unit disk the mode is evanescent: a null event.
        return {x, y, std::copysign(safe_sqrt(1 - x * x - y * y), wo.z)};
    }

    BsdfEval eval(Vec3f wo, Vec3f wi, float* proposal_sum = nullptr) const noexcept {
        if (wo.z == 0 || wi.z == 0) return {};
        const bool transmit = !Frame::same_hemisphere(wo, wi);
        // Thin pane: the exit face undoes refraction. Folding z maps both ballistic
        // events onto the same GGX reflection Jacobian, with net relative eta=1.
        if (transmit) wi.z = -wi.z;
        BsdfEval e;
        if (haze < 1) {
            const Vec3f wm = normalize(wo + wi);
            const GgxReflection reflection(ggx, wo, wi, wm);
            const auto f = wave_ballistic(material, clamp01(dot(wo, wm)), lambda_nm);
            const auto power = transmit ? f.transmission : f.reflection;
            e.value = tint * (power * (1 - haze) * reflection.value);
            const float p = transmit ? f.transmit_prob : 1 - f.transmit_prob;
            e.pdf = (1 - haze) * p * reflection.pdf;
            if (proposal_sum) *proposal_sum += p * reflection.pdf;
        }
        if (haze > 0) {
            const float r2 = sqr(kr) * (sqr(wo.x + wi.x) + sqr(wo.y + wi.y));
            const float d = transmit ? trans : 1 - trans;
            const float select = haze * d * std::abs(wi.z);
            const float density = sqr(kr) * plane_pdf(r2) + cosine * kInvPi;
            e.value += tint * (select * sqr(kr) * diffraction(std::sqrt(r2)));
            e.pdf += select * density;
            if (proposal_sum) *proposal_sum += d * std::abs(wi.z) * density;
        }
        return e;
    }

    BsdfSample sample(Vec3f wo, Vec2f u, float choice, ForkEvent event = ForkEvent::Ordinary,
                      float* weight = nullptr) const noexcept {
        if (wo.z == 0) return {};
        bool transmit;
        Vec3f wi;
        if (event == ForkEvent::Haze || (event == ForkEvent::Ordinary && choice < haze)) {
            const float side = event == ForkEvent::Haze ? choice : choice / haze;
            transmit = side < trans;
            wi = sample_diffraction(wo, u, transmit ? side / trans : (side - trans) / (1 - trans));
        } else {
            const Vec3f wm = ggx.sample_ggx_vndf(wo, u);
            wi = reflect(wo, wm);
            const auto f = wave_ballistic(material, clamp01(dot(wo, wm)), lambda_nm);
            transmit =
                event == ForkEvent::Ballistic ? choice < f.transmit_prob : choice - haze < (1 - haze) * f.transmit_prob;
        }
        if (!Frame::same_hemisphere(wo, wi)) return {};
        if (transmit) wi.z = -wi.z;
        float proposal_sum = 0;
        const auto e = eval(wo, wi, weight ? &proposal_sum : nullptr);
        if (e.pdf <= 0) return {};
        // The hero proposal must be captured before HWSS replaces the PDF by a packet marginal.
        if (weight) *weight = e.pdf / proposal_sum;
        return {wi, e.value / e.pdf, e.pdf, false, transmit};
    }
};

} // namespace

DenoisingGuide eval_denoising_guide(const CompiledScene& scene, const SurfaceHit& hit, Vec3f wo,
                                    const BsdfSample& sample, float wavelength_nm) noexcept {
    Vec3f n = normalize(hit.shading_frame.normal);
    if (dot(n, wo) < 0) n = -n;
    if (hit.material_idx >= scene.materials.size()) return {{}, n};
    const float cos_o = dot(wo, hit.shading_frame.normal);
    const Surface b(scene, hit, cos_o, wavelength_nm, std::nullopt);
    const auto& m = b.m;
    const float mu = clamp01(std::abs(cos_o));
    Color3f a = b.color, tint = b.color;
    float alpha = sqr(b.roughness);
    switch (m.type) {
    case MAT_EMISSIVE_ONLY:
        return {{}, n};
    case MAT_PHASE_HG:
        return {};
    case MAT_HAIR: {
        const auto tangent = normalize(hit.hair_tangent);
        const auto radial = wo - tangent * dot(wo, tangent);
        if (length_squared(tangent) > 0 && length_squared(radial) > 1e-10f) n = normalize(radial);
        break;
    }
    case MAT_FABRIC: {
        const float sheen = m.eta.w * charlie_albedo(std::clamp(m.k_extra.x, 0.04f, 1.f), mu);
        const Color3f layer = from_gpu_color(m.eta) * sheen;
        a = a * (1 - layer.max_component()) + layer;
        break;
    }
    case MAT_MICROGRAIN:
        a = lerp(b.color, from_gpu_color(m.eta), Micrograin(b).transmittance(mu));
        break;
    case MAT_CONDUCTOR:
    case MAT_ROUGH_CONDUCTOR:
    case MAT_IRIDESCENT:
    case MAT_DIELECTRIC:
    case MAT_ROUGH_DIELECTRIC: {
        const auto f = b.fresnel(mu, cos_o > 0);
        a = f.reflection;
        if (m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC) a += f.transmission;
        const float probability = sample.is_transmission ? 1 - f.reflect_prob : f.reflect_prob;
        if (probability > 0) tint = (sample.is_transmission ? f.transmission : f.reflection) / probability;
        break;
    }
    case MAT_WAVE_OPTICS: {
        alpha = sqr(m.k_extra.w);
        // Guides are stored as RGB even when transport uses a hero wavelength.
        const auto f = wave_ballistic(m, mu, 0);
        a *= sample.is_transmission ? f.transmission : f.reflection;
        if (lu_wave_coated(m.eta)) tint = sample.is_transmission ? Color3f::white() - f.reflection : f.reflection;
        break;
    }
    default:
        break;
    }
    auto clean = [](Color3f c) {
        return c.is_finite() ? Color3f{clamp01(c.r), clamp01(c.g), clamp01(c.b)} : Color3f{};
    };
    return {clean(a), n, lu_continue_guide_chain(m.type, alpha, b.delta() || sample.is_delta, sample.is_transmission),
            clean(tint)};
}

bool is_delta_material(const GpuMaterial& m) noexcept {
    return m.type == MAT_CONDUCTOR || m.type == MAT_DIELECTRIC || (m.type == MAT_ROUGH_DIELECTRIC && m.eta.x == 1) ||
           (m.type == MAT_IRIDESCENT && m.roughness_tex_idx == LU_INVALID_INDEX && m.roughness < 0.01f);
}

float eval_bsdf_roughness(const CompiledScene& scene, const SurfaceHit& hit, std::optional<float> cached) noexcept {
    if (cached) return *cached;
    if (hit.material_idx >= scene.materials.size()) return 0;
    const auto& m = scene.materials[hit.material_idx];
    return m.roughness_tex_idx < scene.textures.size()
               ? eval_texture_scalar(scene, m.roughness_tex_idx, hit.uv, hit.position)
               : m.roughness;
}

float eval_bsdf_metallic(const CompiledScene& scene, const SurfaceHit& hit) noexcept {
    if (hit.material_idx >= scene.materials.size()) return 0;
    const auto& m = scene.materials[hit.material_idx];
    return clamp01(m.metallic_tex_idx < scene.textures.size()
                       ? eval_texture_scalar(scene, m.metallic_tex_idx, hit.uv, hit.position)
                       : m.metallic);
}

Color3f eval_bsdf_albedo(const CompiledScene& scene, const SurfaceHit& hit) noexcept {
    if (hit.material_idx >= scene.materials.size()) return {};
    const auto& m = scene.materials[hit.material_idx];
    return m.albedo_tex_idx < scene.textures.size() ? eval_texture(scene, m.albedo_tex_idx, hit.uv, hit.position)
                                                    : from_gpu_color(m.albedo_const);
}

BsdfEval eval_bsdf(const CompiledScene& scene, const SurfaceHit& hit, const Vec3f& wo, const Vec3f& wi,
                   TransportMode mode, float wavelength_nm, std::optional<float> cached_roughness) noexcept {
    if (hit.material_idx >= scene.materials.size()) return {};
    const auto& m = scene.materials[hit.material_idx];
    switch (m.type) {
    // The inward lobe seeds the random walk; it cannot connect directly to a light.
    case MAT_SUBSURFACE:
        if (!Frame::same_hemisphere(wo, wi)) return {};
        return Surface(scene, hit, wo.z, wavelength_nm, cached_roughness).eval(wo, wi, mode);
    case MAT_EMISSIVE_ONLY:
        return {};
    case MAT_DIFFUSE: {
        if (!Frame::same_hemisphere(wo, wi)) return {};
        const float pdf = pdf_eon(wi);
        return {eval_eon(eval_bsdf_albedo(scene, hit), eval_bsdf_roughness(scene, hit, cached_roughness), wo, wi) * pdf,
                pdf};
    }
    case MAT_FABRIC:
        return Fabric(Surface(scene, hit, wo.z, wavelength_nm, cached_roughness), wo).eval(wo, wi);
    case MAT_MICROGRAIN:
        return Micrograin(Surface(scene, hit, wo.z, wavelength_nm, cached_roughness)).eval(wo, wi);
    case MAT_WAVE_OPTICS:
        return WaveOptics(m, eval_bsdf_albedo(scene, hit), wavelength_nm).eval(wo, wi);
    case MAT_PHASE_HG: {
        const float pdf = eval_hg_phase(dot(-wo, wi), m.eta.x);
        return {eval_bsdf_albedo(scene, hit) * pdf, pdf};
    }
    case MAT_HAIR:
        return Hair(hit, m, eval_bsdf_albedo(scene, hit), wo).eval(wi);
    default:
        return Surface(scene, hit, wo.z, wavelength_nm, cached_roughness).eval(wo, wi, mode);
    }
}

float clear_reflectance(const GpuMaterial& m, float cos_o) noexcept {
    const float eta = m.eta.x > 0 ? m.eta.x : 1.5f;
    return dielectric(clamp01(std::abs(cos_o)), cos_o < 0 ? 1 / eta : eta);
}

BsdfSample sample_fork_bsdf(const CompiledScene& scene, const SurfaceHit& hit, Vec3f wo, Vec2f u, float choice,
                            float wavelength_nm, ForkEvent event, float& weight) noexcept {
    weight = 0;
    if (hit.material_idx >= scene.materials.size()) return {};
    const auto& m = scene.materials[hit.material_idx];
    if (lu_split_film(m.type, m.k_extra.z) && (event == ForkEvent::Ballistic || event == ForkEvent::Haze))
        return WaveOptics(m, eval_bsdf_albedo(scene, hit), wavelength_nm).sample(wo, u, choice, event, &weight);
    if (m.type != MAT_DIELECTRIC || m.sss_dispersion.w > 1 ||
        (event != ForkEvent::Reflect && event != ForkEvent::Transmit))
        return {};
    const float f = clear_reflectance(m, wo.z);
    if (lu_fork_event(f, false, 0) == ForkEvent::Ordinary) return {};
    weight = event == ForkEvent::Reflect ? f : 1 - f;
    return Surface(scene, hit, wo.z, wavelength_nm, {}).sample(wo, u, choice, TransportMode::Radiance, event);
}

BsdfSample sample_bsdf(const CompiledScene& scene, const SurfaceHit& hit, const Vec3f& wo, Vec2f u, float choice,
                       TransportMode mode, float wavelength_nm, std::optional<float> cached_roughness) noexcept {
    if (hit.material_idx >= scene.materials.size()) return {};
    const auto& m = scene.materials[hit.material_idx];
    switch (m.type) {
    case MAT_EMISSIVE_ONLY:
        return {};
    case MAT_DIFFUSE: {
        if (wo.z == 0) return {};
        const Vec3f wi = sample_eon(wo, u);
        return {wi, eval_eon(eval_bsdf_albedo(scene, hit), eval_bsdf_roughness(scene, hit, cached_roughness), wo, wi),
                pdf_eon(wi)};
    }
    case MAT_FABRIC:
        return Fabric(Surface(scene, hit, wo.z, wavelength_nm, cached_roughness), wo).sample(wo, u, choice);
    case MAT_MICROGRAIN:
        return Micrograin(Surface(scene, hit, wo.z, wavelength_nm, cached_roughness)).sample(wo, u, choice);
    case MAT_WAVE_OPTICS:
        return WaveOptics(m, eval_bsdf_albedo(scene, hit), wavelength_nm).sample(wo, u, choice);
    case MAT_PHASE_HG: {
        float pdf;
        const Vec3f wi = sample_hg_phase(wo, m.eta.x, u, pdf);
        return {wi, eval_bsdf_albedo(scene, hit), pdf};
    }
    case MAT_HAIR: {
        const Hair hair(hit, m, eval_bsdf_albedo(scene, hit), wo);
        const Vec3f wi = hair.sample(u, choice);
        const auto e = hair.eval(wi);
        if (e.pdf <= 0) return {};
        return {wi, e.value / e.pdf, e.pdf};
    }
    default:
        return Surface(scene, hit, wo.z, wavelength_nm, cached_roughness).sample(wo, u, choice, mode);
    }
}

} // namespace lucent
