#include <lucent/render/camera.hpp>
#include <lucent/core/warp.hpp>

#include <span>

namespace lucent {
namespace {

Vec2f project(const GpuCamera& c, Vec2f pixel, float width) noexcept {
    return (width / c.width) * Vec2f{pixel.x - 0.5f * c.width, 0.5f * c.height - pixel.y};
}

bool raster(const GpuCamera& c, Vec2f point, float width, Vec2f& pixel) noexcept {
    pixel = {0.5f * c.width + point.x * c.width / width, 0.5f * c.height - point.y * c.width / width};
    return pixel.x >= 0 && pixel.y >= 0 && pixel.x < c.width && pixel.y < c.height;
}

float view_width(const GpuCamera& c) noexcept { return 2 * std::tan(0.5f * c.fov_y_rad) * c.width / c.height; }

float view_pdf(const GpuCamera& c, float cosine) noexcept {
    const float area = sqr(view_width(c)) * c.height / c.width;
    return 1 / (area * sqr(cosine) * cosine);
}

bool thin_lens(const GpuCamera& c) noexcept {
    return c.type == CAM_THINLENS && c.aperture_radius > 0 && c.focus_distance > 0;
}

bool custom_bokeh(const CompiledScene& scene) noexcept {
    return scene.camera.bokeh_tex_idx != LU_INVALID_INDEX && !scene.bokeh_dist.empty();
}

Vec3f sample_aperture(const CompiledScene& scene, Vec2f u, float& pdf) noexcept {
    const auto& c = scene.camera;
    if (!thin_lens(c)) {
        pdf = 1;
        return {};
    }
    Vec2f p;
    if (custom_bokeh(scene)) {
        p = 2 * scene.bokeh_dist.sample_continuous(u, &pdf) - Vec2f{1};
        pdf /= 4 * sqr(c.aperture_radius);
    } else {
        p = warp::square_to_concentric_disk(u);
        pdf = kInvPi / sqr(c.aperture_radius);
    }
    return {p.x * c.aperture_radius, p.y * c.aperture_radius, 0};
}

bool project_view(const GpuCamera& c, Vec3f p, Vec3f d, Vec2f& pixel) noexcept {
    if (d.z <= 0) return false;
    const float focus = thin_lens(c) ? c.focus_distance : 1;
    const Vec3f q = p + d * ((focus - p.z) / d.z);
    return raster(c, {q.x / focus, q.y / focus}, view_width(c), pixel);
}

// Prescription sag is positive toward the film (negative camera z). The gradient
// is for z - vertex + sag(x² + y²), hence its axial component is always one.
bool surface(const GpuLensElement& e, Vec2f xy, float& sag, Vec3f& gradient) noexcept {
    const float u = dot(xy, xy);
    const float c = e.curvature_radius ? 1 / e.curvature_radius : 0;
    const float q = 1 - (1 + e.conic_k) * c * c * u;
    if (!(q > 0)) return false;
    const float root = std::sqrt(q);
    sag = c * u / (1 + root);
    float slope = c / root;
    if (e.flags & 2u) {
        const auto& a = e.asph_4_10;
        const auto& b = e.asph_12_16;
        sag += u * u * (a.x + u * (a.y + u * (a.z + u * (a.w + u * (b.x + u * (b.y + u * b.z))))));
        slope += u * (4 * a.x +
                      u * (6 * a.y + u * (8 * a.z + u * (10 * a.w + u * (12 * b.x + u * (14 * b.y + u * 16 * b.z))))));
    }
    gradient = {xy.x * slope, xy.y * slope, 1};
    return true;
}

bool intersect_surface(const GpuLensElement& e, float z, Vec3f& p, Vec3f d, Vec3f& n, bool first) noexcept {
    const Vec3f offset{p.x, p.y, p.z - z};
    const float r = e.curvature_radius;
    float t = -offset.z / d.z;
    if (r != 0) {
        // Rationalized vertex-side root avoids subtracting two radii on nearly flat surfaces.
        const float b = dot(offset, d) + r * d.z;
        const float c = dot(offset, offset) + 2 * r * offset.z;
        const float discr = b * b - c;
        if (discr >= 0) {
            const float root = std::copysign(std::sqrt(discr), r * d.z);
            t = b * root > 0 ? -c / (b + root) : root - b;
        } else if (!(e.flags & 2u))
            return false;
    }
    if (e.flags & 2u) {
        for (int step = 0; step < 8; ++step) {
            const Vec3f q = offset + t * d;
            float sag;
            if (!surface(e, {q.x, q.y}, sag, n)) return false;
            const float error = q.z + sag;
            if (std::abs(error) < 1e-5f) break;
            const float derivative = dot(n, d);
            if (step == 7 || std::abs(derivative) < 1e-7f) return false;
            t -= error / derivative;
        }
    } else {
        n = r == 0 ? Vec3f{0, 0, 1} : (offset + t * d + Vec3f{0, 0, r}) / r;
    }
    if ((!first && t < -1e-4f) || !(n.z > 0)) return false;
    p += t * d;
    n = normalize(n);
    return true;
}

bool inside_aperture(const GpuLensElement& e, Vec3f p, uint32_t blades) noexcept {
    float radius = e.aperture_radius;
    if ((e.flags & 1u) && blades >= 5) {
        const float angle = std::remainder(std::atan2(p.y, p.x), 2 * kPi / blades);
        radius /= 0.9f * std::cos(angle) + 0.1f;
    }
    return p.x * p.x + p.y * p.y <= sqr(radius);
}

struct Ghost {
    int front = -1, rear = -1;
    float weight = 1;
};

// Prescription order is scene to film. Optical calculations use millimetres, scene rays metres.
struct Lens {
    const GpuCamera& camera;
    std::span<const GpuLensElement> elements;
    float front_z = 0;
    float pupil_z = 0, pupil_radius = 0;
    float wavelength_nm;

    explicit Lens(const CompiledScene& scene, float wavelength = 0) noexcept
        : camera(scene.camera), wavelength_nm(camera.spectral_lens ? wavelength : 0) {
        const auto all = std::span{scene.lens_elements};
        if (camera.lens_element_offset > all.size()) return;
        elements = all.subspan(camera.lens_element_offset);
        if (camera.lens_element_count)
            elements = elements.first(std::min<size_t>(camera.lens_element_count, elements.size()));
        for (auto& e : elements)
            front_z += e.thickness;

        // The sensor cover sits within a millimetre of the film. Aim at the last
        // powered element through its apparent glass depth, not the entire cover.
        for (size_t i = elements.size(); i-- > 0;) {
            const auto& e = elements[i];
            if (e.flags & 4u) {
                pupil_z += e.thickness / index(e);
                continue;
            }
            pupil_z += e.thickness;
            pupil_radius = e.aperture_radius;
            if (i + 1 < elements.size()) {
                float sag;
                Vec3f gradient;
                if (surface(e, {pupil_radius, 0}, sag, gradient)) pupil_z -= sag;
            }
            return;
        }
        if (!elements.empty()) {
            pupil_z = elements.back().thickness;
            pupil_radius = elements.back().aperture_radius;
        }
    }

    bool valid() const noexcept {
        return !elements.empty() && elements.back().thickness > 0 && camera.sensor_width > 0 &&
               elements.front().aperture_radius > 0 && pupil_z > 0 && pupil_radius > 0;
    }

    float index(const GpuLensElement& e) const noexcept {
        const float nd = e.ior > 0 ? e.ior : 1;
        return wavelength_nm > 0 ? cauchy_ior(nd, e.abbe_vd, wavelength_nm) : nd;
    }

    Ghost sample_ghost(float u) const noexcept {
        constexpr float probability = 0.04f;
        if (camera.ghost_intensity <= 0) return {};
        size_t count = 0;
        for (const auto& e : elements)
            if (!(e.flags & 1u)) ++count;
        if (count < 2) return {};
        if (u >= probability) return {.weight = 1 / (1 - probability)};
        const size_t pairs = count * (count - 1) / 2;
        size_t pick = std::min(pairs - 1, size_t(u / probability * pairs));
        // Enumerate the upper triangle by rows, excluding diaphragms.
        int front = -1;
        for (int i = 0; i < int(elements.size()); ++i) {
            if (elements[i].flags & 1u) continue;
            if (front < 0) {
                if (pick < --count)
                    front = i;
                else
                    pick -= count;
            } else if (pick-- == 0) {
                const float ar = elements[front].ar_reflectance * elements[i].ar_reflectance;
                return {front, i, ar * camera.ghost_intensity * pairs / probability};
            }
        }
        return {};
    }

    bool trace(Vec3f& p, Vec3f& d, bool from_film, Vec3f& front_normal, Ghost ghost = {}) const noexcept {
        const int count = int(elements.size());
        int i = from_film ? count - 1 : 0;
        float z = from_film ? elements.back().thickness : front_z;
        bool first = !from_film;
        while (i >= 0 && i < count) {
            const auto& e = elements[i];
            if (from_film ? d.z <= 0 : d.z >= 0) return false;
            Vec3f n;
            if (!intersect_surface(e, z, p, d, n, first) || !inside_aperture(e, p, camera.aperture_blades))
                return false;
            first = false;
            if (i == 0) front_normal = n;
            if (!(e.flags & 1u)) {
                const Vec3f facing = from_film ? -n : n;
                const float c = -dot(facing, d);
                if (!(c > 0)) return false;
                if ((from_film && i == ghost.front) || (!from_film && i == ghost.rear)) {
                    d = normalize(d + (2 * c) * facing);
                    if (!from_film) ghost = {};
                    from_film = !from_film;
                } else {
                    const float after = index(e);
                    const float before = i > 0 ? index(elements[i - 1]) : 1;
                    const float eta = from_film ? after / before : before / after;
                    const float t2 = 1 - sqr(eta) * (1 - c * c);
                    if (t2 <= 0) return false;
                    d = normalize(eta * d + (eta * c - std::sqrt(t2)) * facing);
                }
            }
            if (from_film) {
                if (--i >= 0) z += elements[i].thickness;
            } else {
                ++i;
                z -= e.thickness;
            }
        }
        return from_film ? d.z > 0 : d.z < 0;
    }

    float film_area() const noexcept { return sqr(camera.sensor_width) * camera.height / camera.width; }
    float front_area() const noexcept { return kPi * sqr(elements.front().aperture_radius); }

    float exposure(float cos_film) const noexcept { return kPi * sqr(pupil_radius / pupil_z) * sqr(sqr(cos_film)); }

    // Conservation of etendue: cos(theta) dA dOmega is invariant from film to front surface.
    // Factor the joint ray density using the same projected-area proposal as camera connections.
    void pdf(Vec3f n, Vec3f dir, float cos_film, float& pos, float& angle) const noexcept {
        pos = 1e6f * n.z / front_area();
        angle = front_area() * dot(n, dir) / (n.z * film_area() * exposure(cos_film));
    }

    bool reverse(Vec3f p, Vec3f dir, Vec2f& pixel, float& pos, float& angle) const noexcept {
        Vec3f n, d = -dir;
        if (!trace(p, d, false, n)) return false;
        const Vec3f pupil = p + d * ((pupil_z - p.z) / d.z);
        if (sqr(pupil.x) + sqr(pupil.y) > sqr(pupil_radius)) return false;
        const Vec3f sensor = p - d * (p.z / d.z);
        if (!raster(camera, {-sensor.x, -sensor.y}, camera.sensor_width, pixel)) return false;
        pdf(n, dir, -d.z, pos, angle);
        return true;
    }
};

} // namespace

CameraRaySample generate_camera_ray(const CompiledScene& scene, Vec2f pixel, Vec2f u_lens, float u_time,
                                    float wavelength_nm, float u_ghost) noexcept {
    const auto& c = scene.camera;
    const auto to_world = from_gpu_mat4(c.camera_to_world);
    CameraRaySample result;
    Vec3f p, d;
    if (c.type == CAM_REALISTIC_LENS) {
        const Lens lens(scene, wavelength_nm);
        if (!lens.valid()) return {.valid = false};
        const Vec2f sensor = -project(c, pixel, c.sensor_width);
        const Vec2f target = warp::square_to_concentric_disk(u_lens) * lens.pupil_radius;
        p = {sensor.x, sensor.y, 0};
        d = normalize(Vec3f{target.x, target.y, lens.pupil_z} - p);
        const float cosine = d.z;
        Vec3f n;
        const Ghost ghost = lens.sample_ghost(u_ghost);
        if (!lens.trace(p, d, true, n, ghost)) return {.valid = false};
        lens.pdf(n, d, cosine, result.pdf_pos, result.pdf_dir);
        const float pupil_weight = lens.exposure(cosine);
        result.weight = Color3f{pupil_weight * ghost.weight};
        result.rr_scale = pupil_weight > 1e-6f ? 1.0f / pupil_weight : 1.0f;
        p *= 1e-3f;
    } else {
        const Vec2f screen = project(c, pixel, view_width(c));
        p = sample_aperture(scene, u_lens, result.pdf_pos);
        const float focus = thin_lens(c) ? c.focus_distance : 1;
        d = normalize(Vec3f{screen.x, screen.y, 1} * focus - p);
        result.pdf_dir = view_pdf(c, d.z);
    }
    result.ray.origin = to_world.transform_point(p);
    result.ray.dir = normalize(to_world.transform_vector(d));
    result.ray.wavelength_nm = wavelength_nm;
    result.ray.time = lerp(c.shutter_open, c.shutter_close, u_time);
    return result;
}

CameraConnectSample sample_camera_wi(const CompiledScene& scene, const Vec3f& ref, Vec2f u_lens, float,
                                     float wavelength_nm) noexcept {
    const auto& c = scene.camera;
    const Vec3f local = from_gpu_mat4(c.world_to_camera).transform_point(ref);
    CameraConnectSample result;
    float pos_pdf, importance, cosine;
    Vec3f p;
    if (c.type == CAM_REALISTIC_LENS) {
        const Lens lens(scene, wavelength_nm);
        if (!lens.valid()) return {};
        const auto& front = lens.elements.front();
        const Vec2f xy = warp::square_to_concentric_disk(u_lens) * front.aperture_radius;
        float sag;
        Vec3f gradient;
        if (!surface(front, xy, sag, gradient)) return {};
        p = {xy.x, xy.y, lens.front_z - sag};
        const Vec3f d = normalize(local * 1e3f - p);
        float angle;
        if (!lens.reverse(p, d, result.raster_pos, pos_pdf, angle)) return {};
        const Vec3f n = normalize(gradient);
        cosine = dot(n, d);
        importance = 1e6f / lens.film_area();
        p *= 1e-3f;
    } else {
        p = sample_aperture(scene, u_lens, pos_pdf);
        const Vec3f d = normalize(local - p);
        if (!project_view(c, p, d, result.raster_pos)) return {};
        cosine = d.z;
        importance = pos_pdf * view_pdf(c, cosine) / cosine;
    }
    result.lens_pos = from_gpu_mat4(c.camera_to_world).transform_point(p);
    result.distance = length(result.lens_pos - ref);
    if (result.distance <= 0 || cosine <= 0 || pos_pdf <= 0) return {};
    result.wi = (result.lens_pos - ref) / result.distance;
    result.pdf = pos_pdf * sqr(result.distance) / cosine;
    result.weight = Color3f{importance / result.pdf};
    result.valid = true;
    return result;
}

void eval_camera_pdf(const CompiledScene& scene, const Ray& ray, float& pos, float& angle) noexcept {
    const auto& c = scene.camera;
    const auto to_camera = from_gpu_mat4(c.world_to_camera);
    const Vec3f p = to_camera.transform_point(ray.origin);
    const Vec3f d = normalize(to_camera.transform_vector(ray.dir));
    pos = angle = 0;
    Vec2f pixel;
    if (c.type == CAM_REALISTIC_LENS) {
        const Lens lens(scene, ray.wavelength_nm);
        if (lens.valid()) lens.reverse(1e3f * p, d, pixel, pos, angle);
        return;
    }
    if (std::abs(p.z) > kEpsilon || !project_view(c, p, d, pixel)) return;
    if (!thin_lens(c)) {
        if (length_squared(p) > sqr(kEpsilon)) return;
        pos = 1;
    } else if (custom_bokeh(scene)) {
        const Vec2f uv = Vec2f{p.x, p.y} / (2 * c.aperture_radius) + Vec2f{0.5f};
        if (uv.x < 0 || uv.y < 0 || uv.x > 1 || uv.y > 1) return;
        pos = scene.bokeh_dist.pdf(uv) / (4 * sqr(c.aperture_radius));
    } else if (sqr(p.x) + sqr(p.y) <= sqr(c.aperture_radius)) {
        pos = kInvPi / sqr(c.aperture_radius);
    }
    if (pos > 0) angle = view_pdf(c, d.z);
}

} // namespace lucent
