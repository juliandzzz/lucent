#include <lucent/accel/accel.hpp>
#include <lucent/core/warp.hpp>

#include <array>
#include <stdexcept>

namespace lucent {
namespace detail {
Bounds3f instance_bounds(const CompiledScene&, uint32_t);
}

void BvhTree::build(const std::vector<Bounds3f>& bounds, const std::vector<Vec3f>& centroids) {
    nodes.clear();
    prim_indices.clear();
    root_bounds = {};
    if (bounds.size() > 0x3fffffffu) throw std::length_error("BVH primitive count exceeds 30 bits");
    for (uint32_t i = 0; i < bounds.size(); ++i) {
        const auto& b = bounds[i];
        if (!b.is_empty() && is_finite(b.min) && is_finite(b.max)) prim_indices.push_back(i);
    }
    if (prim_indices.empty()) return;
    auto center = [&](uint32_t i) {
        if (i < centroids.size() && is_finite(centroids[i])) return centroids[i];
        return 0.5f * bounds[i].min + 0.5f * bounds[i].max;
    };
    struct Bin {
        Bounds3f box;
        uint32_t count = 0;
        void add(const Bounds3f& b, uint32_t size = 1) {
            box.extend(b);
            count += size;
        }
        float cost() const { return count ? count * box.surface_area() : 0; }
    };
    auto split = [&](auto&& self, uint32_t id, uint32_t first, uint32_t count, int depth) -> void {
        auto begin = prim_indices.begin() + first, end = begin + count;
        Bounds3f box, centers;
        for (auto it = begin; it != end; ++it) {
            box.extend(bounds[*it]);
            centers.extend(center(*it));
        }
        nodes[id] = {box.min.x, box.min.y, box.min.z, first, box.max.x, box.max.y, box.max.z, count};
        if (count <= 4 || depth == 63) return;
        auto bin = [&](uint32_t i, int axis) {
            double lo = centers.min[axis], extent = double(centers.max[axis]) - lo;
            return std::clamp(int(16 * ((center(i)[axis] - lo) / extent)), 0, 15);
        };
        float best = (count - 1) * box.surface_area();
        int axis = -1, cut = 0;
        for (int k = 0; k < 3; ++k) {
            if (!(centers.max[k] > centers.min[k])) continue;
            std::array<Bin, 16> bins{};
            for (auto it = begin; it != end; ++it)
                bins[bin(*it, k)].add(bounds[*it]);
            std::array<Bin, 16> suffix = bins;
            for (int i = 14; i >= 0; --i)
                suffix[i].add(suffix[i + 1].box, suffix[i + 1].count);
            Bin left;
            for (int i = 1; i < 16; ++i) {
                left.add(bins[i - 1].box, bins[i - 1].count);
                if (!left.count || !suffix[i].count) continue;
                float cost = left.cost() + suffix[i].cost();
                if (cost < best) {
                    best = cost;
                    axis = k;
                    cut = i;
                }
            }
        }
        if (axis < 0) return;
        auto mid = std::partition(begin, end, [&](uint32_t i) { return bin(i, axis) < cut; });
        uint32_t n = mid - begin;
        if (!n || n == count) return;
        uint32_t child = nodes.size();
        nodes[id].left_or_first = child;
        nodes[id].count_axis = uint32_t(axis) << 30;
        nodes.resize(child + 2);
        self(self, child, first, n, depth + 1);
        self(self, child + 1, first + n, count - n, depth + 1);
    };
    nodes.emplace_back();
    split(split, 0, 0, prim_indices.size(), 0);
    root_bounds = nodes.front().bounds();
}

namespace {

template <typename F> void build_tree(BvhTree& tree, size_t count, F bounds) {
    std::vector<Bounds3f> boxes(count);
    std::vector<Vec3f> centers(count);
    for (uint32_t i = 0; i < count; ++i) {
        boxes[i] = bounds(i);
        centers[i] = boxes[i].centroid();
    }
    tree.build(boxes, centers);
}

// Explicit parallel slabs avoid 0*infinity when a ray lies on a box face.
bool clip(const Bounds3f& box, const Ray& ray, float& near, float& far) noexcept {
    for (int axis = 0; axis < 3; ++axis) {
        float p = ray.origin[axis], d = ray.dir[axis];
        if (!d) {
            if (p < box.min[axis] || p > box.max[axis]) return false;
        } else {
            float a = (box.min[axis] - p) / d, b = (box.max[axis] - p) / d;
            near = std::max(near, std::min(a, b));
            far = std::min(far, std::max(a, b));
            if (near > far) return false;
        }
    }
    return true;
}

template <typename F>
bool traverse(const BvhTree& tree, const Ray& ray, float& closest, uint32_t& steps, F visit) noexcept {
    if (tree.nodes.empty()) return false;
    struct Entry {
        uint32_t id;
        float near;
    };
    std::array<Entry, 64> stack;
    int size = 0;
    auto push = [&](uint32_t id) {
        float a = ray.t_min, b = closest;
        if (clip(tree.nodes[id].bounds(), ray, a, b)) stack[size++] = {id, a};
    };
    push(0);
    while (size) {
        auto entry = stack[--size];
        if (entry.near > closest) continue;
        ++steps;
        const auto& node = tree.nodes[entry.id];
        if (node.is_leaf()) {
            for (uint32_t i = 0; i < node.prim_count(); ++i)
                if (visit(tree.prim_indices[node.left_or_first + i])) return true;
        } else {
            int base = size;
            push(node.left_or_first);
            push(node.left_or_first + 1);
            if (size == base + 2 && stack[base].near < stack[base + 1].near) std::swap(stack[base], stack[base + 1]);
        }
    }
    return false;
}

struct LocalHit {
    float t = kInfinity;
    Vec3f n{}, smooth{}, du{}, dv{};
    Vec2f uv{};
    float v = 0;
};

bool triangle(const CompiledScene& s, uint32_t idx, const Ray& ray, LocalHit& h) noexcept {
    const auto& tri = s.triangles[idx];
    auto p = [&](uint32_t i) { return from_gpu_vec3(s.vertices[i].pos_u); };
    auto a = p(tri.i0), e1 = p(tri.i1) - a, e2 = p(tri.i2) - a;
    auto r = cross(ray.dir, e2);
    float det = dot(e1, r);
    if (std::abs(det) < 1e-8f) return false;
    auto delta = ray.origin - a;
    float b = dot(delta, r) / det;
    if (b < 0 || b > 1) return false;
    auto q = cross(delta, e1);
    float c = dot(ray.dir, q) / det;
    if (c < 0 || b + c > 1) return false;
    h.t = dot(e2, q) / det;
    if (h.t < ray.t_min || h.t >= ray.t_max) return false;
    auto uv = [&](uint32_t i) { return Vec2f{s.vertices[i].pos_u.w, s.vertices[i].normal_v.w}; };
    auto n = [&](uint32_t i) { return from_gpu_vec3(s.vertices[i].normal_v); };
    Vec2f st = uv(tri.i0), s1 = uv(tri.i1) - st, s2 = uv(tri.i2) - st;
    h.uv = st + b * s1 + c * s2;
    h.n = cross(e1, e2);
    h.smooth = (1 - b - c) * n(tri.i0) + b * n(tri.i1) + c * n(tri.i2);
    float d = s1.x * s2.y - s1.y * s2.x;
    if (std::abs(d) > 1e-12f) {
        h.du = (s2.y * e1 - s1.y * e2) / d;
        h.dv = (s1.x * e2 - s2.x * e1) / d;
    }
    return true;
}

Frame surface_frame(Vec3f n, Vec3f du, Vec3f dv) noexcept {
    Vec3f x = du - dot(n, du) * n;
    if (length_squared(x) < 1e-16f) return Frame::from_normal(n);
    x = normalize(x);
    Vec3f y = cross(n, x);
    return {x, dot(y, dv) < 0 ? -y : y, n};
}

template <bool shadow>
SurfaceHit trace(const CompiledScene& s, const BvhTree& tlas, const std::vector<BvhTree>& meshes,
                 const std::vector<BvhTree>& hair, const Ray& ray, Sampler* sampler) noexcept {
    SurfaceHit hit{};
    float limit = ray.t_max;
    if (!(ray.t_min < limit) || !is_finite(ray.dir) || !is_finite(ray.origin)) return hit;
    traverse(tlas, ray, limit, hit.bvh_steps, [&](uint32_t idx) {
        const auto& instance = s.instances[idx];
        if (shadow && (instance.flags & 1)) return false;
        const auto tr = s.instance_transform(idx, ray.time);
        Ray local = tr.inverse_ray(ray);
        auto accept = [&](const LocalHit& h, uint32_t prim) {
            if (!(h.t >= ray.t_min && h.t < limit)) return false;
            auto p = ray.at(h.t);
            if (sampler && instance.alpha_tex_idx != LU_INVALID_INDEX &&
                sampler->next_1d() >= eval_texture_scalar(s, instance.alpha_tex_idx, h.uv, p))
                return false;
            limit = local.t_max = hit.t = h.t;
            hit.instance_idx = idx;
            if constexpr (shadow) return true;
            hit.material_idx = instance.material_idx;
            hit.light_idx = instance.light_idx;
            hit.prim_idx = prim;
            hit.is_medium_boundary = instance.flags & 1;
            hit.position = p;
            hit.uv = h.uv;
            hit.geom_normal = tr.apply_normal(h.n);
            hit.front_face = dot(ray.dir, hit.geom_normal) < 0;
            auto n = length_squared(h.smooth) > 0 ? tr.apply_normal(h.smooth) : hit.geom_normal;
            if (dot(n, hit.geom_normal) < 0) n = -n;
            auto du = tr.apply_vector(h.du), dv = tr.apply_vector(h.dv);
            hit.shading_frame = surface_frame(n, du, dv);
            if (instance.normal_tex_idx != LU_INVALID_INDEX && instance.normal_strength > 0) {
                auto tex = eval_texture(s, instance.normal_tex_idx, h.uv, p);
                Vec3f ts{(2 * tex.r - 1) * instance.normal_strength, (2 * tex.g - 1) * instance.normal_strength,
                         2 * tex.b - 1};
                auto mapped = normalize(hit.shading_frame.to_world(ts));
                if (length_squared(mapped) > 0) hit.shading_frame = surface_frame(mapped, du, dv);
            }
            hit.is_hair = instance.shape_type == SHAPE_HAIR_CURVES;
            hit.hair_tangent = hit.is_hair ? normalize(du) : Vec3f{};
            hit.hair_v = h.v;
            return false;
        };
        auto id = instance.shape_idx;
        LocalHit h{};
        switch (instance.shape_type) {
        case SHAPE_TRIANGLE_MESH:
            return traverse(meshes[id], local, limit, hit.bvh_steps, [&](uint32_t i) {
                uint32_t tri = i + s.meshes[id].tri_offset;
                LocalHit m{};
                return triangle(s, tri, local, m) && accept(m, tri);
            });
        case SHAPE_HAIR_CURVES:
            return traverse(hair[id], local, limit, hit.bvh_steps, [&](uint32_t i) {
                uint32_t curve = i + s.hair_sets[id].curve_offset;
                return intersect_hair_curve(s.hair_curves[curve], local, h.t, h.n, h.du, h.uv, h.v) && accept(h, curve);
            });
        case SHAPE_SDF:
            return intersect_sdf(s, id, local, h.t, h.n, h.uv) && accept(h, 0);
        case SHAPE_RECTANGLE: {
            if (!local.dir.z) return false;
            h.t = -local.origin.z / local.dir.z;
            auto p = local.at(h.t);
            if (std::abs(p.x) > 1 || std::abs(p.y) > 1) return false;
            h.uv = {(p.x + 1) * 0.5f, (p.y + 1) * 0.5f};
            h.n = {0, 0, 1};
            h.du = {1, 0, 0};
            h.dv = {0, 1, 0};
            return accept(h, 0);
        }
        case SHAPE_SPHERE: {
            float a = length_squared(local.dir);
            if (!a) return false;
            float b = -dot(local.dir, local.origin) / a;
            float h2 = (1 - length_squared(local.at(b))) / a;
            if (h2 < 0) return false;
            float dt = std::sqrt(h2);
            for (float t : {b - dt, b + dt}) {
                if (t < ray.t_min || t >= limit) continue;
                h.t = t;
                h.n = normalize(local.at(t));
                h.du = {-h.n.z, 0, h.n.x};
                h.dv = cross(h.n, h.du);
                h.uv = warp::direction_to_equirect_uv(h.n);
                if (accept(h, 0)) return true;
            }
            return false;
        }
        default:
            return false;
        }
    });
    return hit;
}

} // namespace

AccelScene::AccelScene(const CompiledScene& s)
    : m_scene(s), m_mesh_blases(s.meshes.size()), m_hair_blases(s.hair_sets.size()) {
    for (size_t i = 0; i < s.meshes.size(); ++i) {
        const auto& mesh = s.meshes[i];
        build_tree(m_mesh_blases[i], mesh.tri_count, [&](uint32_t j) {
            const auto& tri = s.triangles[mesh.tri_offset + j];
            Bounds3f box;
            for (auto v : {tri.i0, tri.i1, tri.i2})
                box.extend(from_gpu_vec3(s.vertices[v].pos_u));
            return box;
        });
    }
    for (size_t i = 0; i < s.hair_sets.size(); ++i) {
        const auto& set = s.hair_sets[i];
        build_tree(m_hair_blases[i], set.curve_count,
                   [&](uint32_t j) { return hair_curve_bounds(s.hair_curves[set.curve_offset + j]); });
    }
    build_tree(m_tlas, s.instances.size(), [&](uint32_t i) { return detail::instance_bounds(s, i); });
}

GpuBvhData AccelScene::pack_gpu_bvh() const {
    GpuBvhData data;
    data.tlas_nodes = m_tlas.nodes;
    data.tlas_indices = m_tlas.prim_indices;

    uint64_t nodes = 0, indices = 0;
    for (const auto* trees : {&m_mesh_blases, &m_hair_blases}) {
        for (const auto& tree : *trees) {
            nodes += tree.nodes.size();
            indices += tree.prim_indices.size();
        }
    }
    if (nodes > LU_INVALID_INDEX || indices > LU_INVALID_INDEX)
        throw std::length_error("Packed GPU BVH exceeds 32-bit offsets");
    data.blas_nodes.reserve(nodes);
    data.blas_indices.reserve(indices);

    auto append = [&](const std::vector<BvhTree>& trees, std::vector<uint32_t>& roots) {
        roots.reserve(trees.size());
        for (const auto& tree : trees) {
            const uint32_t node_base = data.blas_nodes.size();
            const uint32_t idx_base = data.blas_indices.size();
            roots.push_back(tree.nodes.empty() ? LU_INVALID_INDEX : node_base);
            for (auto node : tree.nodes) {
                node.left_or_first += node.is_leaf() ? idx_base : node_base;
                data.blas_nodes.push_back(node);
            }
            data.blas_indices.insert(data.blas_indices.end(), tree.prim_indices.begin(), tree.prim_indices.end());
        }
    };
    append(m_mesh_blases, data.mesh_blas_root);
    append(m_hair_blases, data.hair_blas_root);
    return data;
}

SurfaceHit AccelScene::intersect(const Ray& ray, Sampler* sampler) const noexcept {
    return trace<false>(m_scene, m_tlas, m_mesh_blases, m_hair_blases, ray, sampler);
}

bool AccelScene::occluded(const Ray& ray, Sampler* sampler) const noexcept {
    return trace<true>(m_scene, m_tlas, m_mesh_blases, m_hair_blases, ray, sampler).valid();
}

namespace detail {

// Only ratio-tracked shadows subtract the cell control. Woodcock flights and
// their RGB likelihoods must still see the full extinction.
float track_medium(const CompiledScene& scene, uint32_t index, const Ray& ray, float start, float end, Sampler& rng,
                   Color3f& weight, MediumSamplePoint* hit, int channel) noexcept {
    const auto& m = scene.media[index];
    const double speed = length(ray.dir);
    double optical_depth = -1;
    float distance = kInfinity;
    auto track = [&](double t, double exit, float majorant, const Color3f* control = nullptr) {
        const double rate = speed * majorant;
        // Carry the unspent optical depth across faces, consuming no samples
        // for empty cells or for additional subdivisions of a uniform cell.
        while (t < exit) {
            if (optical_depth < 0) optical_depth = -std::log1p(-double(rng.next_1d()));
            double capacity = (exit - t) * rate;
            if (optical_depth >= capacity) {
                optical_depth -= capacity;
                break;
            }
            t += optical_depth / rate;
            optical_depth = -1;
            auto point = eval_medium_point(scene, index, ray.at(float(t)));
            auto extinction = point.sigma_a + point.sigma_s;
            if (control) extinction = extinction - *control;
            if (hit && rng.next_1d() < extinction[channel] / majorant) {
                *hit = point;
                distance = float(t);
                return true;
            }
            for (int i = 0; i < 3; ++i)
                weight[i] *= std::max(0.f, 1 - extinction[i] / majorant);
            if (weight.is_black()) return true;
            // Only relative channel likelihoods matter for a null history.
            if (hit) weight /= weight.max_component();
        }
        return false;
    };
    if (!m.macro_nx) {
        track(start, end, m.sigma_s.w);
        return distance;
    }

    // Amanatides-Woo in ray parameter space. Parallel axes never advance.
    const Vec3f lo = from_gpu_vec3(m.bounds_min), hi = from_gpu_vec3(m.bounds_max);
    const int size[] = {int(m.macro_nx), int(m.macro_ny), int(m.macro_nz)};
    int cell[3], step[3];
    double next[3], delta[3];
    for (int i = 0; i < 3; ++i) {
        double width = (double(hi[i]) - lo[i]) / size[i];
        double origin = double(ray.origin[i]) - lo[i];
        double d = ray.dir[i];
        double p = (origin + d * start) / width;
        cell[i] = int(std::clamp(p, 0., double(size[i] - 1)));
        step[i] = d > 0 ? 1 : -1;
        double face = (cell[i] + (d > 0)) * width;
        next[i] = d == 0 ? kInfinity : (face - origin) / d;
        delta[i] = d == 0 ? kInfinity : width / std::abs(d);
    }
    double t = start;
    while (t < end) {
        int axis = next[0] < next[1] ? 0 : 1;
        if (next[2] < next[axis]) axis = 2;
        double exit = std::min(double(end), next[axis]);
        const size_t offset = m.macro_offset + (size_t(cell[2]) * m.macro_ny + cell[1]) * m.macro_nx + cell[0];
        const float majorant = scene.volume_macro_majorants[offset];
        if (majorant > 0 && t < exit) {
            const float minorant = hit ? 0 : scene.volume_macro_minorants[offset];
            if (minorant > 0) {
                const auto sigma = from_gpu_color(m.sigma_a) + from_gpu_color(m.sigma_s);
                const auto control = sigma * (minorant / sigma.max_component());
                weight *= exp_color(control * -float((exit - t) * speed));
                if (weight.is_black()) break;
                if (majorant > minorant && track(t, exit, majorant - minorant, &control)) break;
            } else if (track(t, exit, majorant)) {
                break;
            }
        }
        t = std::max(t, exit);
        cell[axis] += step[axis];
        if (cell[axis] < 0 || cell[axis] >= size[axis]) break;
        next[axis] += delta[axis];
    }
    return distance;
}

} // namespace detail

Color3f AccelScene::transmittance(const Ray& ray, uint32_t medium, Sampler& rng) const noexcept {
    Color3f tr = Color3f::white();
    float speed = length(ray.dir);
    Ray segment = ray;
    float start = ray.t_min;
    while (segment.t_min < ray.t_max && speed > 0) {
        auto h = intersect(segment, &rng);
        if (h.valid() && !h.is_medium_boundary) return {};
        float a = start, b = std::min(h.t, ray.t_max);
        if (medium < m_scene.media.size()) {
            const auto& m = m_scene.media[medium];
            if (m.type == MEDIUM_HOMOGENEOUS) {
                auto extinction = from_gpu_color(m.sigma_a) + from_gpu_color(m.sigma_s);
                for (int i = 0; i < 3; ++i)
                    if (extinction[i] > 0) tr[i] *= std::exp(-extinction[i] * (b - a) * speed);
            } else if (m.sigma_s.w > 0 && clip({from_gpu_vec3(m.bounds_min), from_gpu_vec3(m.bounds_max)}, ray, a, b)) {
                detail::track_medium(m_scene, medium, ray, a, b, rng, tr, nullptr, 0);
                if (tr.is_black()) return {};
            }
        }
        if (!h.valid()) break;
        const auto& i = m_scene.instances[h.instance_idx];
        medium = h.front_face ? i.interior_medium_idx : i.exterior_medium_idx;
        if (!h.front_face && medium == LU_INVALID_INDEX) medium = m_scene.global_medium_idx;
        start = h.t;
        segment.t_min = std::nextafter(start, kInfinity);
        // An SDF hit is a tolerance band rather than an exact root. Leave that band
        // before the next query, without shortening the optical integration interval.
        if (i.shape_type == SHAPE_SDF) {
            auto local = m_scene.instance_transform(h.instance_idx, ray.time).inverse_vector(ray.dir);
            segment.t_min = std::max(segment.t_min, start + kEpsilon / length(local));
        }
    }
    return tr;
}

} // namespace lucent
