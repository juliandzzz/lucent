#include <lucent/scene/scene.hpp>

#include <stdexcept>
#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>

namespace lucent {
namespace {

AnimatedTransform unpack(const GpuAnimatedTransform& a) {
    return {from_gpu_vec3(a.t0),
            from_gpu_vec3(a.t1),
            {a.r0.x, a.r0.y, a.r0.z, a.r0.w},
            {a.r1.x, a.r1.y, a.r1.z, a.r1.w},
            from_gpu_vec3(a.s0),
            from_gpu_vec3(a.s1),
            true};
}

void flatten(const Distribution2D& dist, std::vector<float>& marginal, std::vector<float>& conditional) {
    const auto& mcdf = dist.marginal().cdf();
    marginal.assign(mcdf.begin(), mcdf.end());
    conditional.clear();
    for (const auto& row : dist.conditionals()) {
        const auto& rcdf = row.cdf();
        conditional.insert(conditional.end(), rcdf.begin(), rcdf.end());
    }
}

void importance(CompiledScene& s, uint32_t idx, bool env) {
    const auto& t = s.textures[idx];
    uint32_t w = t.width ? t.width : 256, h = t.height ? t.height : (env ? 128 : 256);
    std::vector<float> weights(size_t(w) * h);
    for (uint32_t y = 0; y < h; ++y) {
        float v = (y + 0.5f) / h, jacobian = env ? std::sin(kPi * v) : 1;
        for (uint32_t x = 0; x < w; ++x)
            weights[size_t(y) * w + x] = jacobian * eval_texture_scalar(s, idx, {(x + 0.5f) / w, v});
    }
    if (env) {
        s.env_dist.build(weights, w, h);
        flatten(s.env_dist, s.env_marginal_cdf, s.env_cond_cdf);
        float norm = s.env_dist.integral();
        for (auto& f : weights)
            f = norm > 0 ? std::max(0.f, f) / norm : 1;
        s.env_pdf_table = std::move(weights);
    } else {
        s.bokeh_dist.build(weights, w, h);
        flatten(s.bokeh_dist, s.bokeh_marginal_cdf, s.bokeh_cond_cdf);
        s.camera.bokeh_integral = s.bokeh_dist.integral();
        s.camera.bokeh_width = w;
        s.camera.bokeh_height = h;
    }
}

void area_light(CompiledScene& s, uint32_t index) {
    auto& inst = s.instances[index];
    const auto& m = s.materials[inst.material_idx];
    if (m.emission_tex_idx == LU_INVALID_INDEX && from_gpu_color(m.emission_const).is_black()) return;
    GpuLight l{};
    l.instance_idx = index;
    l.tex_idx = m.emission_tex_idx;
    l.radiance = m.emission_const;
    l.radiance.w = 1;
    auto x = s.instance_transform(index, 0);
    if (inst.shape_type == SHAPE_RECTANGLE) {
        l.type = LIGHT_AREA_RECT;
        l.position_radius = to_gpu4(x.apply_point({-1, -1, 0}));
        auto dx = x.apply_vector({2, 0, 0}), dy = x.apply_vector({0, 2, 0});
        l.dir_power = to_gpu4(dx);
        l.edge_y_pad = to_gpu4(dy);
        l.area = length(cross(dx, dy));
    } else if (inst.shape_type == SHAPE_SPHERE) {
        l.type = LIGHT_AREA_SPHERE;
        float r = length(x.apply_vector({1, 0, 0}));
        l.position_radius = to_gpu4(x.apply_point({}), r);
        l.area = kFourPi * r * r;
    } else if (inst.shape_type == SHAPE_TRIANGLE_MESH) {
        l.type = LIGHT_AREA_MESH;
        const auto& mesh = s.meshes[inst.shape_idx];
        l.tri_offset = mesh.tri_offset;
        l.tri_count = mesh.tri_count;
        l.cdf_offset = s.mesh_light_cdfs.size();
        auto vertex = [&](uint32_t i) { return from_gpu_vec3(s.vertices[i].pos_u); };
        double area = 0;
        s.mesh_light_cdfs.push_back(0);
        for (uint32_t i = 0; i < l.tri_count; ++i) {
            const auto& t = s.triangles[l.tri_offset + i];
            Vec3f a = vertex(t.i0);
            area += 0.5 * length(cross(x.apply_vector(vertex(t.i1) - a), x.apply_vector(vertex(t.i2) - a)));
            s.mesh_light_cdfs.push_back(float(area));
        }
        l.area = float(area);
        if (l.area > 0)
            for (uint32_t i = 1; i <= l.tri_count; ++i)
                s.mesh_light_cdfs[l.cdf_offset + i] /= l.area;
    } else {
        throw std::invalid_argument("area lights require a sphere, rectangle or triangle mesh");
    }
    if (!(l.area > 0 && is_finite(l.area))) throw std::invalid_argument("invalid emitter area");
    inst.light_idx = s.lights.size();
    s.lights.push_back(l);
}

struct FacetPoly {
    Vec3f n{};
    float d = 0.0f;
    std::vector<Vec3f> verts; // CCW convex polygon in world space
    uint32_t plane_idx = 0;
};

std::vector<Vec3f> convex_hull_on_plane(const std::vector<Vec3f>& pts, const Vec3f& n, float d) {
    if (pts.size() < 3) return {};
    const Frame f = Frame::from_normal(n);
    struct P2 {
        float x, y;
    };
    std::vector<P2> p2;
    p2.reserve(pts.size());
    for (const auto& p : pts)
        p2.push_back({dot(p, f.tangent), dot(p, f.bitangent)});
    std::sort(p2.begin(), p2.end(), [](const P2& a, const P2& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    std::vector<P2> uniq;
    for (const auto& q : p2) {
        if (uniq.empty() || std::abs(q.x - uniq.back().x) > 1e-6f || std::abs(q.y - uniq.back().y) > 1e-6f)
            uniq.push_back(q);
    }
    if (uniq.size() < 3) return {};
    auto cross2 = [](const P2& o, const P2& a, const P2& b) {
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    };
    std::vector<P2> h;
    for (const auto& q : uniq) {
        while (h.size() >= 2 && cross2(h[h.size() - 2], h.back(), q) <= 1e-10f)
            h.pop_back();
        h.push_back(q);
    }
    const size_t lower = h.size();
    for (int i = int(uniq.size()) - 2; i >= 0; --i) {
        while (h.size() > lower && cross2(h[h.size() - 2], h.back(), uniq[i]) <= 1e-10f)
            h.pop_back();
        h.push_back(uniq[i]);
    }
    if (h.size() > 1) h.pop_back();
    if (h.size() < 3) return {};
    std::vector<Vec3f> out;
    out.reserve(h.size());
    for (const auto& q : h)
        out.push_back(n * d + f.tangent * q.x + f.bitangent * q.y);
    return out;
}

std::vector<Vec3f> clip_poly_halfspace(const std::vector<Vec3f>& poly, const Vec3f& plane_n, float plane_d) {
    // Keep points with dot(plane_n, p) >= plane_d.
    if (poly.size() < 3) return {};
    std::vector<Vec3f> out;
    out.reserve(poly.size() + 1);
    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec3f& a = poly[i];
        const Vec3f& b = poly[(i + 1) % n];
        const float da = dot(plane_n, a) - plane_d;
        const float db = dot(plane_n, b) - plane_d;
        if (da >= -1e-7f) out.push_back(a);
        if ((da >= 0.0f) != (db >= 0.0f)) {
            const float denom = da - db;
            if (std::abs(denom) > 1e-12f) out.push_back(a + (b - a) * std::clamp(da / denom, 0.0f, 1.0f));
        }
    }
    return out.size() >= 3 ? out : std::vector<Vec3f>{};
}

std::vector<Vec3f> project_and_clip_to_facet(const std::vector<Vec3f>& src, const Vec3f& back_dir,
                                             const FacetPoly& dst) {
    // Project vertices along back_dir onto dst plane, requiring forward travel t > 1e-6f.
    const float denom = dot(dst.n, back_dir);
    if (std::abs(denom) < 1e-5f) return {};
    // t(p) = (dst.d - dot(dst.n, p)) / denom > 1e-6f
    const Vec3f hs_n = denom > 0.0f ? -dst.n : dst.n;
    const float hs_d = denom > 0.0f ? -(dst.d - 1e-6f * denom) : (dst.d - 1e-6f * denom);
    auto clipped = clip_poly_halfspace(src, hs_n, hs_d);
    if (clipped.size() < 3) return {};
    for (auto& p : clipped) {
        const float t = (dst.d - dot(dst.n, p)) / denom;
        p = p + back_dir * t;
    }
    // Clip projected polygon against every inward edge normal of convex polygon dst.verts.
    const size_t m = dst.verts.size();
    for (size_t i = 0; i < m && clipped.size() >= 3; ++i) {
        const Vec3f& e0 = dst.verts[i];
        const Vec3f& e1 = dst.verts[(i + 1) % m];
        const Vec3f en = cross(dst.n, e1 - e0);
        const float el = length(en);
        if (el < 1e-10f) continue;
        const Vec3f u = en / el;
        clipped = clip_poly_halfspace(clipped, u, dot(u, e0) - 1e-6f);
    }
    if (clipped.size() < 3) return {};
    float area2 = 0.0f;
    for (size_t i = 1; i + 1 < clipped.size(); ++i)
        area2 += dot(dst.n, cross(clipped[i] - clipped[0], clipped[i + 1] - clipped[0]));
    return std::abs(area2) > 1e-11f ? clipped : std::vector<Vec3f>{};
}

float ray_bounds_exit(const Vec3f& o, const Vec3f& d, const Bounds3f& b, float fallback) {
    if (b.is_empty()) return fallback;
    float t_far = fallback;
    for (int axis = 0; axis < 3; ++axis) {
        const float di = axis == 0 ? d.x : (axis == 1 ? d.y : d.z);
        const float oi = axis == 0 ? o.x : (axis == 1 ? o.y : o.z);
        const float lo = axis == 0 ? b.min.x : (axis == 1 ? b.min.y : b.min.z);
        const float hi = axis == 0 ? b.max.x : (axis == 1 ? b.max.y : b.max.z);
        if (std::abs(di) > 1e-8f) {
            const float t1 = (lo - oi) / di;
            const float t2 = (hi - oi) / di;
            const float tmax = std::max(t1, t2);
            if (tmax > 0.0f) t_far = std::min(t_far, tmax);
        }
    }
    return std::max(0.0f, t_far);
}

bool smooth_triangle(const CompiledScene& s, const GpuTriangle& tri) {
    const auto n = [&](uint32_t i) { return from_gpu_vec3(s.vertices[i].normal_v); };
    return n(tri.i0) != n(tri.i1) || n(tri.i0) != n(tri.i2);
}

void build_m06(CompiledScene& s) {
    s.m06_nodes.clear();
    if (std::ranges::none_of(s.lights, [](const auto& l) { return l.type == LIGHT_DIRECTIONAL; })) return;
    struct Leaf {
        uint32_t prim, ownership;
        Vec3f center, direction;
    };
    struct SheetCandidate {
        uint32_t inst_idx;
        std::vector<Leaf> leaves;
    };
    std::vector<SheetCandidate> candidates;
    for (uint32_t ii = 0; ii < s.instances.size(); ++ii) {
        auto& inst = s.instances[ii];
        if (!(inst.flags & LU_INSTANCE_REFRACTIVE_CASTER) || (inst.flags & LU_INSTANCE_FACET_CASTER) ||
            inst.shape_type != SHAPE_TRIANGLE_MESH || inst.normal_tex_idx != LU_INVALID_INDEX ||
            inst.alpha_tex_idx != LU_INVALID_INDEX)
            continue;
        const auto& mesh = s.meshes[inst.shape_idx];
        if (!mesh.tri_count) continue;
        const auto pos = [&](uint32_t i) { return from_gpu_vec3(s.vertices[i].pos_u); };
        const auto normal = [&](uint32_t i) { return normalize(from_gpu_vec3(s.vertices[i].normal_v)); };
        // Single-interface k=1 M06 targets open refractive sheets (not closed multi-interface solids
        // like glass vessels or closed droplets, and not hemispherical droplet swarms per U11).
        std::unordered_map<uint64_t, uint32_t> edge_uses;
        edge_uses.reserve(size_t(mesh.tri_count) * 3);
        std::unordered_set<uint32_t> seen_verts;
        seen_verts.reserve(size_t(mesh.tri_count) * 3);
        std::vector<Leaf> leaves;
        leaves.reserve(mesh.tri_count);
        Vec3f normal_sum{};
        for (uint32_t j = 0; j < mesh.tri_count; ++j) {
            const uint32_t id = mesh.tri_offset + j;
            const auto& t = s.triangles[id];
            const uint32_t v[] = {t.i0, t.i1, t.i2};
            uint32_t mask = 0;
            Vec3f direction{};
            for (int i = 0; i < 3; ++i) {
                const auto [a, b] = std::minmax(v[(i + 1) % 3], v[(i + 2) % 3]);
                const uint64_t ek = (uint64_t(a) << 32) | b;
                if (++edge_uses[ek] == 1u) mask |= 1u << i;
                if (seen_verts.insert(v[i]).second) mask |= 8u << i;
                Vec3f n = normal(v[i]);
                normal_sum += n;
                direction += n;
            }
            leaves.push_back({id, mask, (pos(t.i0) + pos(t.i1) + pos(t.i2)) / 3.0f, normalize(direction)});
        }
        const bool open_sheet = std::ranges::any_of(edge_uses, [](const auto& kv) { return kv.second == 1u; });
        if (!open_sheet) continue;
        if (length_squared(normal_sum) < 1e-12f) continue;
        const Vec3f root_axis = normalize(normal_sum);
        float root_spread = 0.0f;
        for (uint32_t v : seen_verts) {
            const Vec3f n = normal(v);
            root_spread = dot(root_axis, n) > 0.0f ? std::max(root_spread, length(cross(root_axis, n))) : 1.0f;
        }
        // Skip full-hemisphere/sphere caps where normal-cone pruning collapses (U11).
        if (root_spread >= 0.95f) continue;
        candidates.push_back({ii, std::move(leaves)});
        if (candidates.size() > 8) return;
    }
    for (auto& cand : candidates) {
        auto& inst = s.instances[cand.inst_idx];
        auto& leaves = cand.leaves;
        const auto pos = [&](uint32_t i) { return from_gpu_vec3(s.vertices[i].pos_u); };
        const auto normal = [&](uint32_t i) { return normalize(from_gpu_vec3(s.vertices[i].normal_v)); };
        // Compare centroid and normal ranges at a fixed fraction of the sheet size. A local scale
        // would keep splitting a tightly curled rim in position even when its normals fan out.
        const float normal_scale = length(s.meshes[inst.shape_idx].local_bounds.diagonal()) * 0.125f;
        auto build = [&](auto&& self, uint32_t lo, uint32_t hi) -> void {
            Bounds3f box, normals;
            Vec3f sum{};
            auto visit = [&](auto callback) {
                for (uint32_t j = lo; j < hi; ++j) {
                    const auto& t = s.triangles[leaves[j].prim];
                    for (auto v : {t.i0, t.i1, t.i2})
                        callback(v);
                }
            };
            visit([&](uint32_t v) {
                box.extend(pos(v));
                Vec3f n = normal(v);
                sum += n;
                normals.extend(n);
            });
            // A dense flat interior can pull the mean off the middle of the cap. Test both
            // axes against every vertex; neither positions nor normals are bounded by centroids.
            const Vec3f center = box.centroid(), mean = normalize(sum), mid_axis = normalize(normals.centroid());
            float radius2 = 0, mean2 = 0, mid2 = 0;
            visit([&](uint32_t v) {
                radius2 = std::max(radius2, length_squared(pos(v) - center));
                const Vec3f n = normal(v);
                mean2 = dot(mean, n) > 0 ? std::max(mean2, length_squared(cross(mean, n))) : 1.0f;
                mid2 = dot(mid_axis, n) > 0 ? std::max(mid2, length_squared(cross(mid_axis, n))) : 1.0f;
            });
            const Vec3f axis = mid2 < mean2 ? mid_axis : mean;
            constexpr float pad = 8 * std::numeric_limits<float>::epsilon();
            const float spread = std::min(1.0f, std::sqrt(std::min(mean2, mid2)) + pad);
            const auto index = s.m06_nodes.size();
            const bool leaf = hi - lo == 1;
            s.m06_nodes.push_back({to_gpu4(center, std::sqrt(radius2) * (1.0f + pad)), to_gpu4(axis, spread),
                                   cand.inst_idx, leaf ? leaves[lo].prim : LU_INVALID_INDEX, 0u,
                                   leaf ? leaves[lo].ownership : 0u});
            if (!leaf) {
                Bounds3f centers, directions;
                for (uint32_t j = lo; j < hi; ++j) {
                    centers.extend(leaves[j].center);
                    directions.extend(leaves[j].direction);
                }
                const int d = centers.max_extent_axis(), n = directions.max_extent_axis();
                const bool angular = directions.diagonal()[n] * normal_scale > centers.diagonal()[d];
                const float pivot = angular ? directions.centroid()[n] : centers.centroid()[d];
                auto key = [&](const Leaf& l) { return angular ? l.direction[n] : l.center[d]; };
                auto split = std::partition(leaves.begin() + lo, leaves.begin() + hi,
                                            [&](const Leaf& l) { return key(l) < pivot; });
                auto mid = static_cast<uint32_t>(split - leaves.begin());
                // Bound recursion even for coincident centroids or a single distant outlier.
                if (std::min(mid - lo, hi - mid) <= (hi - lo) / 16) {
                    mid = lo + (hi - lo) / 2;
                    std::nth_element(leaves.begin() + lo, leaves.begin() + mid, leaves.begin() + hi,
                                     [&](const Leaf& a, const Leaf& b) { return key(a) < key(b); });
                }
                self(self, lo, mid);
                self(self, mid, hi);
            }
            s.m06_nodes[index].end = static_cast<uint32_t>(s.m06_nodes.size());
        };
        build(build, 0, static_cast<uint32_t>(leaves.size()));
        inst.flags |= LU_INSTANCE_M06;
    }
}

void build_facet_beams(CompiledScene& s) {
    s.facet_planes.clear();
    s.facet_beams.clear();
    s.facet_beam_bounds = {};
    s.has_facet_beams = false;
    std::vector<uint32_t> dir_lights;
    for (uint32_t li = 0; li < s.lights.size(); ++li) {
        if (s.lights[li].type == LIGHT_DIRECTIONAL) dir_lights.push_back(li);
    }
    if (dir_lights.empty()) return;

    struct WordKey {
        uint32_t inst_idx, light_idx, k_rt;
        std::array<uint32_t, 4> planes;
        bool operator==(const WordKey&) const = default;
    };
    struct WordHash {
        size_t operator()(const WordKey& k) const noexcept {
            size_t h = k.inst_idx * 2654435761u ^ (k.light_idx * 40503u) ^ (k.k_rt * 97u);
            for (uint32_t p : k.planes)
                h = h * 1315423911u ^ (p + 0x9e3779b9u);
            return h;
        }
    };
    std::unordered_map<WordKey, uint32_t, WordHash> word_to_beam;
    struct BeamTube {
        Vec3f c, dir;
        float r, t_max;
    };
    std::vector<std::vector<BeamTube>> beam_tubes;
    std::vector<Bounds3f> beam_bounds;

    for (uint32_t ii = 0; ii < s.instances.size(); ++ii) {
        auto& inst = s.instances[ii];
        if (!(inst.flags & LU_INSTANCE_REFRACTIVE_CASTER) || inst.shape_type != SHAPE_TRIANGLE_MESH ||
            inst.animated_idx != LU_INVALID_INDEX || inst.shape_idx >= s.meshes.size() ||
            inst.material_idx >= s.materials.size())
            continue;
        const auto& m = s.materials[inst.material_idx];
        if (m.type != MAT_DIELECTRIC || std::abs(m.eta.x - 1.0f) < 1e-4f) continue;
        const auto& mesh = s.meshes[inst.shape_idx];
        if (mesh.tri_count == 0 || mesh.tri_count > 256) continue;
        const auto xf = s.instance_transform(ii, 0.0f);
        bool flat_shaded = true;
        struct RawTri {
            Vec3f v[3], n;
            float d;
        };
        std::vector<RawTri> rtris;
        rtris.reserve(mesh.tri_count);
        for (uint32_t t = 0; t < mesh.tri_count; ++t) {
            const auto& tri = s.triangles[mesh.tri_offset + t];
            if (smooth_triangle(s, tri)) {
                flat_shaded = false;
                break;
            }
            const Vec3f p0 = xf.apply_point(from_gpu_vec3(s.vertices[tri.i0].pos_u));
            const Vec3f p1 = xf.apply_point(from_gpu_vec3(s.vertices[tri.i1].pos_u));
            const Vec3f p2 = xf.apply_point(from_gpu_vec3(s.vertices[tri.i2].pos_u));
            const Vec3f cr = cross(p1 - p0, p2 - p0);
            const float cl = length(cr);
            if (cl < 1e-12f) continue;
            const Vec3f ng = cr / cl;
            for (uint32_t vi : {tri.i0, tri.i1, tri.i2}) {
                const Vec3f ln = from_gpu_vec3(s.vertices[vi].normal_v);
                if (length_squared(ln) > 1e-12f) {
                    const Vec3f wn = xf.apply_normal(ln);
                    if (std::abs(dot(wn, ng)) < 0.999f) {
                        flat_shaded = false;
                        break;
                    }
                }
            }
            if (!flat_shaded) break;
            rtris.push_back({{p0, p1, p2}, ng, dot(ng, p0)});
        }
        if (!flat_shaded || rtris.size() < 4) continue;

        // Group coplanar triangles into convex facets.
        struct Group {
            Vec3f n;
            float d;
            std::vector<Vec3f> pts;
        };
        std::vector<Group> groups;
        for (const auto& rt : rtris) {
            bool matched = false;
            for (auto& g : groups) {
                if (dot(g.n, rt.n) > 0.9995f && std::abs(g.d - rt.d) < 2e-4f) {
                    g.pts.push_back(rt.v[0]);
                    g.pts.push_back(rt.v[1]);
                    g.pts.push_back(rt.v[2]);
                    matched = true;
                    break;
                }
            }
            if (!matched) groups.push_back({rt.n, rt.d, {rt.v[0], rt.v[1], rt.v[2]}});
        }
        std::vector<FacetPoly> facets;
        facets.reserve(groups.size());
        for (const auto& g : groups) {
            auto hull = convex_hull_on_plane(g.pts, g.n, g.d);
            if (hull.size() < 3) continue;
            const uint32_t pidx = static_cast<uint32_t>(s.facet_planes.size());
            s.facet_planes.push_back(GpuFacetPlane{to_gpu4(g.n, g.d)});
            facets.push_back({g.n, g.d, std::move(hull), pidx});
        }
        if (facets.size() < 4) continue;

        const bool dispersive = m.sss_dispersion.w > 1.0f;
        const std::array<float, 5> lambdas = {380.0f, 445.0f, 520.0f, 610.0f, 720.0f};
        const size_t n_lam = dispersive ? lambdas.size() : 1u;
        const float reach_cap = std::max(0.6f, 20.0f * inst.bound.w);
        bool inst_has_beams = false;

        for (uint32_t li : dir_lights) {
            const Vec3f D = normalize(from_gpu_vec3(s.lights[li].dir_power));
            for (size_t wli = 0; wli < n_lam; ++wli) {
                const float ior = dispersive ? cauchy_ior(m.eta.x, m.sss_dispersion.w, lambdas[wli]) : m.eta.x;
                if (ior <= 1.0001f) continue;
                auto register_beam = [&](uint32_t k, uint32_t rt_bits, const std::array<uint32_t, 4>& p_idx,
                                         const std::vector<Vec3f>& p0, const Vec3f& d0) {
                    // Extrude exit polygon p0 along -d0 (toward receiver) to bound receiver volume.
                    Bounds3f bb{};
                    const Vec3f to_recv = -d0;
                    Vec3f poly_c{};
                    for (const auto& pt : p0)
                        poly_c += pt;
                    poly_c /= float(p0.size());
                    float poly_r = 0.0f;
                    float t_max = 0.0f;
                    for (const auto& pt : p0) {
                        poly_r = std::max(poly_r, length(pt - poly_c));
                        bb.extend(pt);
                        const float t_ext = ray_bounds_exit(pt, to_recv, s.world_bounds, reach_cap);
                        t_max = std::max(t_max, t_ext);
                        bb.extend(pt + to_recv * t_ext);
                    }
                    const Vec3f pad{2e-3f, 2e-3f, 2e-3f};
                    bb.min = bb.min - pad;
                    bb.max = bb.max + pad;
                    const uint32_t k_rt = (k & 0xFu) | ((rt_bits & 0xFu) << 4);
                    const WordKey key{ii, li, k_rt, p_idx};
                    auto it = word_to_beam.find(key);
                    uint32_t bi = 0;
                    if (it == word_to_beam.end()) {
                        bi = static_cast<uint32_t>(s.facet_beams.size());
                        word_to_beam.emplace(key, bi);
                        GpuFacetBeam b{};
                        b.inst_idx = ii;
                        b.light_idx = li;
                        b.k_rt = k_rt;
                        b.material_idx = inst.material_idx;
                        for (uint32_t j = 0; j < 4; ++j)
                            b.plane_idx[j] = p_idx[j];
                        s.facet_beams.push_back(b);
                        beam_tubes.emplace_back();
                        beam_bounds.push_back(bb);
                    } else {
                        bi = it->second;
                        beam_bounds[bi].extend(bb);
                    }
                    beam_tubes[bi].push_back(BeamTube{poly_c, to_recv, poly_r, t_max});
                    s.facet_beam_bounds.extend(bb);
                    inst_has_beams = true;
                };

                // Helper: try exiting solid through face f0 from inside direction d_in (dot(n0, d_in) < 0).
                auto try_exit_to_receiver = [&](uint32_t k, uint32_t rt_bits, std::array<uint32_t, 4> p_idx,
                                                const std::vector<Vec3f>& prev_poly, const Vec3f& d_in, size_t prev_f) {
                    for (size_t f0 = 0; f0 < facets.size(); ++f0) {
                        if (f0 == prev_f) continue;
                        const auto& F0 = facets[f0];
                        const float cos_in = dot(F0.n, d_in);
                        if (cos_in >= -1e-4f) continue; // d_in must move away from F0 into the solid
                        const Vec3f d_par = (d_in - F0.n * cos_in) * ior;
                        const float sin2_out = length_squared(d_par);
                        if (sin2_out >= 1.0f - 1e-6f) continue; // TIR prevents air-to-solid entry
                        const Vec3f d0 = d_par - F0.n * std::sqrt(1.0f - sin2_out);
                        auto p0 = project_and_clip_to_facet(prev_poly, -d_in, F0);
                        if (p0.empty()) continue;
                        p_idx[0] = F0.plane_idx;
                        register_beam(k, rt_bits, p_idx, p0, d0);
                    }
                };

                // Enumerate light-side exit faces f_last (dot(n_last, D) > 0): TT, TRT, TRRT.
                for (size_t fl = 0; fl < facets.size(); ++fl) {
                    const auto& FL = facets[fl];
                    const float cos_out = dot(FL.n, D);
                    if (cos_out <= 1e-4f) continue;
                    const Vec3f d_par = (D - FL.n * cos_out) / ior;
                    const float sin2_in = length_squared(d_par);
                    if (sin2_in >= 1.0f - 1e-6f) continue;
                    const Vec3f d_l = d_par + FL.n * std::sqrt(1.0f - sin2_in);

                    // 1. TT (k=2, rt=0b00): f0 -> fl -> D
                    try_exit_to_receiver(2u, 0u, {0, FL.plane_idx, 0, 0}, FL.verts, d_l, fl);

                    // 2. TRT (k=3, rt=0b010) and TRRT (k=4, rt=0b0110)
                    for (size_t fr1 = 0; fr1 < facets.size(); ++fr1) {
                        if (fr1 == fl) continue;
                        const auto& FR1 = facets[fr1];
                        const float c1 = dot(FR1.n, d_l);
                        if (c1 >= -1e-4f) continue; // reflected ray d_l must go into solid from FR1
                        auto p1 = project_and_clip_to_facet(FL.verts, -d_l, FR1);
                        if (p1.empty()) continue;
                        const Vec3f d_r1 = d_l - FR1.n * (2.0f * c1); // approaches FR1 from inside
                        try_exit_to_receiver(3u, 0b0010u, {0, FR1.plane_idx, FL.plane_idx, 0}, p1, d_r1, fr1);

                        // TRRT: second internal reflection on fr2
                        for (size_t fr2 = 0; fr2 < facets.size(); ++fr2) {
                            if (fr2 == fr1) continue;
                            const auto& FR2 = facets[fr2];
                            const float c2 = dot(FR2.n, d_r1);
                            if (c2 >= -1e-4f) continue;
                            auto p2 = project_and_clip_to_facet(p1, -d_r1, FR2);
                            if (p2.empty()) continue;
                            const Vec3f d_r2 = d_r1 - FR2.n * (2.0f * c2);
                            try_exit_to_receiver(4u, 0b0110u, {0, FR2.plane_idx, FR1.plane_idx, FL.plane_idx}, p2, d_r2,
                                                 fr2);
                        }
                    }
                }
            }
        }
        if (inst_has_beams) {
            inst.flags |= LU_INSTANCE_FACET_CASTER;
            s.has_facet_beams = true;
        }
    }

    // Build conservative 3D uniform beam-tube grid over facet_beam_bounds.
    if (!s.facet_beams.empty()) {
        constexpr uint32_t R = LU_FACET_GRID_RES;
        constexpr uint32_t N = R * R * R;
        const Vec3f gmin = s.facet_beam_bounds.min;
        const Vec3f raw_ext = s.facet_beam_bounds.max - gmin;
        const Vec3f gext{std::max(raw_ext.x, 1e-4f), std::max(raw_ext.y, 1e-4f), std::max(raw_ext.z, 1e-4f)};
        const Vec3f cell = gext / float(R);
        const float cell_r = 0.5f * length(cell) + 2e-3f;
        std::vector<std::vector<uint32_t>> buckets(N);
        for (uint32_t bi = 0; bi < s.facet_beams.size(); ++bi) {
            auto& b = s.facet_beams[bi];
            const auto& tubes = beam_tubes[bi];
            if (tubes.empty()) continue;
            Vec3f avg_c{};
            Vec3f avg_dir{};
            for (const auto& tb : tubes) {
                avg_c += tb.c;
                avg_dir += tb.dir;
            }
            avg_c /= float(tubes.size());
            const Vec3f to_recv_mid = length_squared(avg_dir) > 1e-12f ? normalize(avg_dir) : tubes[0].dir;
            float r_cone = 0.0f;
            float sin_cone = 0.02f;
            for (const auto& tb : tubes) {
                r_cone = std::max(r_cone, length(tb.c - avg_c) + tb.r);
                const float dp = std::clamp(dot(tb.dir, to_recv_mid), -1.0f, 1.0f);
                sin_cone = std::max(sin_cone, std::sqrt(std::max(0.0f, 1.0f - dp * dp)));
            }
            // Extra margin covers continuous wavelengths between the 5 sweep samples.
            float sin_step = 0.015f;
            for (size_t a = 0; a + 1 < tubes.size(); ++a) {
                const float dp = std::clamp(dot(tubes[a].dir, tubes[a + 1].dir), -1.0f, 1.0f);
                sin_step = std::max(sin_step, std::sqrt(std::max(0.0f, 1.0f - dp * dp)));
            }
            const Vec3f d_lo = -tubes.front().dir;
            const Vec3f d_hi = -tubes.back().dir;
            float max_dev = 0.008f;
            for (size_t a = 0; a < tubes.size(); ++a) {
                const float t = tubes.size() > 1 ? float(a) / float(tubes.size() - 1) : 0.0f;
                const Vec3f d_lin = normalize(lerp(d_lo, d_hi, t));
                const float dp = std::clamp(dot(-tubes[a].dir, d_lin), -1.0f, 1.0f);
                max_dev = std::max(max_dev, std::sqrt(std::max(0.0f, 1.0f - dp * dp)));
            }
            b.center_r = to_gpu4(avg_c, r_cone + 1.5e-3f);
            b.d0_sin = to_gpu4(-to_recv_mid, std::min(0.99f, sin_cone + 0.5f * sin_step + 0.008f));
            b.dir_lambda0 = to_gpu4(d_lo, 0.0f);
            b.dir_lambda1 = to_gpu4(d_hi, max_dev + 0.5f * sin_step + 0.008f);
            const float sin_spread = sin_step;
            auto idx3 = [&](const Vec3f& pt) -> std::array<int, 3> {
                return {
                    std::clamp(int((pt.x - gmin.x) / cell.x), 0, int(R) - 1),
                    std::clamp(int((pt.y - gmin.y) / cell.y), 0, int(R) - 1),
                    std::clamp(int((pt.z - gmin.z) / cell.z), 0, int(R) - 1),
                };
            };
            const auto lo = idx3(beam_bounds[bi].min);
            const auto hi = idx3(beam_bounds[bi].max);
            for (int iz = lo[2]; iz <= hi[2]; ++iz) {
                for (int iy = lo[1]; iy <= hi[1]; ++iy) {
                    for (int ix = lo[0]; ix <= hi[0]; ++ix) {
                        const Vec3f vc = gmin + Vec3f{(ix + 0.5f) * cell.x, (iy + 0.5f) * cell.y, (iz + 0.5f) * cell.z};
                        bool hit_tube = false;
                        for (const auto& tb : tubes) {
                            const Vec3f rel = vc - tb.c;
                            const float t = std::clamp(dot(rel, tb.dir), 0.0f, tb.t_max);
                            const float d = length(rel - tb.dir * t);
                            if (d <= tb.r + cell_r + t * sin_spread) {
                                hit_tube = true;
                                break;
                            }
                        }
                        if (hit_tube) buckets[(uint32_t(iz) * R + uint32_t(iy)) * R + uint32_t(ix)].push_back(bi);
                    }
                }
            }
        }
        s.facet_grid_offsets.resize(N + 1, 0);
        size_t total_refs = 0;
        for (uint32_t c = 0; c < N; ++c) {
            s.facet_grid_offsets[c] = static_cast<uint32_t>(total_refs);
            total_refs += buckets[c].size();
        }
        s.facet_grid_offsets[N] = static_cast<uint32_t>(total_refs);
        s.facet_grid_indices.reserve(total_refs);
        for (uint32_t c = 0; c < N; ++c)
            s.facet_grid_indices.insert(s.facet_grid_indices.end(), buckets[c].begin(), buckets[c].end());
    }
}
} // namespace

Transform CompiledScene::instance_transform(uint32_t idx, float time) const noexcept {
    const auto& i = instances[idx];
    if (i.animated_idx == LU_INVALID_INDEX) return {from_gpu_mat4(i.to_world), from_gpu_mat4(i.to_local)};
    return unpack(animated_transforms[i.animated_idx]).interpolate(time);
}

namespace detail {

Bounds3f instance_bounds(const CompiledScene& s, uint32_t idx) {
    const auto& i = s.instances[idx];
    Bounds3f b;
    switch (i.shape_type) {
    case SHAPE_TRIANGLE_MESH:
        b = s.meshes[i.shape_idx].local_bounds;
        break;
    case SHAPE_HAIR_CURVES:
        b = s.hair_sets[i.shape_idx].local_bounds;
        break;
    case SHAPE_RECTANGLE:
        b = {{-1, -1, 0}, {1, 1, 0}};
        break;
    case SHAPE_SPHERE:
        b = {Vec3f(-1), Vec3f(1)};
        break;
    case SHAPE_SDF: {
        const auto& sdf = s.sdf_objects[i.shape_idx];
        b = {from_gpu_vec3(sdf.bounds_min), from_gpu_vec3(sdf.bounds_max)};
        break;
    }
    }
    if (i.animated_idx == LU_INVALID_INDEX) return s.instance_transform(idx, 0).apply_bounds(b);
    auto a = unpack(s.animated_transforms[i.animated_idx]);
    auto bounds = a.motion_bounds(b);
    // Enclose excursions between the 16 sampled poses using the second derivative of R(t) S(t) p.
    float cos_half = std::abs(a.r0.x * a.r1.x + a.r0.y * a.r1.y + a.r0.z * a.r1.z + a.r0.w * a.r1.w);
    float angle = 2 * safe_acos(cos_half);
    auto radius = max_vec(abs_vec(b.min), abs_vec(b.max));
    float curvature = sqr(angle) * length(radius * max_vec(abs_vec(a.s0), abs_vec(a.s1))) +
                      2 * angle * length(radius * (a.s1 - a.s0));
    Vec3f margin(curvature / (8 * 16 * 16));
    return {bounds.min - margin, bounds.max + margin};
}

void compile_scene(CompiledScene& s) {
    for (uint32_t i = 0; i < s.instances.size(); ++i) {
        const auto wb = instance_bounds(s, i);
        s.world_bounds.extend(wb);
        auto& inst = s.instances[i];
        if (inst.shape_type == SHAPE_SPHERE && inst.animated_idx == LU_INVALID_INDEX) {
            const auto tr = s.instance_transform(i, 0.0f);
            const float r = std::max({length(tr.apply_vector({1, 0, 0})), length(tr.apply_vector({0, 1, 0})),
                                      length(tr.apply_vector({0, 0, 1}))});
            inst.bound = to_gpu4(tr.apply_point({}), r);
        } else {
            inst.bound = to_gpu4(wb.centroid(), 0.5f * length(wb.diagonal()));
        }
        area_light(s, i);
    }
    if (s.camera.bokeh_tex_idx != LU_INVALID_INDEX) importance(s, s.camera.bokeh_tex_idx, false);
    float radius = s.world_bounds.is_empty() ? 1 : std::max(1e-3f, 0.5f * length(s.world_bounds.diagonal()));
    std::vector<float> power;
    for (auto& l : s.lights) {
        float value = from_gpu_color(l.radiance).luminance();
        if (l.type == LIGHT_ENVIRONMENT) {
            if (l.tex_idx != LU_INVALID_INDEX) {
                importance(s, l.tex_idx, true);
                value *= 2 * kPi * kPi * s.env_dist.integral();
            } else
                value *= kFourPi;
            value *= l.radiance.w * kPi * sqr(radius);
        } else if (l.type == LIGHT_PHYSICAL_SKY) {
            float half_angle = std::clamp(l.dir_power.w, 1e-4f, kHalfPi);
            float sun_omega = kFourPi * sqr(std::sin(0.5f * half_angle));
            float scale = std::max(0.0f, l.position_radius.w);
            value *= sun_omega * scale * kPi * sqr(radius);
        } else if (l.type == LIGHT_DIRECTIONAL)
            value *= kPi * sqr(radius);
        else if (l.type != LIGHT_POINT) {
            if (l.tex_idx != LU_INVALID_INDEX) {
                const auto& t = s.textures[l.tex_idx];
                if (t.width && t.height) {
                    double sum = 0;
                    size_t count = size_t(t.width) * t.height;
                    for (size_t j = 0; j < count; ++j)
                        sum += from_gpu_color(s.texture_pixels[t.pixel_offset + j]).luminance();
                    value *= float(sum / count);
                } else
                    value *=
                        0.5f * (from_gpu_color(t.color0) + from_gpu_color(t.type == TEX_CONSTANT ? t.color0 : t.color1))
                                   .luminance();
            }
            value *= kPi * l.area;
        }
        power.push_back(value);
    }
    // Defensive power+uniform mixture prevents nearby area/point lights from starving
    // behind huge distant directional or physical-sky world-sphere power estimates.
    double total_power = 0.0;
    size_t active_lights = 0;
    for (float p : power) {
        if (p > 0.0f) {
            total_power += p;
            ++active_lights;
        }
    }
    if (total_power > 0.0 && active_lights > 1) {
        const double floor_weight = total_power / double(active_lights);
        for (float& p : power) {
            if (p > 0.0f) p = float(0.5 * double(p) + 0.5 * floor_weight);
        }
    }
    s.light_dist.build(power);
    for (size_t i = 0; i < power.size(); ++i)
        s.lights[i].selection_prob = s.light_dist.discrete_pmf(i);

    // Precompute local multi-light + split-sky proposal metadata (Wave 2: N <= 16 lights, <= 16 continuous slots).
    s.local_light_cats = 0;
    s.local_light_cont_slots = 0;
    s.local_light_slot_map.fill(0xFFu);
    s.sky_sun_direct = {};
    s.env_mean_lum = 0.0f;
    s.sky_mean_upper = 0.0f;
    s.sky_mean_lower = 0.0f;
    if (s.lights.size() >= 2 && s.lights.size() <= 16) {
        uint32_t cats = 0, cont = 0;
        for (uint32_t li = 0; li < s.lights.size(); ++li) {
            const auto& l = s.lights[li];
            if (l.type == LIGHT_POINT || l.type == LIGHT_DIRECTIONAL) {
                cats += 1u;
            } else if (l.type == LIGHT_PHYSICAL_SKY) {
                s.local_light_slot_map[li] = static_cast<uint8_t>(cont);
                cont += 3u;
                cats += 3u;
                const Vec3f sun = from_gpu_vec3(l.dir_power);
                const float cap = 2.0f * sqr(std::sin(0.5f * std::clamp(l.dir_power.w, 1e-6f, kHalfPi)));
                const float omega = kTwoPi * cap;
                const Color3f sunlight = from_gpu_color(l.radiance) * l.position_radius.w;
                const Color3f rayleigh{0.058f, 0.135f, 0.33f};
                const Color3f mie{0.021f * std::clamp(l.radiance.w, 1.0f, 12.0f)};
                const Color3f tau = rayleigh + mie;
                const float solar_mass = 1.0f / std::sqrt(sqr(std::max(sun.y, 0.0f)) + 0.001f);
                const Color3f direct_tr = exp_color(tau * -solar_mass);
                s.sky_sun_direct = sunlight * direct_tr * omega;
                double sum_u = 0.0, sum_g = 0.0;
                uint32_t cnt_u = 0, cnt_g = 0;
                constexpr uint32_t kN = 512u;
                constexpr float kGolden = 2.39996323f;
                for (uint32_t k = 0; k < kN; ++k) {
                    const float y = 1.0f - (float(k) + 0.5f) * (2.0f / float(kN));
                    const float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
                    const float phi = float(k) * kGolden;
                    const Vec3f d{r * std::cos(phi), y, r * std::sin(phi)};
                    Color3f le = eval_physical_sky(l, d);
                    if (d.y >= 0.0f && length_squared(d - sun) <= 2.0f * cap) le -= sunlight * direct_tr;
                    const float lum = std::max(0.0f, le.luminance());
                    if (d.y >= 0.0f) {
                        sum_u += double(lum);
                        ++cnt_u;
                    } else {
                        sum_g += double(lum);
                        ++cnt_g;
                    }
                }
                s.sky_mean_upper = cnt_u ? float(sum_u / double(cnt_u)) : 0.0f;
                s.sky_mean_lower = cnt_g ? float(sum_g / double(cnt_g)) : 0.0f;
            } else {
                s.local_light_slot_map[li] = static_cast<uint8_t>(cont);
                cont += 1u;
                cats += 1u;
                if (l.type == LIGHT_ENVIRONMENT) {
                    if (l.tex_idx != LU_INVALID_INDEX && !s.env_dist.empty())
                        s.env_mean_lum =
                            from_gpu_color(l.radiance).luminance() * l.radiance.w * 0.5f * kPi * s.env_dist.integral();
                    else
                        s.env_mean_lum = from_gpu_color(l.radiance).luminance() * l.radiance.w;
                }
            }
        }
        if (cats >= 2u && cats <= 18u && cont <= 16u) {
            s.local_light_cats = cats;
            s.local_light_cont_slots = cont;
        }
    }

    // Classify architectural thin-glass panes (transparent shadows with exact MIS) and curved
    // refractive dielectric casters (Manifold Next Event Estimation).
    s.has_thin_glass = false;
    s.has_refractive_casters = false;
    for (uint32_t i = 0; i < s.instances.size(); ++i) {
        auto& inst = s.instances[i];
        if ((inst.flags & LU_INSTANCE_MEDIUM_BOUNDARY) || inst.light_idx != LU_INVALID_INDEX ||
            inst.material_idx >= s.materials.size())
            continue;
        const auto& m = s.materials[inst.material_idx];
        const bool is_dielectric = m.type == MAT_DIELECTRIC;
        bool thin = (inst.flags & LU_INSTANCE_THIN_GLASS) != 0u;
        if (!thin && is_dielectric) {
            if (inst.shape_type == SHAPE_RECTANGLE) {
                thin = true;
            } else if (inst.shape_type == SHAPE_TRIANGLE_MESH && inst.shape_idx < s.meshes.size()) {
                const auto& mesh = s.meshes[inst.shape_idx];
                if (mesh.tri_count > 0 && mesh.tri_count <= 12) {
                    Bounds3f lb{};
                    bool smooth = false;
                    for (uint32_t t = 0; t < mesh.tri_count; ++t) {
                        const auto& tri = s.triangles[mesh.tri_offset + t];
                        smooth |= smooth_triangle(s, tri);
                        lb.extend(from_gpu_vec3(s.vertices[tri.i0].pos_u));
                        lb.extend(from_gpu_vec3(s.vertices[tri.i1].pos_u));
                        lb.extend(from_gpu_vec3(s.vertices[tri.i2].pos_u));
                    }
                    const Vec3f d = lb.diagonal();
                    const auto x = s.instance_transform(i, 0.0f);
                    std::array<float, 3> ext{length(x.apply_vector({d.x, 0, 0})), length(x.apply_vector({0, d.y, 0})),
                                             length(x.apply_vector({0, 0, d.z}))};
                    std::ranges::sort(ext);
                    if (!smooth && ext[2] > 0.0f && ext[0] < 0.04f * ext[2] && ext[1] > 0.05f * ext[2]) thin = true;
                }
            }
        }
        if (thin) {
            inst.flags |= LU_INSTANCE_THIN_GLASS;
            s.has_thin_glass = true;
        } else if (is_dielectric && std::abs(m.eta.x - 1.0f) > 1e-4f &&
                   (inst.shape_type == SHAPE_SPHERE || inst.shape_type == SHAPE_TRIANGLE_MESH)) {
            inst.flags |= LU_INSTANCE_REFRACTIVE_CASTER;
            s.has_refractive_casters = true;
        }
    }
    build_facet_beams(s);
    build_m06(s);
}

} // namespace detail
} // namespace lucent
