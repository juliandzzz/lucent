#include <lucent/scene/scene.hpp>
#include <lucent/core/warp.hpp>

#include <bit>
#include <charconv>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace lucent {
namespace {

void fan(RawMeshData& mesh, const std::vector<uint32_t>& face) {
    if (face.size() < 3) throw std::runtime_error("incomplete face");
    for (size_t i = 2; i < face.size(); ++i)
        mesh.indices.insert(mesh.indices.end(), {face[0], face[i - 1], face[i]});
}

// Accumulate by position index, not UV seam, and preserve any authored normals.
void finish(RawMeshData& m, const std::vector<uint32_t>& positions = {}, size_t count = 0) {
    if (m.indices.empty()) throw std::runtime_error("no triangles");
    std::vector<Vec3f> sums(positions.empty() ? m.vertices.size() : count);
    auto key = [&](uint32_t i) { return positions.empty() ? i : positions[i]; };
    auto point = [&](uint32_t i) { return from_gpu_vec3(m.vertices.at(i).pos_u); };
    for (size_t i = 0; i < m.indices.size(); i += 3) {
        auto a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
        Vec3f n = cross(point(b) - point(a), point(c) - point(a));
        for (auto j : {a, b, c})
            sums[key(j)] += n;
    }
    for (size_t i = 0; i < m.vertices.size(); ++i) {
        auto& v = m.vertices[i];
        Vec3f n = from_gpu_vec3(v.normal_v);
        if (!is_finite(point(i)) || !is_finite(n) || !is_finite(v.pos_u.w) || !is_finite(v.normal_v.w))
            throw std::runtime_error("non-finite vertex");
        if (length_squared(n) == 0) n = sums[key(i)];
        v.normal_v = to_gpu4(normalize(n), v.normal_v.w);
        m.bounds.extend(point(i));
    }
}

enum class Scalar { none, i8, u8, i16, u16, i32, u32, f32, f64 };
Scalar scalar_type(const std::string& s) {
    if (s == "char" || s == "int8") return Scalar::i8;
    if (s == "uchar" || s == "uint8") return Scalar::u8;
    if (s == "short" || s == "int16") return Scalar::i16;
    if (s == "ushort" || s == "uint16") return Scalar::u16;
    if (s == "int" || s == "int32") return Scalar::i32;
    if (s == "uint" || s == "uint32") return Scalar::u32;
    if (s == "float" || s == "float32") return Scalar::f32;
    if (s == "double" || s == "float64") return Scalar::f64;
    throw std::runtime_error("unknown PLY property type: " + s);
}

template <typename T> double binary(std::istream& in) {
    std::array<char, sizeof(T)> data{};
    in.read(data.data(), data.size());
    if constexpr (std::endian::native == std::endian::big) std::ranges::reverse(data);
    return std::bit_cast<T>(data);
}

double scalar(std::istream& in, bool ascii, Scalar type) {
    if (ascii) {
        double d;
        in >> d;
        return d;
    }
    switch (type) {
    case Scalar::i8:
        return binary<int8_t>(in);
    case Scalar::u8:
        return binary<uint8_t>(in);
    case Scalar::i16:
        return binary<int16_t>(in);
    case Scalar::u16:
        return binary<uint16_t>(in);
    case Scalar::i32:
        return binary<int32_t>(in);
    case Scalar::u32:
        return binary<uint32_t>(in);
    case Scalar::f32:
        return binary<float>(in);
    case Scalar::f64:
        return binary<double>(in);
    default:
        throw std::runtime_error("missing PLY scalar type");
    }
}

uint32_t index_value(double d) {
    if (!(d >= 0 && d < LU_INVALID_INDEX && std::floor(d) == d)) throw std::runtime_error("invalid index");
    return static_cast<uint32_t>(d);
}

struct Property {
    std::string name;
    Scalar type, count;
};
struct Element {
    std::string name;
    uint32_t count;
    std::vector<Property> props;
};

uint32_t obj_index(std::string_view text, size_t count) {
    int64_t i{};
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), i);
    if (ec != std::errc{} || end != text.data() + text.size() || i == 0) throw std::runtime_error("invalid OBJ index");
    i = i > 0 ? i - 1 : static_cast<int64_t>(count) + i;
    if (i < 0 || size_t(i) >= count || i >= LU_INVALID_INDEX) throw std::runtime_error("OBJ index out of bounds");
    return static_cast<uint32_t>(i);
}

} // namespace

Result<RawMeshData> load_ply_mesh(const std::filesystem::path& path) try {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    std::string line, format;
    std::getline(in, line);
    if (line != "ply" && line != "ply\r") throw std::runtime_error("missing PLY magic");
    std::vector<Element> elements;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string tag, type, count, name;
        row >> tag;
        if (tag == "end_header") break;
        if (tag == "format") row >> format;
        if (tag == "element") {
            double n;
            if (!(row >> name >> n)) throw std::runtime_error("bad PLY element");
            elements.push_back({name, index_value(n), {}});
        } else if (tag == "property") {
            if (elements.empty()) throw std::runtime_error("property without element");
            row >> type;
            if (type == "list") row >> count >> type;
            row >> name;
            elements.back().props.push_back(
                {name, scalar_type(type), count.empty() ? Scalar::none : scalar_type(count)});
        }
    }
    bool ascii = format == "ascii";
    if (!ascii && format != "binary_little_endian") throw std::runtime_error("unsupported PLY format");
    RawMeshData mesh;
    std::vector<uint32_t> face;
    for (const auto& e : elements) {
        if (e.props.empty()) throw std::runtime_error("element without properties");
        if (e.name == "vertex") {
            for (auto axis : {"x", "y", "z"})
                if (std::ranges::find(e.props, axis, &Property::name) == e.props.end())
                    throw std::runtime_error("missing vertex coordinate");
        }
        for (uint32_t i = 0; i < e.count; ++i) {
            GpuVertex v{};
            face.clear();
            for (const auto& p : e.props) {
                if (p.count != Scalar::none) {
                    auto size = index_value(scalar(in, ascii, p.count));
                    for (uint32_t j = 0; j < size; ++j) {
                        double d = scalar(in, ascii, p.type);
                        if (e.name == "face" && (p.name == "vertex_indices" || p.name == "vertex_index"))
                            face.push_back(index_value(d));
                    }
                    continue;
                }
                float d = static_cast<float>(scalar(in, ascii, p.type));
                if (e.name != "vertex") continue;
                if (p.name == "x")
                    v.pos_u.x = d;
                else if (p.name == "y")
                    v.pos_u.y = d;
                else if (p.name == "z")
                    v.pos_u.z = d;
                else if (p.name == "nx")
                    v.normal_v.x = d;
                else if (p.name == "ny")
                    v.normal_v.y = d;
                else if (p.name == "nz")
                    v.normal_v.z = d;
                else if (p.name == "u" || p.name == "s" || p.name == "texture_u")
                    v.pos_u.w = d;
                // Convert bottom-left PLY/Blender V to top-left Metal/image UV space
                else if (p.name == "v" || p.name == "t" || p.name == "texture_v")
                    v.normal_v.w = 1.0f - d;
            }
            if (e.name == "vertex") mesh.vertices.push_back(v);
            if (e.name == "face") fan(mesh, face);
        }
    }
    finish(mesh);
    return mesh;
} catch (const std::exception& e) {
    return std::unexpected(path.string() + ": " + e.what());
}

Result<RawMeshData> load_obj_mesh(const std::filesystem::path& path) try {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open OBJ");
    RawMeshData mesh;
    std::vector<Vec3f> positions, normals;
    std::vector<Vec2f> texcoords;
    std::vector<uint32_t> source, face;
    std::map<std::array<uint32_t, 3>, uint32_t> corners;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string tag, token;
        row >> tag;
        if (tag == "v" || tag == "vn") {
            Vec3f p;
            if (!(row >> p.x >> p.y >> p.z)) throw std::runtime_error("invalid OBJ vector");
            (tag == "v" ? positions : normals).push_back(p);
        } else if (tag == "vt") {
            Vec2f uv;
            if (!(row >> uv.x >> uv.y)) throw std::runtime_error("invalid OBJ texture coordinates");
            // Convert bottom-left OBJ V to top-left Metal/image UV space
            texcoords.push_back({uv.x, 1.0f - uv.y});
        } else if (tag == "f") {
            face.clear();
            while (row >> token && token[0] != '#') {
                std::string_view s(token);
                auto a = s.find('/');
                auto b = a == s.npos ? s.npos : s.find('/', a + 1);
                auto pi = obj_index(s.substr(0, a), positions.size());
                auto ti = a == s.npos || b == a + 1 ? LU_INVALID_INDEX
                                                    : obj_index(s.substr(a + 1, b - a - 1), texcoords.size());
                auto ni = b == s.npos ? LU_INVALID_INDEX : obj_index(s.substr(b + 1), normals.size());
                auto [it, inserted] = corners.try_emplace({pi, ti, ni}, mesh.vertices.size());
                if (inserted) {
                    Vec2f uv = ti == LU_INVALID_INDEX ? Vec2f{} : texcoords[ti];
                    Vec3f n = ni == LU_INVALID_INDEX ? Vec3f{} : normals[ni];
                    mesh.vertices.push_back({to_gpu4(positions[pi], uv.x), to_gpu4(n, uv.y)});
                    source.push_back(pi);
                }
                face.push_back(it->second);
            }
            fan(mesh, face);
        }
    }
    if (in.bad()) throw std::runtime_error("OBJ read failure");
    finish(mesh, source, positions.size());
    return mesh;
} catch (const std::exception& e) {
    return std::unexpected(path.string() + ": " + e.what());
}

RawMeshData make_unit_cube_mesh() {
    RawMeshData mesh;
    mesh.bounds = {Vec3f(-0.5f), Vec3f(0.5f)};
    for (int axis = 0; axis < 3; ++axis)
        for (float sign : {-1.f, 1.f}) {
            Vec3f n;
            n[axis] = sign;
            Frame f = Frame::from_normal(n);
            uint32_t i = mesh.vertices.size();
            for (float v : {0.f, 1.f})
                for (float u : {0.f, 1.f})
                    mesh.vertices.push_back({to_gpu4(f.to_world({u - 0.5f, v - 0.5f, 0.5f}), u), to_gpu4(n, v)});
            mesh.indices.insert(mesh.indices.end(), {i, i + 1, i + 3, i, i + 3, i + 2});
        }
    return mesh;
}

RawMeshData make_uv_sphere_mesh(uint32_t nu, uint32_t nv) {
    RawMeshData mesh;
    nu = std::max(nu, 3u);
    nv = std::max(nv, 2u);
    if (uint64_t(nu) + 1 > LU_INVALID_INDEX / (uint64_t(nv) + 1)) return mesh;
    mesh.bounds = {Vec3f(-1), Vec3f(1)};
    for (uint32_t y = 0; y <= nv; ++y)
        for (uint32_t x = 0; x <= nu; ++x) {
            Vec2f uv{float(x) / nu, float(y) / nv};
            Vec3f p = warp::equirect_uv_to_direction({x == nu ? 0.f : uv.x, uv.y});
            if (y == nv) p = {0, -1, 0};
            mesh.vertices.push_back({to_gpu4(p, uv.x), to_gpu4(p, uv.y)});
            if (x == nu || y == nv) continue;
            uint32_t a = y * (nu + 1) + x, b = a + nu + 1;
            if (y > 0) mesh.indices.insert(mesh.indices.end(), {a, a + 1, b});
            if (y + 1 < nv) mesh.indices.insert(mesh.indices.end(), {b, a + 1, b + 1});
        }
    return mesh;
}

} // namespace lucent
