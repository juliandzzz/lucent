#include <lucent/scene/scene.hpp>
#include <embedded_lens_presets.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace lucent {
namespace {

struct Preset {
    std::string_view name, file, fallback;
    uint32_t blades;
    float reflectance;
};

constexpr Preset presets[] = {
    {"nikkor_z_58_noct", "nikon_z_58_noct.txt", detail::kNikonZ58NoctData, 11, 0.002f},
    {"nikkor_z_50_f12", "nikon_z_50_f12.txt", detail::kNikonZ50F12Data, 9, 0.002f},
    {"nikkor_z_85_f12", "nikon_z_85_f12.txt", detail::kNikonZ85F12Data, 11, 0.002f},
    {"canon_rf_50_f12", "canon_rf_50_f12.txt", detail::kCanonRF50F12Data, 10, 0.0025f},
};

float number(const std::string& field) {
    char* end;
    const float value = std::strtof(field.c_str(), &end);
    if (end == field.c_str() || *end || !std::isfinite(value))
        throw std::invalid_argument("invalid lens value: " + field);
    return value;
}

struct Gap {
    float far, near;
};

// d0 is measured from the moving front vertex, whereas the scene measures
// focus from the sensor. Update both conjugates as the floating groups move.
void focus(std::vector<GpuLensElement>& elements, const std::vector<Gap>& gaps, double close_d0, double focus_mm) {
    if (elements.empty()) throw std::invalid_argument("empty lens prescription");
    auto& film_gap = elements.back().thickness;
    film_gap = gaps.back().far;
    for (int pass = 0; pass < 24; ++pass) {
        double d0 = focus_mm;
        for (const auto& e : elements)
            d0 -= e.thickness;
        if (!(d0 > 0)) throw std::invalid_argument("focus is inside the lens");
        const float fraction = float(std::min(close_d0 / d0, 1.0));
        // Paraxial reduced-angle trace from object to image, at the Fraunhofer d line.
        double height = 1, angle = 1 / d0, n = 1;
        bool stable = true;
        for (size_t i = 0; i < elements.size(); ++i) {
            auto& e = elements[i];
            if (e.curvature_radius) angle -= height * (e.ior - n) / e.curvature_radius;
            n = e.ior;
            if (i + 1 == elements.size()) break;
            const float gap = std::lerp(gaps[i].far, gaps[i].near, fraction);
            stable &= std::abs(gap - e.thickness) < 1e-5f;
            e.thickness = gap;
            height += angle * gap / n;
        }
        const float required = float(-height * n / angle);
        if (!(required > 0 && std::isfinite(required))) throw std::invalid_argument("no real image at requested focus");
        stable &= std::abs(required - film_gap) < 1e-5f;
        film_gap = required;
        if (stable) return;
    }
    throw std::invalid_argument("lens focus did not converge");
}

LensPresetResult parse_bench(std::istream& input, const Preset& preset, float focus_distance_m) {
    LensPresetResult lens;
    lens.default_blades = preset.blades;
    std::unordered_map<std::string, Gap> variables;
    std::unordered_map<std::string, size_t> surfaces;
    std::vector<Gap> gaps;
    float close_d0 = 0;
    std::string section, line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        std::array<std::string, 10> f;
        // Tabs, including adjacent delimiters, distinguish air from an omitted Abbe number.
        for (auto& field : f) {
            if (!std::getline(row, field, '\t')) break;
            field.erase(field.find_last_not_of(" \r") + 1);
            field.erase(0, field.find_first_not_of(' '));
        }
        if (f[0].empty()) continue;
        if (f[0][0] == '[') {
            section = f[0];
        } else if (section == "[variable distances]") {
            if (f[0] == "F-Number") {
                lens.full_open_f_number = number(f[1]);
                if (lens.full_open_f_number <= 0) throw std::invalid_argument("invalid F-Number");
            } else if (f[0] == "d0") {
                if (!f[2].empty() && f[2] != "undefined") close_d0 = number(f[2]);
                if (close_d0 < 0) throw std::invalid_argument("invalid close distance");
            } else if (f[0] == "Bf" || f[0].starts_with('d')) {
                const float far = number(f[1]);
                variables[f[0]] = {far, f[2].empty() || f[2] == "undefined" ? far : number(f[2])};
            }
        } else if (section == "[lens data]") {
            Gap gap;
            if (auto var = variables.find(f[2]); var != variables.end())
                gap = var->second;
            else
                gap.far = gap.near = number(f[2]);
            if (gap.far < 0 || gap.near < 0) throw std::invalid_argument("negative lens gap");
            if (f[1] == "FS") {
                // Field stops are not adjustable diaphragms. Keep the vertex spacing.
                if (!gaps.empty()) {
                    gaps.back().far += gap.far;
                    gaps.back().near += gap.near;
                }
                continue;
            }
            if (!surfaces.emplace(f[0], lens.elements.size()).second)
                throw std::invalid_argument("duplicate surface: " + f[0]);
            auto& e = lens.elements.emplace_back();
            if (f[1] == "AS")
                e.flags = 1u;
            else if (f[1] == "CG")
                e.flags = 4u;
            else if (f[1] != "Infinity")
                e.curvature_radius = number(f[1]);
            e.thickness = gap.far;
            gaps.push_back(gap);
            e.ior = f[3].empty() ? 1 : number(f[3]);
            e.aperture_radius = number(f[4]) * 0.5f;
            e.abbe_vd = f[5].empty() ? 0 : number(f[5]);
            e.ar_reflectance = e.flags & 1u ? 0 : preset.reflectance;
            if (e.ior < 1 || e.aperture_radius <= 0 || e.abbe_vd < 0)
                throw std::invalid_argument("invalid optical surface: " + f[0]);
        } else if (section == "[aspherical data]") {
            const auto it = surfaces.find(f[0]);
            if (it == surfaces.end()) throw std::invalid_argument("unknown asphere: " + f[0]);
            auto& e = lens.elements[it->second];
            if (e.flags) throw std::invalid_argument("invalid asphere: " + f[0]);
            e.flags |= 2u;
            auto coefficient = [&](size_t i) { return f[i].empty() ? 0.f : number(f[i]); };
            e.conic_k = coefficient(2);
            e.asph_4_10 = {coefficient(3), coefficient(4), coefficient(5), coefficient(6)};
            e.asph_12_16 = {coefficient(7), coefficient(8), coefficient(9), 0};
        }
    }
    if (input.bad()) throw std::runtime_error("lens read error");
    focus(lens.elements, gaps, close_d0, focus_distance_m * 1000.0);
    return lens;
}

} // namespace

Result<LensPresetResult> load_lens_preset_or_file(std::string_view name, const std::filesystem::path& base_dir,
                                                  float focus_distance_m) try {
    Preset preset{name, name, {}, 0, 0.004f};
    for (const auto& p : presets)
        if (p.name == name) preset = p;
    const std::filesystem::path path =
        preset.fallback.empty() ? std::filesystem::path(name) : std::filesystem::path("assets/lenses") / preset.file;
    for (const auto& root : {base_dir, base_dir / ".."}) {
        if (std::ifstream input(root / path); input) return parse_bench(input, preset, focus_distance_m);
    }
    if (preset.fallback.empty()) return std::unexpected("lens not found: " + path.string());
    std::istringstream input{std::string(preset.fallback)};
    return parse_bench(input, preset, focus_distance_m);
} catch (const std::exception& e) {
    return std::unexpected(std::string(name) + ": " + e.what());
}

} // namespace lucent
