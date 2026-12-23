#include <lucent/core/image.hpp>

#include <fmt/format.h>
#include <stb_image.h>
#include <stb_image_write.h>
#include <tinyexr.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <mutex>

namespace lucent {

namespace {
std::string to_lower_ext(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}
} // namespace

Result<Image> Image::load(const std::filesystem::path& path, bool is_linear) {
    if (!std::filesystem::exists(path)) {
        return std::unexpected(fmt::format("Image file not found: {}", path.string()));
    }
    const std::string ext = to_lower_ext(path);
    const std::string path_str = path.string();

    if (ext == ".exr") {
        float* rgba = nullptr;
        int w = 0, h = 0;
        const char* err = nullptr;
        int ret = LoadEXR(&rgba, &w, &h, path_str.c_str(), &err);
        if (ret != TINYEXR_SUCCESS) {
            std::string msg = err ? std::string(err) : "unknown tinyexr error";
            if (err) FreeEXRErrorMessage(err);
            return std::unexpected(fmt::format("Failed to load EXR '{}': {}", path_str, msg));
        }
        Image img(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
        for (size_t i = 0; i < img.pixel_count(); ++i) {
            img.pixels()[i] = Color3f{rgba[4 * i + 0], rgba[4 * i + 1], rgba[4 * i + 2]};
        }
        std::free(rgba);
        return img;
    }

    if (ext == ".hdr") {
        int w = 0, h = 0, comp = 0;
        float* data = stbi_loadf(path_str.c_str(), &w, &h, &comp, 3);
        if (!data) {
            return std::unexpected(fmt::format("Failed to load HDR '{}': {}", path_str, stbi_failure_reason()));
        }
        Image img(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
        for (size_t i = 0; i < img.pixel_count(); ++i) {
            img.pixels()[i] = Color3f{data[3 * i + 0], data[3 * i + 1], data[3 * i + 2]};
        }
        stbi_image_free(data);
        return img;
    }

    // LDR formats (PNG, JPG, TGA, BMP): load 8-bit and convert sRGB->linear explicitly without global stb state
    int w = 0, h = 0, comp = 0;
    unsigned char* data = stbi_load(path_str.c_str(), &w, &h, &comp, 3);
    if (!data) {
        return std::unexpected(fmt::format("Failed to load image '{}': {}", path_str, stbi_failure_reason()));
    }
    Image img(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
    constexpr float kInv255 = 1.0f / 255.0f;
    for (size_t i = 0; i < img.pixel_count(); ++i) {
        Color3f c{
            static_cast<float>(data[3 * i + 0]) * kInv255,
            static_cast<float>(data[3 * i + 1]) * kInv255,
            static_cast<float>(data[3 * i + 2]) * kInv255,
        };
        img.pixels()[i] = is_linear ? c : srgb_to_linear(c);
    }
    stbi_image_free(data);
    return img;
}

Result<void> Image::save_exr(const std::filesystem::path& path) const {
    if (empty()) return std::unexpected("Cannot save empty image");
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());

    const size_t n = pixel_count();
    std::vector<float> r(n), g(n), b(n);
    for (size_t i = 0; i < n; ++i) {
        r[i] = m_pixels[i].r;
        g[i] = m_pixels[i].g;
        b[i] = m_pixels[i].b;
    }
    EXRHeader header;
    InitEXRHeader(&header);
    EXRImage image;
    InitEXRImage(&image);

    image.num_channels = 3;
    float* image_ptr[3] = {b.data(), g.data(), r.data()}; // EXR alphabetical channel order B, G, R
    image.images = reinterpret_cast<unsigned char**>(image_ptr);
    image.width = static_cast<int>(m_width);
    image.height = static_cast<int>(m_height);

    header.num_channels = 3;
    EXRChannelInfo channels[3]{};
    channels[0].name[0] = 'B';
    channels[0].name[1] = '\0';
    channels[1].name[0] = 'G';
    channels[1].name[1] = '\0';
    channels[2].name[0] = 'R';
    channels[2].name[1] = '\0';
    header.channels = channels;

    int pixel_types[3] = {TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT};
    int req_pixel_types[3] = {TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT};
    header.pixel_types = pixel_types;
    header.requested_pixel_types = req_pixel_types;
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;

    const char* err = nullptr;
    int ret = SaveEXRImageToFile(&image, &header, path.string().c_str(), &err);
    if (ret != TINYEXR_SUCCESS) {
        std::string msg = err ? std::string(err) : "unknown tinyexr error";
        if (err) FreeEXRErrorMessage(err);
        return std::unexpected(fmt::format("Failed to save EXR '{}': {}", path.string(), msg));
    }
    return {};
}

Result<void> Image::save_png(const std::filesystem::path& path, bool apply_srgb) const {
    if (empty()) return std::unexpected("Cannot save empty image");
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());

    std::vector<uint8_t> bytes(pixel_count() * 3);
    for (size_t i = 0; i < pixel_count(); ++i) {
        Color3f c = m_pixels[i].is_finite() ? m_pixels[i].clamp_non_negative() : Color3f::black();
        if (apply_srgb) c = linear_to_srgb(c);
        bytes[3 * i + 0] = static_cast<uint8_t>(std::lround(clamp01(c.r) * 255.0f));
        bytes[3 * i + 1] = static_cast<uint8_t>(std::lround(clamp01(c.g) * 255.0f));
        bytes[3 * i + 2] = static_cast<uint8_t>(std::lround(clamp01(c.b) * 255.0f));
    }
    int ok = stbi_write_png(path.string().c_str(), static_cast<int>(m_width), static_cast<int>(m_height), 3,
                            bytes.data(), static_cast<int>(m_width * 3));
    if (!ok) {
        return std::unexpected(fmt::format("Failed to save PNG '{}'", path.string()));
    }
    return {};
}

Result<void> Image::save(const std::filesystem::path& path) const {
    const std::string ext = to_lower_ext(path);
    if (ext == ".exr") return save_exr(path);
    if (ext == ".hdr") {
        if (empty()) return std::unexpected("Cannot save empty image");
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
        std::vector<float> rgb(pixel_count() * 3);
        for (size_t i = 0; i < pixel_count(); ++i) {
            rgb[3 * i + 0] = m_pixels[i].r;
            rgb[3 * i + 1] = m_pixels[i].g;
            rgb[3 * i + 2] = m_pixels[i].b;
        }
        if (!stbi_write_hdr(path.string().c_str(), static_cast<int>(m_width), static_cast<int>(m_height), 3,
                            rgb.data())) {
            return std::unexpected(fmt::format("Failed to save HDR '{}'", path.string()));
        }
        return {};
    }
    return save_png(path, true);
}

} // namespace lucent
