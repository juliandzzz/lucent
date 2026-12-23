#pragma once

#include <lucent/core/math.hpp>
#include <lucent/core/color.hpp>
#include <lucent/core/types.hpp>

#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace lucent {

class JsonValue {
public:
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue, std::less<>>;
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

    JsonValue() : m_val(nullptr) {}
    JsonValue(std::nullptr_t) : m_val(nullptr) {}
    JsonValue(bool b) : m_val(b) {}
    JsonValue(double d) : m_val(d) {}
    JsonValue(int i) : m_val(static_cast<double>(i)) {}
    JsonValue(std::string s) : m_val(std::move(s)) {}
    JsonValue(Array a) : m_val(std::move(a)) {}
    JsonValue(Object o) : m_val(std::move(o)) {}

    [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(m_val); }
    [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(m_val); }
    [[nodiscard]] bool is_number() const noexcept { return std::holds_alternative<double>(m_val); }
    [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(m_val); }
    [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(m_val); }
    [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(m_val); }

    [[nodiscard]] bool as_bool(bool def = false) const noexcept { return is_bool() ? std::get<bool>(m_val) : def; }
    [[nodiscard]] double as_double(double def = 0.0) const noexcept {
        return is_number() ? std::get<double>(m_val) : def;
    }
    [[nodiscard]] float as_float(float def = 0.0f) const noexcept { return static_cast<float>(as_double(def)); }
    [[nodiscard]] int32_t as_int(int32_t def = 0) const noexcept { return static_cast<int32_t>(as_double(def)); }
    [[nodiscard]] uint32_t as_uint(uint32_t def = 0u) const noexcept {
        return static_cast<uint32_t>(std::max(0.0, as_double(def)));
    }
    [[nodiscard]] const std::string& as_string() const { return std::get<std::string>(m_val); }
    [[nodiscard]] std::string as_string_or(std::string_view def) const {
        return is_string() ? std::get<std::string>(m_val) : std::string(def);
    }
    [[nodiscard]] const Array& as_array() const { return std::get<Array>(m_val); }
    [[nodiscard]] const Object& as_object() const { return std::get<Object>(m_val); }

    [[nodiscard]] bool contains(std::string_view key) const noexcept {
        if (!is_object()) return false;
        return std::get<Object>(m_val).contains(key);
    }
    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept {
        if (!is_object()) return nullptr;
        const auto& obj = std::get<Object>(m_val);
        auto it = obj.find(key);
        return it != obj.end() ? &it->second : nullptr;
    }

    [[nodiscard]] Vec2f as_vec2(Vec2f def = {}) const noexcept {
        if (is_number()) return Vec2f(as_float());
        if (is_array() && as_array().size() >= 2) return {as_array()[0].as_float(), as_array()[1].as_float()};
        return def;
    }
    [[nodiscard]] Vec3f as_vec3(Vec3f def = {}) const noexcept {
        if (is_number()) return Vec3f(as_float());
        if (is_array() && as_array().size() >= 3)
            return {as_array()[0].as_float(), as_array()[1].as_float(), as_array()[2].as_float()};
        return def;
    }
    [[nodiscard]] Color3f as_color(Color3f def = Color3f::black()) const noexcept {
        if (is_number()) return Color3f(as_float());
        if (is_array() && as_array().size() >= 3)
            return {as_array()[0].as_float(), as_array()[1].as_float(), as_array()[2].as_float()};
        return def;
    }

private:
    Storage m_val;
};

// Parses JSON with optional // line comments, /* block comments */, and trailing commas (JSONC)
[[nodiscard]] Result<JsonValue> parse_json(std::string_view input);
[[nodiscard]] Result<JsonValue> parse_json_file(const std::filesystem::path& path);

} // namespace lucent
