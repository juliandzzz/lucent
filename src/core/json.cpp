#include <lucent/core/json.hpp>

#include <fmt/format.h>

#include <charconv>
#include <fstream>
#include <sstream>

namespace lucent {

namespace {
class Parser {
public:
    explicit Parser(std::string_view src) : m_src(src) {}

    Result<JsonValue> parse() {
        skip_ws();
        auto val = parse_value();
        if (!val) return val;
        skip_ws();
        if (m_pos != m_src.size()) {
            return std::unexpected(error("Unexpected trailing characters"));
        }
        return val;
    }

private:
    std::string_view m_src;
    size_t m_pos = 0;
    size_t m_line = 1;

    std::string error(std::string_view msg) const {
        return fmt::format("JSON parse error at line {}, offset {}: {}", m_line, m_pos, msg);
    }

    char peek() const noexcept { return m_pos < m_src.size() ? m_src[m_pos] : '\0'; }
    char get() noexcept {
        char c = m_src[m_pos++];
        if (c == '\n') ++m_line;
        return c;
    }

    void skip_ws() noexcept {
        while (m_pos < m_src.size()) {
            char c = m_src[m_pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                get();
                continue;
            }
            if (c == '/' && m_pos + 1 < m_src.size()) {
                if (m_src[m_pos + 1] == '/') {
                    m_pos += 2;
                    while (m_pos < m_src.size() && get() != '\n') {
                    }
                    continue;
                }
                if (m_src[m_pos + 1] == '*') {
                    m_pos += 2;
                    while (m_pos + 1 < m_src.size()) {
                        if (m_src[m_pos] == '*' && m_src[m_pos + 1] == '/') {
                            m_pos += 2;
                            break;
                        }
                        get();
                    }
                    continue;
                }
            }
            break;
        }
    }

    Result<JsonValue> parse_value() {
        skip_ws();
        if (m_pos >= m_src.size()) return std::unexpected(error("Unexpected end of input"));
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string().transform([](std::string s) { return JsonValue(std::move(s)); });
        if (c == 't') return parse_literal("true", JsonValue(true));
        if (c == 'f') return parse_literal("false", JsonValue(false));
        if (c == 'n') return parse_literal("null", JsonValue(nullptr));
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        return std::unexpected(error(fmt::format("Unexpected character '{}'", c)));
    }

    Result<JsonValue> parse_literal(std::string_view lit, JsonValue val) {
        if (m_src.substr(m_pos, lit.size()) == lit) {
            m_pos += lit.size();
            return val;
        }
        return std::unexpected(error(fmt::format("Expected '{}'", lit)));
    }

    Result<std::string> parse_string() {
        if (get() != '"') return std::unexpected(error("Expected '\"'"));
        std::string out;
        while (m_pos < m_src.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                if (m_pos >= m_src.size()) return std::unexpected(error("Unterminated escape"));
                char e = get();
                switch (e) {
                case '"':
                    out.push_back('"');
                    break;
                case '\\':
                    out.push_back('\\');
                    break;
                case '/':
                    out.push_back('/');
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    if (m_pos + 4 > m_src.size()) return std::unexpected(error("Short \\u escape"));
                    uint32_t cp = 0;
                    auto sv = m_src.substr(m_pos, 4);
                    auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + 4, cp, 16);
                    if (ec != std::errc{}) return std::unexpected(error("Invalid \\u hex"));
                    m_pos += 4;
                    if (cp < 0x80)
                        out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default:
                    return std::unexpected(error("Invalid escape character"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(error("Unterminated string"));
    }

    Result<JsonValue> parse_number() {
        size_t start = m_pos;
        if (peek() == '-') ++m_pos;
        while (m_pos < m_src.size() && std::isdigit(static_cast<unsigned char>(m_src[m_pos])))
            ++m_pos;
        if (m_pos < m_src.size() && m_src[m_pos] == '.') {
            ++m_pos;
            while (m_pos < m_src.size() && std::isdigit(static_cast<unsigned char>(m_src[m_pos])))
                ++m_pos;
        }
        if (m_pos < m_src.size() && (m_src[m_pos] == 'e' || m_src[m_pos] == 'E')) {
            ++m_pos;
            if (m_pos < m_src.size() && (m_src[m_pos] == '+' || m_src[m_pos] == '-')) ++m_pos;
            while (m_pos < m_src.size() && std::isdigit(static_cast<unsigned char>(m_src[m_pos])))
                ++m_pos;
        }
        std::string token(m_src.substr(start, m_pos - start));
        char* end_ptr = nullptr;
        double val = std::strtod(token.c_str(), &end_ptr);
        if (end_ptr != token.c_str() + token.size()) {
            return std::unexpected(error(fmt::format("Invalid number '{}'", token)));
        }
        return JsonValue(val);
    }

    Result<JsonValue> parse_array() {
        get(); // '['
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') {
            get();
            return JsonValue(std::move(arr));
        }
        while (true) {
            auto elem = parse_value();
            if (!elem) return elem;
            arr.push_back(std::move(*elem));
            skip_ws();
            if (peek() == ',') {
                get();
                skip_ws();
                if (peek() == ']') {
                    get();
                    return JsonValue(std::move(arr));
                } // trailing comma
                continue;
            }
            if (peek() == ']') {
                get();
                return JsonValue(std::move(arr));
            }
            return std::unexpected(error("Expected ',' or ']' in array"));
        }
    }

    Result<JsonValue> parse_object() {
        get(); // '{'
        JsonValue::Object obj;
        skip_ws();
        if (peek() == '}') {
            get();
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (peek() != ':') return std::unexpected(error("Expected ':' after object key"));
            get();
            auto val = parse_value();
            if (!val) return val;
            obj.insert_or_assign(std::move(*key), std::move(*val));
            skip_ws();
            if (peek() == ',') {
                get();
                skip_ws();
                if (peek() == '}') {
                    get();
                    return JsonValue(std::move(obj));
                } // trailing comma
                continue;
            }
            if (peek() == '}') {
                get();
                return JsonValue(std::move(obj));
            }
            return std::unexpected(error("Expected ',' or '}' in object"));
        }
    }
};
} // namespace

Result<JsonValue> parse_json(std::string_view input) { return Parser(input).parse(); }

Result<JsonValue> parse_json_file(const std::filesystem::path& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        return std::unexpected(fmt::format("Failed to open JSON file: {}", path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_json(oss.str());
}

} // namespace lucent
