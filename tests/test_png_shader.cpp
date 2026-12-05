// PNG/zlib codec, libm-free math and shading-language tests.
#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "gw_math.h"
#include "png.h"
#include "shader.h"
#include "test.h"
#include "texture.h"

using namespace gw;

TEST(checksums_known_vectors) {
    const char* s = "123456789";
    CHECK(crc32(reinterpret_cast<const uint8_t*>(s), 9) == 0xCBF43926U);
    const char* w = "Wikipedia";
    CHECK(adler32(reinterpret_cast<const uint8_t*>(w), 9) == 0x11E60398U);
}

TEST(inflate_real_zlib_dynamic_block) {
    // Produced by zlib 1.x at level 9 (a dynamic-Huffman block).
    static const uint8_t z[] = {
#include "zlib_vector.inc"
    };
    std::string expect;
    char buf[64];
    for (int i = 0; i < 60; ++i) {
        std::snprintf(buf, sizeof buf, "glaze %d shader quad tile edge %d; ", i, i * i % 97);
        expect += buf;
    }
    std::vector<uint8_t> out;
    CHECK(zlib_decompress(z, sizeof z, out));
    CHECK(std::string(out.begin(), out.end()) == expect);
}

TEST(png_roundtrip_stored_and_deflate) {
    Image8 img;
    img.width = 37;
    img.height = 23;
    img.rgba.resize(size_t(37 * 23 * 4));
    Rng rng(5);
    for (size_t i = 0; i < img.rgba.size(); ++i)
        img.rgba[i] = (i / 4) % 3 == 0 ? uint8_t(rng.next() & 0xFF) : uint8_t((i * 7) & 0xFF);
    for (PngMode mode : {PngMode::Stored, PngMode::Deflate}) {
        std::vector<uint8_t> png = encode_png(img, mode);
        Image8 back;
        std::string err;
        CHECK_MSG(decode_png(png, back, &err), "%s", err.c_str());
        CHECK(back.width == 37 && back.height == 23);
        CHECK(back.rgba == img.rgba);
    }
    // A smooth gradient must compress well below the stored size.
    Image8 grad;
    grad.width = grad.height = 64;
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) grad.rgba.insert(grad.rgba.end(), {uint8_t(x * 4), uint8_t(y * 4), 128, 255});
    const size_t stored = encode_png(grad, PngMode::Stored).size();
    const size_t deflated = encode_png(grad, PngMode::Deflate).size();
    CHECK_MSG(deflated * 5 < stored, "deflate %zu vs stored %zu", deflated, stored);
    std::vector<uint8_t> corrupt = encode_png(grad);
    corrupt[corrupt.size() / 2] ^= 0x40;
    Image8 bad;
    CHECK(!decode_png(corrupt, bad));
}

TEST(math_without_libm) {
    CHECK_NEAR(gw::sin(0.5f), 0.479425538604203, 2e-7);
    CHECK_NEAR(gw::cos(2.0f), -0.416146836547142, 2e-7);
    CHECK_NEAR(gw::sin(100.0f), -0.506365641109759, 1e-5);  // 100.0f is exact
    CHECK_NEAR(gw::tan(0.25f), 0.255341921221036, 2e-7);
    CHECK_NEAR(gw::exp(1.0f), 2.718281828459045, 1e-6);
    CHECK_NEAR(gw::pow(2.0f, 0.5f), 1.414213562373095, 1e-6);
    for (int k = -20; k <= 20; ++k) {
        CHECK(gw::log2_d(std::ldexp(1.0, k)) == double(k));
        CHECK(gw::exp2_d(double(k)) == std::ldexp(1.0, k));
    }
    CHECK_NEAR(gw::log2(10.0f), 3.321928094887362, 1e-6);
}

namespace {

struct ShaderRun {
    Program prog;
    ShaderVM vm;
    std::vector<Texture*> textures;
};

Program compile_ok(const std::string& src, Stage st) {
    CompileResult r = compile_shader(src, st);
    CHECK_MSG(r.ok, "%s", r.error.c_str());
    return std::move(r.program);
}

const Binding* find(const std::vector<Binding>& v, const char* name) {
    for (const Binding& b : v)
        if (b.name == name) return &b;
    return nullptr;
}

}  // namespace

TEST(shader_arithmetic_and_builtins) {
    const char* src = R"(
uniform mat4 u_m;
uniform vec3 u_v;
in vec4 a_in;
out vec4 o_a;
out vec4 o_b;
out vec4 o_c;
void main() {
    vec3 n = normalize(vec3(3.0, 0.0, 4.0));
    vec2 sw = a_in.wz;
    o_a = vec4(dot(u_v, vec3(1.0, 2.0, 3.0)), length(vec2(3.0, 4.0)), n.z, sw.x);
    o_b = u_m * vec4(1.0, 2.0, 3.0, 1.0);
    vec3 c = cross(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));
    o_c.xy = vec2(clamp(a_in.x * 10.0, 0.0, 2.5), mix(2.0, 4.0, 0.25));
    o_c.z = c.z + step(0.5, a_in.y) + smoothstep(0.0, 1.0, 0.5);
    o_c.w = pow(2.0, 3.0) + max(-1.0, -2.0) + fract(-0.25) + abs(-2.0) + floor(1.75);
    gl_Position = vec4(a_in.xyz, 1.0);
}
)";
    Program p = compile_ok(src, Stage::Vertex);
    if (p.code.empty()) return;
    // u_m: translation by (10, 20, 30) in column-major order.
    std::vector<float> uni = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 20, 30, 1, 1, 1, 1};
    ShaderVM vm;
    vm.bind(&p, uni, nullptr);
    const Binding* in = find(p.inputs, "a_in");
    const float lane_x[4] = {0.1f, 0.2f, 0.3f, 0.9f};
    for (int l = 0; l < 4; ++l) {
        vm.reg(in->reg).v[0][l] = lane_x[l];
        vm.reg(in->reg).v[1][l] = l < 2 ? 0.0f : 1.0f;
        vm.reg(in->reg).v[2][l] = 0;
        vm.reg(in->reg).v[3][l] = float(l);
    }
    CHECK(vm.run(0xF, false) == 0xF);
    const auto& a = vm.reg(find(p.outputs, "o_a")->reg);
    const auto& b = vm.reg(find(p.outputs, "o_b")->reg);
    const auto& c = vm.reg(find(p.outputs, "o_c")->reg);
    for (int l = 0; l < 4; ++l) {
        CHECK_NEAR(a.v[0][l], 6.0, 1e-6);
        CHECK_NEAR(a.v[1][l], 5.0, 1e-6);
        CHECK_NEAR(a.v[2][l], 0.8, 1e-6);
        CHECK_NEAR(a.v[3][l], float(l), 0);
        CHECK_NEAR(b.v[0][l], 11.0, 1e-6);
        CHECK_NEAR(b.v[1][l], 22.0, 1e-6);
        CHECK_NEAR(b.v[2][l], 33.0, 1e-6);
        CHECK_NEAR(b.v[3][l], 1.0, 1e-6);
        CHECK_NEAR(c.v[0][l], std::min(lane_x[l] * 10.0, 2.5), 1e-5);
        CHECK_NEAR(c.v[1][l], 2.5, 1e-6);
        CHECK_NEAR(c.v[2][l], 1.0 + (l < 2 ? 0.0 : 1.0) + 0.5, 1e-6);
        CHECK_NEAR(c.v[3][l], 8.0 - 1.0 + 0.75 + 2.0 + 1.0, 1e-5);
    }
}

TEST(shader_divergent_control_flow) {
    // Each lane takes a different branch and a different loop trip count.
    const char* src = R"(
in float a_n;
out vec4 o_r;
void main() {
    float sum = 0.0;
    for (int i = 0; i < a_n; i++) {
        sum += float(i) + 1.0;
    }
    float tag = 0.0;
    if (a_n < 1.5) {
        tag = 10.0;
    } else if (a_n < 2.5) {
        tag = 20.0;
    } else {
        tag = 30.0;
        if (a_n > 3.5) { tag = tag + 5.0; }
    }
    o_r = vec4(sum, tag, a_n > 2.0 ? 1.0 : -1.0, 0.0);
    gl_Position = vec4(0.0);
}
)";
    Program p = compile_ok(src, Stage::Vertex);
    if (p.code.empty()) return;
    ShaderVM vm;
    vm.bind(&p, {}, nullptr);
    const Binding* in = find(p.inputs, "a_n");
    for (int l = 0; l < 4; ++l) vm.reg(in->reg).v[0][l] = float(l + 1);
    vm.run(0xF, false);
    const auto& r = vm.reg(find(p.outputs, "o_r")->reg);
    const float sums[4] = {1, 3, 6, 10}, tags[4] = {10, 20, 30, 35};
    for (int l = 0; l < 4; ++l) {
        CHECK_NEAR(r.v[0][l], sums[l], 0);
        CHECK_NEAR(r.v[1][l], tags[l], 0);
        CHECK_NEAR(r.v[2][l], l + 1 > 2 ? 1.0 : -1.0, 0);
    }
    // Inactive lanes must not be written.
    for (int l = 0; l < 4; ++l) vm.reg(find(p.outputs, "o_r")->reg).v[0][l] = -7.0f;
    vm.run(0x5, false);
    CHECK(r.v[0][0] == 1.0f && r.v[0][2] == 6.0f);
    CHECK(r.v[0][1] == -7.0f && r.v[0][3] == -7.0f);
}

TEST(shader_discard_and_derivatives) {
    const char* src = R"(
in float v_x;
out vec4 o_color;
void main() {
    if (gl_FragCoord.x < 1.0) {
        discard;
    }
    o_color = vec4(dFdx(v_x * v_x), dFdy(gl_FragCoord.y), dFdx(gl_FragCoord.x), 1.0);
}
)";
    Program p = compile_ok(src, Stage::Fragment);
    if (p.code.empty()) return;
    CHECK(p.uses_discard);
    ShaderVM vm;
    vm.bind(&p, {}, nullptr);
    const Binding* in = find(p.inputs, "v_x");
    // Quad at pixel (0,0): lanes TL, TR, BL, BR.
    for (int l = 0; l < 4; ++l) {
        vm.reg(p.frag_coord_reg).v[0][l] = float(l & 1) + 0.5f;
        vm.reg(p.frag_coord_reg).v[1][l] = float(l >> 1) + 0.5f;
        vm.reg(in->reg).v[0][l] = float(l & 1) + 2.0f * float(l >> 1);
    }
    const uint8_t alive = vm.run(0xF, true);
    CHECK(alive == 0xA);  // the x = 0.5 column discarded
    const auto& c = vm.reg(p.color_reg);
    CHECK_NEAR(c.v[2][1], 1.0, 0);
    CHECK_NEAR(c.v[1][3], 1.0, 0);
    CHECK_NEAR(c.v[0][1], 1.0, 0);  // row 0: 1^2 - 0^2
    CHECK_NEAR(c.v[0][3], 5.0, 0);  // row 1: 3^2 - 2^2
}

TEST(shader_texture_sampling_in_vm) {
    std::vector<vec4> px(16 * 16);
    for (int i = 0; i < 256; ++i) px[size_t(i)] = {float(i % 16) / 15.0f, float(i / 16) / 15.0f, 0, 1};
    Texture tex(16, 16, px);
    tex.generate_mips();
    tex.filter = Filter::Nearest;
    const char* src = R"(
uniform sampler2D u_t;
in vec2 v_uv;
out vec4 o_color;
void main() { o_color = textureLod(u_t, v_uv, 0.0); }
)";
    Program p = compile_ok(src, Stage::Fragment);
    if (p.code.empty()) return;
    const Texture* units[1] = {&tex};
    ShaderVM vm;
    vm.bind(&p, {}, units);
    const Binding* in = find(p.inputs, "v_uv");
    for (int l = 0; l < 4; ++l) {
        vm.reg(in->reg).v[0][l] = (float(l) * 3 + 0.5f) / 16.0f;
        vm.reg(in->reg).v[1][l] = (15.5f - float(l)) / 16.0f;
    }
    vm.run(0xF, true);
    const auto& c = vm.reg(p.color_reg);
    for (int l = 0; l < 4; ++l) {
        CHECK_NEAR(c.v[0][l], float(l * 3) / 15.0f, 1e-6);
        CHECK_NEAR(c.v[1][l], float(15 - l) / 15.0f, 1e-6);
    }
}

TEST(shader_compile_errors_have_positions) {
    struct Case { const char* src; const char* expect; };
    const Case cases[] = {
        {"out vec4 o;\nvoid main() {\n  o = vec3(1.0);\n}", "3:3: cannot assign vec3 to vec4"},
        {"out vec4 o;\nvoid main() { o = foo; }", "2:19: undeclared identifier 'foo'"},
        {"uniform float u;\nout vec4 o;\nvoid main() { u = 1.0; o = vec4(u); }", "3:15: 'u' is read-only"},
        {"out vec4 o;\nvoid main() { o = vec4(1.0, 2.0); }", "wrong number of components"},
        {"out vec4 o;\nvoid main() { o = vec4(1.0).xq; }", "invalid swizzle"},
        {"out vec4 o;\nvoid main() { while (true) {} }", "'while' is not supported"},
        {"out vec4 o;\nvoid main() { o = vec4(1.0) }", "expected ';'"},
    };
    for (const Case& c : cases) {
        CompileResult r = compile_shader(c.src, Stage::Fragment);
        CHECK_MSG(!r.ok && r.error.find(c.expect) != std::string::npos, "got '%s', want '%s'", r.error.c_str(), c.expect);
    }
}
