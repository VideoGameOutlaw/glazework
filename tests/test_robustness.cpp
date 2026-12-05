// Regression tests for edge cases found in review: non-finite positions,
// NaN colours and maths, huge texture coordinates, malformed shader source,
// deep nesting, a truncated PNG header, outputs written in divergent
// branches, translucent scene frames and the terrain's shading normals.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "meshes.h"
#include "pipeline_internal.h"
#include "png.h"
#include "scenes.h"
#include "test.h"

using namespace gw;

namespace {

const float kNaN = std::numeric_limits<float>::quiet_NaN();
const float kInf = std::numeric_limits<float>::infinity();

const Binding* find_binding(const std::vector<Binding>& v, const char* name) {
    for (const Binding& b : v)
        if (b.name == name) return &b;
    return nullptr;
}

std::string repeat(const char* s, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) out += s;
    return out;
}

}  // namespace

TEST(non_finite_positions_drop_the_triangle) {
    // NaN passes every plane test and inf turns into NaN when clipped; both
    // used to reach an undefined float -> int32 conversion in setup, whose
    // result differs between x86-64 and arm64.
    const float good[2][4] = {{0.5f, -0.5f, 0.0f, 1.0f}, {-0.5f, 0.5f, 0.0f, 1.0f}};
    const float bad[][4] = {{kNaN, 0.0f, 0.0f, 1.0f},  {0.0f, kNaN, 0.0f, 1.0f}, {0.0f, 0.0f, kNaN, 1.0f},
                            {0.0f, 0.0f, 0.0f, kNaN},  {kInf, 0.0f, 0.0f, 1.0f}, {0.0f, -kInf, 0.0f, 1.0f},
                            {0.0f, 0.0f, 0.0f, kInf},  {0.0f, 0.0f, 0.0f, 1e-40f}};
    for (const auto& b : bad) {
        std::vector<ScreenTri> tris;
        std::vector<float> pool;
        FrameStats st;
        SetupContext ctx{64, 64, CullMode::None, 0, 0, &tris, &pool, &st};
        clip_and_setup(b, good[0], good[1], ctx);
        CHECK_MSG(tris.empty() && st.triangles_setup == 0, "vertex (%g, %g, %g, %g) produced %zu triangles",
                  double(b[0]), double(b[1]), double(b[2]), double(b[3]), tris.size());
    }
}

TEST(nan_colour_and_nan_maths_are_defined) {
    // resolve8 used to convert NaN to uint8_t (undefined; caught by UBSan).
    RenderTarget rt(2, 1, 4);
    rt.clear({kNaN, -kInf, kInf, 0.5f});
    const Image8 img = rt.resolve8();
    CHECK(img.rgba[0] == 0 && img.rgba[1] == 0 && img.rgba[2] == 255 && img.rgba[3] == 128);
    // exp2(NaN) used to compute int(floor(NaN)) (undefined); log2(NaN) returned -1e30.
    CHECK(std::isnan(gw::exp2(kNaN)));
    CHECK(std::isnan(gw::log2(kNaN)));
    CHECK(std::isinf(gw::log2(kInf)) && gw::log2(kInf) > 0);
    CHECK(gw::log2(0.0f) < -1e29f);
    CHECK(gw::exp2(-kInf) == 0.0f);
}

TEST(texture_huge_coordinates_wrap_exactly) {
    // A 3000-texel-wide level, texel x holds x. u = 9e5 is exactly texel
    // coordinate 2.7e9, a multiple of 3000, so Repeat must fetch texel 0;
    // the old int(2.7e9) overflowed (INT_MIN on x86-64, INT_MAX on arm64).
    const int W = 3000;
    std::vector<vec4> px(size_t(W) * 2);
    for (int i = 0; i < W * 2; ++i) px[size_t(i)] = {float(i % W), 0, 0, 1};
    Texture t(W, 2, px);
    for (Filter f : {Filter::Nearest, Filter::Bilinear}) {
        t.filter = f;
        t.wrap = Wrap::Repeat;
        CHECK_NEAR(t.sample(9.0e5f, 0.25f, 0).x, 0.0, 0);
        CHECK_NEAR(t.sample(-9.0e5f, 0.25f, 0).x, 0.0, 0);
        t.wrap = Wrap::Clamp;
        CHECK_NEAR(t.sample(9.0e5f, 0.25f, 0).x, double(W - 1), 0);
        CHECK_NEAR(t.sample(-9.0e5f, 0.25f, 0).x, 0.0, 0);
        CHECK_NEAR(t.sample(kNaN, kInf, 0).x, 0.0, 0);
    }
    // Ordinary coordinates are unchanged: Repeat wraps 1.25 to 0.25.
    t.filter = Filter::Nearest;
    t.wrap = Wrap::Repeat;
    CHECK_NEAR(t.sample(1.25f + 0.5f / W, 0.25f, 0).x, 750.0, 0);
    CHECK_NEAR(t.sample(-0.75f + 0.5f / W, 0.25f, 0).x, 750.0, 0);
}

TEST(shader_malformed_source_reports_errors) {
    struct Case { std::string src; const char* expect; };
    const std::vector<Case> cases = {
        {"out vec4 o;\nvoid main() { o = vec4(1.2.3); }", "2:24: malformed number '1.2.3'"},
        {"out vec4 o;\nvoid main() { o = vec4(1..0); }", "2:24: malformed number '1..0'"},
        {"out vec4 o;\nvoid main() { o = vec4(2e); }", "2:24: malformed number '2e': exponent has no digits"},
        {"out vec4 o;\nvoid main() { o = vec4(2e+); }", "exponent has no digits"},
        // 100000 nested parentheses or unary minus used to overflow the stack.
        {"out vec4 o;\nvoid main() { o = vec4(" + std::string(100000, '(') + "1.0" + std::string(100000, ')') + "); }",
         "nesting is too deep"},
        {"out vec4 o;\nvoid main() { o = vec4(" + repeat("- ", 100000) + "1.0); }", "nesting is too deep"},
        {"out vec4 o;\nvoid main() { " + std::string(100000, '{') + std::string(100000, '}') + " }", "nesting is too deep"},
    };
    for (const Case& c : cases) {
        CompileResult r = compile_shader(c.src, Stage::Fragment);
        CHECK_MSG(!r.ok && r.error.find(c.expect) != std::string::npos, "got '%s', want '%s'", r.error.c_str(), c.expect);
    }
    // Still valid: exponents, a trailing dot, the f suffix.
    for (const char* ok : {"1.5e2", "1.", ".5", "2E-3", "1.0f", "3e+1"}) {
        CompileResult r = compile_shader(std::string("out vec4 o;\nvoid main() { o = vec4(") + ok + "); }", Stage::Fragment);
        CHECK_MSG(r.ok, "%s: %s", ok, r.error.c_str());
    }
}

TEST(shader_control_flow_nesting_limit) {
    // The VM's mask stack holds 64 frames. 64 nested ifs must compile and run;
    // 65 used to compile and then fail at draw time as a "loop limit" error.
    auto nested = [](int depth) {
        std::string s = "in float a_x;\nout vec4 o_r;\nvoid main() {\n    float n = 0.0;\n";
        for (int i = 0; i < depth; ++i) s += "if (a_x > " + std::to_string(i) + ".0) { n = n + 1.0;\n";
        for (int i = 0; i < depth; ++i) s += "}";
        return s + "\n    o_r = vec4(n);\n    gl_Position = vec4(0.0);\n}\n";
    };
    CompileResult r64 = compile_shader(nested(64), Stage::Vertex);
    CHECK_MSG(r64.ok, "%s", r64.error.c_str());
    if (r64.ok) {
        ShaderVM vm;
        vm.bind(&r64.program, {}, nullptr);
        const Binding* in = find_binding(r64.program.inputs, "a_x");
        const float xs[4] = {0.0f, 3.5f, 40.0f, 100.0f};
        for (int l = 0; l < 4; ++l) vm.reg(in->reg).v[0][l] = xs[l];
        vm.run(0xF, false);
        CHECK(!vm.error());
        const auto& o = vm.reg(find_binding(r64.program.outputs, "o_r")->reg);
        const float want[4] = {0, 4, 40, 64};
        for (int l = 0; l < 4; ++l) CHECK_NEAR(o.v[0][l], want[l], 0);
    }
    CompileResult r65 = compile_shader(nested(65), Stage::Vertex);
    CHECK_MSG(!r65.ok && r65.error.find("nested more than 64 deep") != std::string::npos, "got '%s'",
              r65.error.c_str());
    // for loops count too: 40 ifs inside 25 nested loops is 65 levels.
    std::string mixed = "out vec4 o;\nvoid main() {\nfloat n = 0.0;\n";
    for (int i = 0; i < 25; ++i) mixed += "for (int i" + std::to_string(i) + " = 0; i" + std::to_string(i) + " < 1; i" + std::to_string(i) + "++) {\n";
    for (int i = 0; i < 40; ++i) mixed += "if (n < 100.0) {\n";
    mixed += "n = n + 1.0;\n" + std::string(65, '}') + "\no = vec4(n);\n}\n";
    CompileResult rm = compile_shader(mixed, Stage::Fragment);
    CHECK_MSG(!rm.ok && rm.error.find("nested more than 64 deep") != std::string::npos, "got '%s'", rm.error.c_str());
}

TEST(png_decoder_rejects_short_ihdr) {
    // An IHDR chunk shorter than 13 bytes (with a valid CRC) used to be read
    // past its end.
    std::vector<uint8_t> f = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 4, 'I', 'H', 'D', 'R', 0, 0, 0, 1};
    const uint32_t crc = crc32(&f[12], 8);
    for (int s = 24; s >= 0; s -= 8) f.push_back(uint8_t(crc >> s));
    Image8 img;
    std::string err;
    CHECK(!decode_png(f, img, &err));
    CHECK_MSG(err == "bad IHDR length", "error '%s'", err.c_str());
}

TEST(divergent_outputs_do_not_leak_between_quads) {
    // The fragment shader writes its output, and takes a derivative, only in
    // a branch. The VM used to keep registers from the previous quad, so the
    // other pixels showed stale colours that changed with tile size and
    // thread count. They must now be the deterministic 0.
    const char* vs = "in vec2 a_pos; out float v_c;\n"
                     "void main() { v_c = a_pos.x * 0.5 + 0.5; gl_Position = vec4(a_pos, 0.0, 1.0); }";
    const char* fs = "in float v_c; out vec4 o;\n"
                     "void main() {\n"
                     "    if (fract(v_c * 7.0) > 0.5) {\n"
                     "        float t = v_c * 128.0;\n"
                     "        o = vec4(v_c, abs(dFdx(t)) * 0.25, gl_FragCoord.y / 64.0, 1.0);\n"
                     "    }\n"
                     "}";
    const auto prog = ShaderProgram::build(vs, fs);
    Mesh m;
    m.stride = 2;
    m.attributes = {{"a_pos", 0}};
    m.vertices = {-1, -1, 1, -1, 1, 1, -1, 1};
    m.indices = {0, 1, 2, 0, 2, 3};
    std::vector<uint8_t> first;
    for (int threads : {1, 4})
        for (int tile : {16, 32}) {
            RenderTarget rt(128, 64, 1);
            rt.clear({0, 0, 0, 0});
            Renderer r(threads, tile);
            r.begin(&rt);
            DrawCall d;
            d.program = prog.get();
            d.mesh = &m;
            d.state.cull = CullMode::None;
            r.draw(d);
            r.finish();
            const Image8 img = rt.resolve8();
            int stale = 0;
            for (int x = 0; x < 128; ++x) {
                const float c = (float(x) + 0.5f) / 128.0f * 7.0f;
                if (c - std::floor(c) > 0.5f) continue;  // written pixels
                for (int y = 0; y < 64; ++y)
                    if (img.rgba[size_t(y * 128 + x) * 4 + 3] != 0) ++stale;
            }
            CHECK_MSG(stale == 0, "threads=%d tile=%d: %d unwritten pixels hold stale colours", threads, tile, stale);
            if (first.empty()) first = img.rgba;
            CHECK_MSG(img.rgba == first, "threads=%d tile=%d differs from threads=1 tile=16", threads, tile);
        }
}

TEST(scene_frames_are_opaque) {
    // The lit shader once wrote the texture alpha (0.5..1 at the edges of the
    // banners' alpha cut-out) into the opaque framebuffer, so the saved PNGs
    // had semi-transparent pixels that showed the page background through.
    for (const std::string& scene : scene_names()) {
        RenderOptions o;
        o.width = 192;
        o.height = 108;
        const Image8 img = render_scene(scene, o).image;
        int translucent = 0;
        for (size_t i = 3; i < img.rgba.size(); i += 4) translucent += img.rgba[i] != 255;
        CHECK_MSG(translucent == 0, "%s: %d pixels with alpha < 255", scene.c_str(), translucent);
    }
}

TEST(terrain_normals_match_the_displaced_surface) {
    // The terrain vertex shader displaces a grid by a height texture and builds
    // the normal from central differences. Run that exact shader on the four
    // neighbour points the differences use and compare its normal with the
    // cross product of the displaced positions. The shader once used half the
    // true sample spacing, so every slope was shaded twice as steep.
    std::shared_ptr<ShaderProgram> prog;
    for (const auto& [name, p] : scene_programs("terrain"))
        if (name == "terrain") prog = p;
    CHECK(prog != nullptr);
    if (!prog) return;
    const Program& vs = prog->vs;
    const Texture height = make_heightmap(256);
    const float scale = 60.0f, amp = 18.0f, texel = 1.0f / 256.0f;  // the scene's uniforms
    UniformLayout layout(vs);
    std::vector<float> uni(size_t(layout.size), 0.0f);
    const mat4 id;
    for (int k = 0; k < 16; ++k) uni[size_t(layout.offset("u_mvp") + k)] = id.m[k];
    uni[size_t(layout.offset("u_scale"))] = scale;
    uni[size_t(layout.offset("u_amp"))] = amp;
    uni[size_t(layout.offset("u_texel"))] = texel;
    const Texture* units[kMaxSamplers] = {};
    units[find_binding(vs.uniforms, "u_height")->unit] = &height;
    ShaderVM vm;
    vm.bind(&vs, uni, units);
    const int pos = find_binding(vs.inputs, "a_pos")->reg, uv = find_binding(vs.inputs, "a_uv")->reg;
    const int world = find_binding(vs.outputs, "v_world")->reg, normal = find_binding(vs.outputs, "v_normal")->reg;
    auto run = [&](const float (*uvs)[2]) {
        for (int l = 0; l < 4; ++l) {
            vm.reg(uv).v[0][l] = uvs[l][0];
            vm.reg(uv).v[1][l] = uvs[l][1];
            vm.reg(pos).v[0][l] = uvs[l][0] * 2.0f - 1.0f;
            vm.reg(pos).v[1][l] = 0.0f;
            vm.reg(pos).v[2][l] = uvs[l][1] * 2.0f - 1.0f;
        }
        vm.run(0xF, false);
    };
    double worst = 1.0, steepest = 1.0;
    for (int j = 4; j < 252; j += 7)
        for (int i = 4; i < 252; i += 5) {
            const float u = (float(i) + 0.3f) / 256.0f, v = (float(j) + 0.7f) / 256.0f;
            const float nb[4][2] = {{u - texel, v}, {u + texel, v}, {u, v - texel}, {u, v + texel}};
            run(nb);
            double p[4][3];
            for (int l = 0; l < 4; ++l)
                for (int c = 0; c < 3; ++c) p[l][c] = vm.reg(world).v[c][l];
            const double ex[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
            const double ez[3] = {p[3][0] - p[2][0], p[3][1] - p[2][1], p[3][2] - p[2][2]};
            double g[3] = {ez[1] * ex[2] - ez[2] * ex[1], ez[2] * ex[0] - ez[0] * ex[2], ez[0] * ex[1] - ez[1] * ex[0]};
            const double gl = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
            const float centre[4][2] = {{u, v}, {u, v}, {u, v}, {u, v}};
            run(centre);
            double d = 0;
            for (int c = 0; c < 3; ++c) d += vm.reg(normal).v[c][0] * g[c] / gl;
            worst = std::min(worst, d);
            steepest = std::min(steepest, g[1] / gl);
        }
    CHECK_MSG(steepest < 0.8, "test terrain has no steep slope (min n.y %f)", steepest);
    CHECK_MSG(worst > 0.9999, "worst cos(shading normal, surface normal) = %f", worst);
}
