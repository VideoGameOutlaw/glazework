// Pipeline truths: clipping area, perspective-correct interpolation, mip LOD,
// depth ordering, blending, culling.
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "pipeline_internal.h"
#include "test.h"

using namespace gw;

namespace {

double shoelace(const std::vector<std::pair<double, double>>& p) {
    double a = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const auto& u = p[i];
        const auto& v = p[(i + 1) % p.size()];
        a += u.first * v.second - v.first * u.second;
    }
    return std::fabs(a) * 0.5;
}

// Total window-space area (pixels^2) of what clip_and_setup emits.
double setup_area(const std::vector<vec4>& clip, int w, int h, uint64_t* tris_out = nullptr) {
    std::vector<ScreenTri> tris;
    std::vector<float> pool;
    FrameStats st;
    SetupContext ctx{w, h, CullMode::None, 0, 0, &tris, &pool, &st};
    std::vector<float> flat;
    for (const vec4& v : clip) flat.insert(flat.end(), {v.x, v.y, v.z, v.w});
    for (size_t i = 0; i + 2 < clip.size(); i += 3)
        clip_and_setup(&flat[i * 4], &flat[(i + 1) * 4], &flat[(i + 2) * 4], ctx);
    double a = 0;
    for (const ScreenTri& t : tris) a += double(t.area) * 0.5 / double(kSubpixel * kSubpixel);
    if (tris_out) *tris_out = tris.size();
    return a;
}

using Poly = std::vector<std::array<double, 3>>;

// Independent reference: clip a polygon against a*x + b*y + c*z + d >= 0 in double.
Poly clip_ref(const Poly& in, double a, double b, double c, double d) {
    Poly out;
    for (size_t i = 0; i < in.size(); ++i) {
        const auto& p = in[i];
        const auto& q = in[(i + 1) % in.size()];
        const double dp = a * p[0] + b * p[1] + c * p[2] + d, dq = a * q[0] + b * q[1] + c * q[2] + d;
        if (dp >= 0) out.push_back(p);
        if ((dp >= 0) != (dq >= 0)) {
            const double t = dp / (dp - dq);
            out.push_back({p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t});
        }
    }
    return out;
}

}  // namespace

TEST(clipping_keeps_analytic_area_side_planes) {
    // Orthographic (w = 1) triangle sticking out of the left, top and right
    // planes of a 256x128 target. Reference: clip in window space in double.
    const int W = 256, H = 128;
    const std::vector<vec4> clip = {{-1.7f, -0.6f, 0.2f, 1.0f}, {1.9f, -0.3f, -0.1f, 1.0f}, {0.1f, 1.8f, 0.0f, 1.0f}};
    Poly poly;
    for (const vec4& v : clip) poly.push_back({(v.x * 0.5 + 0.5) * W, (0.5 - v.y * 0.5) * H, 0});
    poly = clip_ref(poly, 1, 0, 0, 0);
    poly = clip_ref(poly, -1, 0, 0, W);
    poly = clip_ref(poly, 0, 1, 0, 0);
    poly = clip_ref(poly, 0, -1, 0, H);
    std::vector<std::pair<double, double>> p2;
    for (const auto& p : poly) p2.push_back({p[0], p[1]});
    const double want = shoelace(p2);
    const double got = setup_area(clip, W, H);
    CHECK_MSG(std::fabs(got - want) < 0.5, "area %f, expected %f", got, want);
    // Fully covering quad: exactly the viewport.
    const std::vector<vec4> big = {{-3, -3, 0, 1}, {3, -3, 0, 1}, {3, 3, 0, 1}, {-3, -3, 0, 1}, {3, 3, 0, 1}, {-3, 3, 0, 1}};
    CHECK_NEAR(setup_area(big, W, H), double(W * H), 1e-9);
}

TEST(clipping_near_plane_matches_view_space_reference) {
    // A triangle with one vertex behind the camera. Reference: clip against
    // z = -near in view space (double), project, measure the polygon.
    const int W = 256, H = 256;
    const double n = 1.0, f = 10.0;
    const mat4 proj = perspective(float(kPi / 2), 1.0f, float(n), float(f));
    const double fy = 1.0 / std::tan(kPi / 4);
    const Poly view = {{-1.0, -0.5, -3.0}, {1.2, -0.4, -2.5}, {0.2, 0.6, 0.5}};
    std::vector<vec4> clip;
    for (const auto& v : view) clip.push_back(proj * vec4(float(v[0]), float(v[1]), float(v[2]), 1.0f));
    const Poly vis = clip_ref(view, 0, 0, -1, -n);  // -z - n >= 0
    std::vector<std::pair<double, double>> scr;
    for (const auto& v : vis) {
        const double nx = fy * v[0] / -v[2], ny = fy * v[1] / -v[2];
        CHECK(std::fabs(nx) < 1 && std::fabs(ny) < 1);  // only the near plane may clip
        scr.push_back({(nx * 0.5 + 0.5) * W, (0.5 - ny * 0.5) * H});
    }
    const double want = shoelace(scr);
    uint64_t ntris = 0;
    const double got = setup_area(clip, W, H, &ntris);
    CHECK(ntris == 2);  // a quad after clipping, fanned into two triangles
    CHECK_MSG(std::fabs(got - want) < want * 1e-3, "area %f, expected %f", got, want);

    // Far plane: the same check against z = -far.
    const Poly deep = {{-2.0, -1.0, -4.0}, {3.0, -2.0, -14.0}, {1.0, 3.0, -16.0}};
    std::vector<vec4> clip2;
    for (const auto& v : deep) clip2.push_back(proj * vec4(float(v[0]), float(v[1]), float(v[2]), 1.0f));
    const Poly vis2 = clip_ref(deep, 0, 0, 1, f);  // z + f >= 0
    std::vector<std::pair<double, double>> scr2;
    for (const auto& v : vis2)
        scr2.push_back({(fy * v[0] / -v[2] * 0.5 + 0.5) * W, (0.5 - fy * v[1] / -v[2] * 0.5) * H});
    const double want2 = shoelace(scr2), got2 = setup_area(clip2, W, H);
    CHECK_MSG(std::fabs(got2 - want2) < want2 * 1e-3, "far area %f, expected %f", got2, want2);
}

namespace {

std::shared_ptr<ShaderProgram> pos_program() {
    static auto p = ShaderProgram::build(R"(
uniform mat4 u_mvp;
in vec3 a_pos;
out vec3 v_pos;
void main() { v_pos = a_pos; gl_Position = u_mvp * vec4(a_pos, 1.0); }
)",
                                         R"(
in vec3 v_pos;
out vec4 o_color;
void main() { o_color = vec4(v_pos, 1.0); }
)");
    return p;
}

Mesh quad_mesh(vec3 a, vec3 b, vec3 c, vec3 d) {
    Mesh m;
    m.stride = 3;
    m.attributes = {{"a_pos", 0}};
    for (vec3 v : {a, b, c, d}) m.vertices.insert(m.vertices.end(), {v.x, v.y, v.z});
    m.indices = {0, 1, 2, 0, 2, 3};
    return m;
}

}  // namespace

TEST(perspective_correct_interpolation_vs_ray_cast) {
    // Floor y = -1 seen from the origin; the shader outputs the interpolated
    // world position. Compare with an analytic ray/plane intersection at each
    // pixel centre.
    const int W = 64, H = 64;
    const mat4 proj = perspective(float(kPi / 2), 1.0f, 0.5f, 100.0f);
    const double fy = 1.0 / std::tan(kPi / 4);
    Mesh floor = quad_mesh({-8, -1, -1}, {8, -1, -1}, {8, -1, -12}, {-8, -1, -12});
    RenderTarget rt(W, H, 1);
    rt.clear({0, 0, 0, 0});
    Renderer r(2);
    r.begin(&rt);
    DrawCall d;
    d.program = pos_program().get();
    d.mesh = &floor;
    d.uniforms.set("u_mvp", proj);
    d.state.cull = CullMode::None;
    r.draw(d);
    r.finish();
    int checked = 0, bad = 0;
    double worst = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const vec4 c = rt.color(x, y, 0);
            if (c.w == 0) continue;
            const double nx = (x + 0.5) / (W / 2.0) - 1.0, ny = 1.0 - (y + 0.5) / (H / 2.0);
            const double t = -1.0 / (ny / fy);  // ray (nx/fy, ny/fy, -1) * t hits y = -1
            const double wx = nx / fy * t, wz = -t;
            if (wz > -1.05 || wz < -11.95 || std::fabs(wx) > 7.95) continue;  // stay off the edges
            const double err = std::max(std::fabs(c.x - wx), std::fabs(c.z - wz)) / t;
            worst = std::max(worst, err);
            if (err > 2e-3) ++bad;
            ++checked;
        }
    CHECK_MSG(checked > 600, "only %d pixels checked", checked);
    CHECK_MSG(bad == 0, "%d of %d pixels off; worst relative error %g", bad, checked, worst);
}

TEST(mip_lod_selection_matches_expected) {
    // Unit level: derivatives of exactly 2^k texels give LOD k.
    for (int k = -2; k <= 6; ++k) {
        const float d = std::ldexp(1.0f, k) / 64.0f;
        CHECK_NEAR(compute_lod(64, 64, d, 0, 0, d), double(k), 1e-6);
        CHECK_NEAR(compute_lod(64, 64, d, 0, 0, d * 0.25f), double(k), 1e-6);  // anisotropic: max axis
    }
    // End to end: level k is filled with red = k / 10, so with trilinear
    // filtering the red channel reads back the LOD the sampler used.
    Texture tex(64, 64, std::vector<vec4>(64 * 64));
    tex.generate_mips();
    for (size_t k = 0; k < tex.levels.size(); ++k)
        for (vec4& t : tex.levels[k].texels) t = {float(k) / 10.0f, 0, 0, 1};
    auto prog = ShaderProgram::build(R"(
in vec3 a_pos;
out vec2 v_uv;
void main() { v_uv = a_pos.z * vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5); gl_Position = vec4(a_pos.x, a_pos.y, 0.0, 1.0); }
)",
                                     R"(
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 o_color;
void main() { o_color = texture(u_tex, v_uv); }
)");
    struct Case { double scale; Filter filter; double expect; };
    const Case cases[] = {{1.0, Filter::Trilinear, 0.0}, {4.0, Filter::Trilinear, 2.0}, {16.0, Filter::Trilinear, 4.0},
                          {std::pow(2.0, 1.5), Filter::Trilinear, 1.5}, {std::pow(2.0, 2.4), Filter::BilinearMipNearest, 2.0},
                          {std::pow(2.0, 2.6), Filter::BilinearMipNearest, 3.0}, {0.5, Filter::Trilinear, 0.0}};
    for (const Case& c : cases) {
        tex.filter = c.filter;
        const float s = float(c.scale);
        Mesh m = quad_mesh({-1, -1, s}, {1, -1, s}, {1, 1, s}, {-1, 1, s});
        RenderTarget rt(64, 64, 1);
        Renderer r(1);
        r.begin(&rt);
        DrawCall d;
        d.program = prog.get();
        d.mesh = &m;
        d.uniforms.set_texture("u_tex", &tex);
        d.state.cull = CullMode::None;
        r.draw(d);
        r.finish();
        int bad = 0;
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x)
                if (std::fabs(rt.color(x, y, 0).x * 10.0 - c.expect) > 1e-3) ++bad;
        CHECK_MSG(bad == 0, "scale %g: %d pixels with wrong LOD (pixel 10,10 reads %g)", c.scale, bad,
                  double(rt.color(10, 10, 0).x * 10.0f));
    }
}

TEST(depth_ordering_interpenetrating_planes) {
    // Plane A goes from depth -0.5 (left) to 0.5 (right), plane B the other
    // way; they cross at x = 0. Left of the crossing A must win, right B wins,
    // in either draw order.
    auto prog = ShaderProgram::build(R"(
uniform vec4 u_color;
in vec3 a_pos;
void main() { gl_Position = vec4(a_pos, 1.0); }
)",
                                     R"(
uniform vec4 u_color;
out vec4 o_color;
void main() { o_color = u_color; }
)");
    Mesh a = quad_mesh({-1, -1, -0.5f}, {1, -1, 0.5f}, {1, 1, 0.5f}, {-1, 1, -0.5f});
    Mesh b = quad_mesh({-1, -1, 0.5f}, {1, -1, -0.5f}, {1, 1, -0.5f}, {-1, 1, 0.5f});
    for (int order = 0; order < 2; ++order)
        for (int samples : {1, 4}) {
            RenderTarget rt(64, 32, samples);
            Renderer r(4);
            r.begin(&rt);
            for (int i = 0; i < 2; ++i) {
                const bool first_a = (i == 0) == (order == 0);
                DrawCall d;
                d.program = prog.get();
                d.mesh = first_a ? &a : &b;
                d.uniforms.set("u_color", first_a ? vec4(1, 0, 0, 1) : vec4(0, 1, 0, 1));
                r.draw(d);
            }
            r.finish();
            const std::vector<vec4> res = rt.resolve();
            int bad = 0;
            for (int y = 0; y < 32; ++y)
                for (int x = 0; x < 64; ++x) {
                    if (x == 31 || x == 32) continue;  // the crossing column
                    const vec4 c = res[size_t(y * 64 + x)];
                    const bool want_a = x < 32;
                    if (want_a ? (c.x != 1 || c.y != 0) : (c.x != 0 || c.y != 1)) ++bad;
                }
            CHECK_MSG(bad == 0, "order=%d samples=%d: %d pixels wrong", order, samples, bad);
        }
}

TEST(blending_and_culling) {
    auto prog = ShaderProgram::build(R"(
in vec3 a_pos;
void main() { gl_Position = vec4(a_pos, 1.0); }
)",
                                     R"(
uniform vec4 u_color;
out vec4 o_color;
void main() { o_color = u_color; }
)");
    Mesh ccw = quad_mesh({-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0});
    Mesh cw = quad_mesh({-1, -1, 0}, {-1, 1, 0}, {1, 1, 0}, {1, -1, 0});
    auto run = [&](const Mesh& m, CullMode cull, BlendMode blend, vec4 color) {
        RenderTarget rt(8, 8, 1);
        rt.clear({0, 0, 1, 1});
        Renderer r(1);
        r.begin(&rt);
        DrawCall d;
        d.program = prog.get();
        d.mesh = &m;
        d.uniforms.set("u_color", color);
        d.state.cull = cull;
        d.state.blend = blend;
        r.draw(d);
        r.finish();
        return rt.color(3, 4, 0);
    };
    const vec4 half_red(1, 0, 0, 0.5f);
    vec4 c = run(ccw, CullMode::Back, BlendMode::Alpha, half_red);
    CHECK(c.x == 0.5f && c.y == 0.0f && c.z == 0.5f && c.w == 1.0f);
    c = run(cw, CullMode::Back, BlendMode::Opaque, half_red);  // back-facing: culled
    CHECK(c.x == 0.0f && c.z == 1.0f);
    c = run(cw, CullMode::Front, BlendMode::Opaque, half_red);
    CHECK(c.x == 1.0f && c.w == 0.5f);
    c = run(ccw, CullMode::Front, BlendMode::Opaque, half_red);
    CHECK(c.x == 0.0f);
    c = run(ccw, CullMode::None, BlendMode::Additive, vec4(0.25f, 0.5f, 0, 0));
    CHECK(c.x == 0.25f && c.y == 0.5f && c.z == 1.0f);
}
