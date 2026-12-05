#include "fixture.h"

#include <cstdio>
#include <memory>

namespace gw {

namespace {
const char* kCountVS = R"(
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos.x, a_pos.y, 0.0, 1.0); }
)";
const char* kCountFS = R"(
out vec4 o_color;
void main() { o_color = vec4(1.0, 0.0, 0.0, 0.0); }
)";
}  // namespace

RenderTarget render_coverage(const std::vector<vec2>& v, int width, int height, int samples, int threads, int tile) {
    static const std::shared_ptr<ShaderProgram> prog = ShaderProgram::build(kCountVS, kCountFS);
    Mesh mesh;
    mesh.stride = 2;
    mesh.attributes = {{"a_pos", 0}};
    for (size_t i = 0; i < v.size(); ++i) {
        mesh.vertices.push_back(v[i].x / float(width) * 2.0f - 1.0f);
        mesh.vertices.push_back(1.0f - v[i].y / float(height) * 2.0f);
        mesh.indices.push_back(uint32_t(i));
    }
    RenderTarget rt(width, height, samples);
    rt.clear({0, 0, 0, 0});
    Renderer r(threads, tile);
    r.begin(&rt);
    DrawCall d;
    d.program = prog.get();
    d.mesh = &mesh;
    d.state.cull = CullMode::None;
    d.state.depth_test = false;
    d.state.depth_write = false;
    d.state.blend = BlendMode::Additive;
    r.draw(d);
    r.finish();
    return rt;
}

std::string coverage_fixture_json() {
    const int W = 16, H = 16;
    // Coordinates in pixels; .5 values sit exactly on sample rows/columns of
    // the 1x pattern and multiples of 1/8 hit the 4x pattern positions.
    const std::vector<std::vector<vec2>> tris = {
        {{1.5f, 1.5f}, {6.5f, 1.5f}, {1.5f, 6.5f}},        // top and left edges through pixel centres
        {{6.5f, 1.5f}, {6.5f, 6.5f}, {1.5f, 6.5f}},        // its partner: bottom and right edges
        {{8.0f, 2.0f}, {14.0f, 3.0f}, {10.0f, 9.0f}},
        {{2.0f, 8.0f}, {7.25f, 15.5f}, {0.375f, 14.0f}},
        {{9.375f, 9.625f}, {15.875f, 11.0f}, {12.0f, 15.75f}},
        {{3.5f, 3.5f}, {12.5f, 3.5f}, {12.5f, 12.5f}},     // horizontal top edge on a sample row
        {{0.1171875f, 0.0f}, {16.0f, 7.8125f}, {4.5f, 16.0f}},
        {{5.625f, 10.125f}, {5.625f, 13.875f}, {11.125f, 10.125f}},  // edges through 4x sample positions
    };
    std::string json = "{\n  \"width\": 16, \"height\": 16, \"samples\": 4,\n  \"triangles\": [\n";
    char buf[96];
    for (size_t t = 0; t < tris.size(); ++t) {
        RenderTarget rt = render_coverage(tris[t], W, H, 4);
        json += "    {\"v\": [";
        for (int i = 0; i < 3; ++i) {
            std::snprintf(buf, sizeof buf, "%s[%.9g, %.9g]", i ? ", " : "", double(tris[t][size_t(i)].x),
                          double(tris[t][size_t(i)].y));
            json += buf;
        }
        json += "], \"masks\": [";
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int mask = 0;
                for (int s = 0; s < 4; ++s)
                    if (rt.color(x, y, s).x > 0.5f) mask |= 1 << s;
                std::snprintf(buf, sizeof buf, "%s%d", (x || y) ? "," : "", mask);
                json += buf;
            }
        json += t + 1 < tris.size() ? "]},\n" : "]}\n";
    }
    json += "  ]\n}\n";
    return json;
}

}  // namespace gw
