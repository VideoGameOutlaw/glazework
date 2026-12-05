#include "scenes.h"

#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>

#include "meshes.h"

namespace gw {
namespace {

// ---------------------------------------------------------------- shaders --

const char* kLitVS = R"(
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform vec2 u_uv_scale;
in vec3 a_pos;
in vec3 a_normal;
in vec2 a_uv;
out vec3 v_normal;
out vec3 v_world;
out vec2 v_uv;
void main() {
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world = wp.xyz;
    v_normal = (u_model * vec4(a_normal, 0.0)).xyz;
    v_uv = a_uv * u_uv_scale;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
)";

// Blinn-Phong with a sun, hemisphere ambient, alpha cut-out and distance fog.
const char* kLitFS = R"(
uniform sampler2D u_tex;
uniform vec3 u_sun;
uniform vec3 u_eye;
uniform vec3 u_tint;
uniform vec3 u_fog_color;
uniform float u_fog_density;
uniform float u_shininess;
uniform float u_alpha_cut;
in vec3 v_normal;
in vec3 v_world;
in vec2 v_uv;
out vec4 o_color;
void main() {
    vec4 albedo = texture(u_tex, v_uv);
    if (albedo.a < u_alpha_cut) {
        discard;
    }
    vec3 n = normalize(v_normal);
    vec3 l = normalize(u_sun);
    vec3 v = normalize(u_eye - v_world);
    float diff = max(dot(n, l), 0.0);
    float hemi = 0.5 + 0.5 * n.y;
    vec3 h = normalize(l + v);
    float spec = 0.0;
    if (diff > 0.0) {
        spec = pow(max(dot(n, h), 0.0), u_shininess) * 0.35;
    }
    vec3 ambient = mix(vec3(0.20, 0.18, 0.16), vec3(0.32, 0.36, 0.45), hemi);
    vec3 c = albedo.rgb * u_tint * (ambient + vec3(1.0, 0.95, 0.85) * diff) + vec3(spec);
    float d = distance(u_eye, v_world);
    float fog = exp(-d * u_fog_density);
    o_color = vec4(mix(u_fog_color, c, fog), 1.0);  // opaque: albedo.a only drives the cut-out
}
)";

// Terrain: the vertex shader displaces a flat grid by a height texture and
// derives the normal from four neighbouring height samples.
const char* kTerrainVS = R"(
uniform mat4 u_mvp;
uniform sampler2D u_height;
uniform float u_scale;
uniform float u_amp;
uniform float u_texel;
in vec3 a_pos;
in vec2 a_uv;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out float v_height;
void main() {
    float h = textureLod(u_height, a_uv, 0.0).r;
    float hl = textureLod(u_height, a_uv - vec2(u_texel, 0.0), 0.0).r;
    float hr = textureLod(u_height, a_uv + vec2(u_texel, 0.0), 0.0).r;
    float hd = textureLod(u_height, a_uv - vec2(0.0, u_texel), 0.0).r;
    float hu = textureLod(u_height, a_uv + vec2(0.0, u_texel), 0.0).r;
    // a_pos spans [-1, 1] for uv in [0, 1], so the samples at uv -/+ u_texel
    // are 2 * u_texel * 2 * u_scale world units apart.
    float step = 4.0 * u_texel * u_scale;
    v_normal = normalize(vec3((hl - hr) * u_amp, step, (hd - hu) * u_amp));
    vec3 p = vec3(a_pos.x * u_scale, h * u_amp, a_pos.z * u_scale);
    v_world = p;
    v_uv = a_uv * 48.0;
    v_height = h;
    gl_Position = u_mvp * vec4(p, 1.0);
}
)";

const char* kTerrainFS = R"(
uniform sampler2D u_detail;
uniform vec3 u_sun;
uniform vec3 u_eye;
uniform vec3 u_fog_color;
uniform float u_fog_density;
in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
in float v_height;
out vec4 o_color;
void main() {
    vec3 n = normalize(v_normal);
    float slope = 1.0 - n.y;
    vec3 grass = vec3(0.24, 0.42, 0.16);
    vec3 rock = vec3(0.42, 0.38, 0.34);
    vec3 snow = vec3(0.92, 0.94, 0.98);
    vec3 base = mix(grass, rock, smoothstep(0.12, 0.35, slope));
    base = mix(base, snow, smoothstep(0.5, 0.62, v_height) * (1.0 - smoothstep(0.3, 0.6, slope)));
    float detail = texture(u_detail, v_uv).r;
    float diff = max(dot(n, normalize(u_sun)), 0.0);
    vec3 c = base * detail * (0.35 + 0.8 * diff);
    float d = distance(u_eye, v_world);
    float fog = exp(-d * u_fog_density);
    o_color = vec4(mix(u_fog_color, c, fog), 1.0);
}
)";

// Water: animated by the fragment position, alpha-blended over the terrain.
const char* kWaterVS = R"(
uniform mat4 u_mvp;
in vec3 a_pos;
out vec3 v_world;
void main() {
    v_world = a_pos;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
)";

const char* kWaterFS = R"(
uniform vec3 u_eye;
uniform vec3 u_fog_color;
uniform float u_fog_density;
uniform float u_time;
in vec3 v_world;
out vec4 o_color;
void main() {
    float ripple = 0.0;
    for (int i = 0; i < 3; i++) {
        float k = 0.15 + float(i) * 0.11;
        ripple = ripple + sin(v_world.x * k + v_world.z * k * 0.7 + u_time * (1.0 + float(i))) * 0.33;
    }
    vec3 v = normalize(u_eye - v_world);
    float fresnel = 0.25 + 0.75 * pow(1.0 - max(v.y, 0.0), 4.0);
    vec3 deep = vec3(0.05, 0.18, 0.28);
    vec3 sky = vec3(0.62, 0.72, 0.82);
    vec3 c = mix(deep, sky, clamp(fresnel + ripple * 0.05, 0.0, 1.0));
    float d = distance(u_eye, v_world);
    float fog = exp(-d * u_fog_density);
    o_color = vec4(mix(u_fog_color, c, fog), 0.55 + 0.35 * fresnel);
}
)";

// Full-screen sky gradient drawn first with depth writes off.
const char* kSkyVS = R"(
in vec3 a_pos;
out float v_t;
void main() {
    v_t = a_pos.y * 0.5 + 0.5;
    gl_Position = vec4(a_pos.x, a_pos.y, 0.999, 1.0);
}
)";

const char* kSkyFS = R"(
uniform vec3 u_top;
uniform vec3 u_bottom;
in float v_t;
out vec4 o_color;
void main() {
    o_color = vec4(mix(u_bottom, u_top, v_t * v_t), 1.0);
}
)";

// --------------------------------------------------------------- caching --

struct Assets {
    std::map<std::string, std::shared_ptr<ShaderProgram>> programs;
    std::map<std::string, Texture> textures;
    std::map<std::string, Mesh> meshes;
};

std::shared_ptr<ShaderProgram> program(Assets& a, const std::string& key, const char* vs, const char* fs) {
    auto it = a.programs.find(key);
    if (it != a.programs.end()) return it->second;
    return a.programs[key] = ShaderProgram::build(vs, fs);
}

Mesh fullscreen_quad() {
    Mesh m;
    m.stride = 3;
    m.attributes = {{"a_pos", 0}};
    m.vertices = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};
    m.indices = {0, 1, 2, 0, 2, 3};
    return m;
}

DrawCall sky_draw(Assets& a, vec3 top, vec3 bottom) {
    DrawCall d;
    d.program = program(a, "sky", kSkyVS, kSkyFS).get();
    d.mesh = &a.meshes["sky"];
    d.uniforms.set("u_top", top);
    d.uniforms.set("u_bottom", bottom);
    d.state.depth_write = false;
    d.state.cull = CullMode::None;
    return d;
}

void lit_common(DrawCall& d, const mat4& vp, const mat4& model, vec3 eye, vec3 sun, vec3 fog, float density) {
    d.uniforms.set("u_mvp", vp * model);
    d.uniforms.set("u_model", model);
    d.uniforms.set("u_eye", eye);
    d.uniforms.set("u_sun", sun);
    d.uniforms.set("u_fog_color", fog);
    d.uniforms.set("u_fog_density", density);
    d.uniforms.set("u_uv_scale", vec2(1, 1));
    d.uniforms.set("u_tint", vec3(1, 1, 1));
    d.uniforms.set("u_shininess", 32.0f);
    d.uniforms.set("u_alpha_cut", -1.0f);
}

// ------------------------------------------------------------------ cube --

void build_cube(Assets& a, std::vector<DrawCall>& draws, const RenderOptions& o) {
    if (a.meshes.empty()) {
        a.meshes["sky"] = fullscreen_quad();
        MeshBuilder cube;
        cube.box({0, 0, 0}, {2, 2, 2}, 0.5f);
        a.meshes["cube"] = cube.build();
        MeshBuilder floor;
        floor.quad({-20, -1.6f, 20}, {20, -1.6f, 20}, {20, -1.6f, -20}, {-20, -1.6f, -20}, {0, 1, 0}, {0, 0}, {20, 20});
        a.meshes["floor"] = floor.build();
        a.textures["tile"] = make_tile_texture(128);
        a.textures["marble"] = make_marble_texture(128);
    }
    const float aspect = float(o.width) / float(o.height);
    const vec3 eye(0.0f, 1.6f, 4.4f);
    const mat4 vp = perspective(0.9f, aspect, 0.1f, 60.0f) * look_at(eye, {0, -0.2f, 0}, {0, 1, 0});
    const vec3 sun = normalize({-0.45f, 0.9f, 0.7f}), fog(0.72f, 0.78f, 0.86f);
    draws.push_back(sky_draw(a, {0.42f, 0.58f, 0.82f}, fog));
    const auto lit = program(a, "lit", kLitVS, kLitFS);

    DrawCall floor;
    floor.program = lit.get();
    floor.mesh = &a.meshes["floor"];
    lit_common(floor, vp, mat4::identity(), eye, sun, fog, 0.05f);
    floor.uniforms.set_texture("u_tex", &a.textures["marble"]);
    floor.uniforms.set("u_shininess", 64.0f);
    draws.push_back(floor);

    const float angle = float(o.frame) * 0.15f + 0.6f;
    const mat4 model = rotate_y(angle) * rotate_x(0.35f + float(o.frame) * 0.05f);
    DrawCall cube;
    cube.program = lit.get();
    cube.mesh = &a.meshes["cube"];
    lit_common(cube, vp, model, eye, sun, fog, 0.05f);
    cube.uniforms.set_texture("u_tex", &a.textures["tile"]);
    draws.push_back(cube);
}

// --------------------------------------------------------------- terrain --

void build_terrain(Assets& a, std::vector<DrawCall>& draws, const RenderOptions& o) {
    const int N = 160;          // grid cells per side
    const float scale = 60.0f;  // world half-size
    const float amp = 18.0f;
    const float sea = 0.05f * amp;
    if (a.meshes.empty()) {
        a.meshes["sky"] = fullscreen_quad();
        Mesh grid;
        grid.stride = 5;
        grid.attributes = {{"a_pos", 0}, {"a_uv", 3}};
        for (int z = 0; z <= N; ++z)
            for (int x = 0; x <= N; ++x) {
                const float u = float(x) / float(N), v = float(z) / float(N);
                grid.vertices.insert(grid.vertices.end(), {u * 2 - 1, 0, v * 2 - 1, u, v});
            }
        for (int z = 0; z < N; ++z)
            for (int x = 0; x < N; ++x) {
                const uint32_t i = uint32_t(z * (N + 1) + x);
                grid.indices.insert(grid.indices.end(), {i, i + uint32_t(N + 1), i + 1});
                grid.indices.insert(grid.indices.end(), {i + 1, i + uint32_t(N + 1), i + uint32_t(N + 2)});
            }
        a.meshes["terrain"] = std::move(grid);
        Mesh water;
        water.stride = 3;
        water.attributes = {{"a_pos", 0}};
        water.vertices = {-scale, sea, scale, scale, sea, scale, scale, sea, -scale, -scale, sea, -scale};
        water.indices = {0, 1, 2, 0, 2, 3};
        a.meshes["water"] = std::move(water);
        a.textures["height"] = make_heightmap(256);
        a.textures["grass"] = make_grass_texture(128);
    }
    const float aspect = float(o.width) / float(o.height);
    const float t = float(o.frame) * 0.8f;
    const vec3 eye(-8.0f + t, 9.0f, 50.0f - t * 0.5f);
    const vec3 target(4.0f + t, 3.0f, 0.0f);
    const mat4 vp = perspective(1.0f, aspect, 0.3f, 200.0f) * look_at(eye, target, {0, 1, 0});
    const vec3 fog(0.70f, 0.76f, 0.84f), sun = normalize({-0.5f, 0.8f, -0.3f});
    const float density = 0.009f;
    draws.push_back(sky_draw(a, {0.36f, 0.52f, 0.78f}, fog));

    DrawCall terr;
    terr.program = program(a, "terrain", kTerrainVS, kTerrainFS).get();
    terr.mesh = &a.meshes["terrain"];
    terr.uniforms.set("u_mvp", vp);
    terr.uniforms.set_texture("u_height", &a.textures["height"]);
    terr.uniforms.set_texture("u_detail", &a.textures["grass"]);
    terr.uniforms.set("u_scale", scale);
    terr.uniforms.set("u_amp", amp);
    terr.uniforms.set("u_texel", 1.0f / 256.0f);
    terr.uniforms.set("u_sun", sun);
    terr.uniforms.set("u_eye", eye);
    terr.uniforms.set("u_fog_color", fog);
    terr.uniforms.set("u_fog_density", density);
    draws.push_back(terr);

    DrawCall water;
    water.program = program(a, "water", kWaterVS, kWaterFS).get();
    water.mesh = &a.meshes["water"];
    water.uniforms.set("u_mvp", vp);
    water.uniforms.set("u_eye", eye);
    water.uniforms.set("u_fog_color", fog);
    water.uniforms.set("u_fog_density", density);
    water.uniforms.set("u_time", float(o.frame) * 0.4f);
    water.state.blend = BlendMode::Alpha;
    water.state.depth_write = false;
    water.state.cull = CullMode::None;
    draws.push_back(water);
}

// ------------------------------------------------------------- courtyard --

void build_courtyard(Assets& a, std::vector<DrawCall>& draws, const RenderOptions& o) {
    const float hx = 9.0f, hz = 14.0f;  // inner courtyard half extents
    if (a.meshes.empty()) {
        a.meshes["sky"] = fullscreen_quad();
        MeshBuilder floor;
        floor.quad({-hx - 4, 0, hz + 4}, {hx + 4, 0, hz + 4}, {hx + 4, 0, -hz - 4}, {-hx - 4, 0, -hz - 4},
                   {0, 1, 0}, {0, 0}, {(hx + 4) * 0.5f, (hz + 4) * 0.5f});
        a.meshes["floor"] = floor.build();

        MeshBuilder cols, walls, beams, banners;
        for (int side = 0; side < 2; ++side) {
            const float x = side == 0 ? -hx : hx;
            const float wall_x = side == 0 ? -hx - 3.5f : hx + 3.5f;
            for (int story = 0; story < 2; ++story) {
                const float y0 = story * 5.0f;
                for (int i = 0; i <= 7; ++i) {
                    const float z = -hz + float(i) * (2.0f * hz / 7.0f);
                    cols.cylinder({x, y0, z}, 0.42f - 0.08f * float(story), 4.2f, 20, 0.5f);
                    cols.box({x, y0 + 0.15f, z}, {1.1f, 0.3f, 1.1f}, 0.5f);         // base
                    cols.box({x, y0 + 4.25f, z}, {1.15f, 0.3f, 1.15f}, 0.5f);       // capital
                }
                beams.box({x, y0 + 4.75f, 0}, {1.3f, 0.7f, 2 * hz + 1.2f}, 0.5f);  // architrave
                beams.box({(x + wall_x) * 0.5f, y0 + 4.95f, 0}, {3.6f, 0.3f, 2 * hz + 1.2f}, 0.5f);  // gallery floor
            }
            walls.box({wall_x, 6.0f, 0}, {0.6f, 12.0f, 2 * hz + 8}, 0.5f);
            // Banners hang between the upper columns, facing the courtyard centre.
            for (int i = 0; i < 7; i += 2) {
                const float z0 = -hz + float(i) * (2.0f * hz / 7.0f) + 0.9f;
                const float z1 = z0 + 2.0f * hz / 7.0f - 1.8f;
                const float bx = x + (side == 0 ? 0.05f : -0.05f);
                const vec3 n(side == 0 ? 1.0f : -1.0f, 0, 0);
                if (side == 0) banners.quad({bx, 5.6f, z1}, {bx, 5.6f, z0}, {bx, 9.4f, z0}, {bx, 9.4f, z1}, n, {0, 0}, {1, 1});
                else banners.quad({bx, 5.6f, z0}, {bx, 5.6f, z1}, {bx, 9.4f, z1}, {bx, 9.4f, z0}, n, {0, 0}, {1, 1});
            }
        }
        walls.box({0, 6.0f, -hz - 3.5f}, {2 * hx + 8, 12.0f, 0.6f}, 0.5f);  // far wall
        a.meshes["cols"] = cols.build();
        a.meshes["walls"] = walls.build();
        a.meshes["beams"] = beams.build();
        a.meshes["banners"] = banners.build();
        a.textures["marble"] = make_marble_texture(256);
        a.textures["stone"] = make_stone_texture(128);
        a.textures["brick"] = make_brick_texture(128);
        a.textures["banner"] = make_banner_texture(64, 128);
    }
    const float aspect = float(o.width) / float(o.height);
    const float sway = float(o.frame) * 0.05f;
    // The camera stands close to a column so the near plane cuts through it.
    const vec3 eye(-hx + 1.1f + sway, 1.7f, hz - 0.6f);
    const vec3 target(1.5f, 3.6f, -hz);
    const mat4 vp = perspective(1.15f, aspect, 0.25f, 120.0f) * look_at(eye, target, {0, 1, 0});
    const vec3 fog(0.80f, 0.78f, 0.74f), sun = normalize({0.45f, 0.9f, 0.35f});
    const float density = 0.008f;
    draws.push_back(sky_draw(a, {0.45f, 0.62f, 0.86f}, {0.86f, 0.84f, 0.80f}));
    const auto lit = program(a, "lit", kLitVS, kLitFS);
    struct Part { const char* mesh; const char* tex; vec3 tint; float shine; };
    const Part parts[] = {{"floor", "marble", {1, 1, 1}, 80.0f},
                          {"walls", "brick", {1, 1, 1}, 8.0f},
                          {"cols", "stone", {1.0f, 0.97f, 0.92f}, 24.0f},
                          {"beams", "stone", {0.92f, 0.88f, 0.82f}, 16.0f}};
    for (const Part& p : parts) {
        DrawCall d;
        d.program = lit.get();
        d.mesh = &a.meshes[p.mesh];
        lit_common(d, vp, mat4::identity(), eye, sun, fog, density);
        d.uniforms.set_texture("u_tex", &a.textures[p.tex]);
        d.uniforms.set("u_tint", p.tint);
        d.uniforms.set("u_shininess", p.shine);
        draws.push_back(d);
    }
    DrawCall b;
    b.program = lit.get();
    b.mesh = &a.meshes["banners"];
    lit_common(b, vp, mat4::identity(), eye, sun, fog, density);
    b.uniforms.set_texture("u_tex", &a.textures["banner"]);
    b.uniforms.set("u_alpha_cut", 0.5f);
    b.uniforms.set("u_shininess", 4.0f);
    b.state.cull = CullMode::None;
    draws.push_back(b);
}

using Builder = void (*)(Assets&, std::vector<DrawCall>&, const RenderOptions&);
Builder builder_for(const std::string& name) {
    if (name == "cube") return build_cube;
    if (name == "terrain") return build_terrain;
    if (name == "courtyard") return build_courtyard;
    throw std::runtime_error("unknown scene '" + name + "' (try cube, terrain, courtyard)");
}

Assets& assets_for(const std::string& name) {
    static std::map<std::string, Assets> cache;  // scenes are built once per process
    return cache[name];
}

}  // namespace

const std::vector<std::string>& scene_names() {
    static const std::vector<std::string> names = {"cube", "terrain", "courtyard"};
    return names;
}

RenderOutput render_scene(const std::string& name, const RenderOptions& opt) {
    Builder build = builder_for(name);
    Assets& assets = assets_for(name);
    std::vector<DrawCall> draws;
    build(assets, draws, opt);
    RenderTarget rt(opt.width, opt.height, opt.samples);
    rt.clear({0, 0, 0, 1});
    Renderer r(opt.threads);
    r.begin(&rt);
    for (const DrawCall& d : draws) r.draw(d);
    r.finish();
    RenderOutput out;
    out.stats = r.stats();
    auto t0 = std::chrono::steady_clock::now();
    out.image = rt.resolve8();
    out.stats.resolve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<std::pair<std::string, std::shared_ptr<ShaderProgram>>> scene_programs(const std::string& name) {
    RenderOptions o;
    o.width = 16;
    o.height = 16;
    std::vector<DrawCall> draws;
    Assets& assets = assets_for(name);
    builder_for(name)(assets, draws, o);
    std::vector<std::pair<std::string, std::shared_ptr<ShaderProgram>>> out(assets.programs.begin(), assets.programs.end());
    return out;
}

}  // namespace gw
