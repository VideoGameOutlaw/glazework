// The rasterization pipeline: vertex fetch + shading, homogeneous clipping,
// perspective divide, viewport transform, culling, tile binning, tile
// rasterization with fixed-point edge functions, fragment shading on 2x2
// quads, depth test, blending and MSAA resolve.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gw_math.h"
#include "png.h"
#include "shader.h"
#include "texture.h"

namespace gw {

constexpr int kSubpixelBits = 8;
constexpr int kSubpixel = 1 << kSubpixelBits;  // 256 steps per pixel
constexpr int kMaxVaryings = 32;               // floats per vertex
constexpr int kMaxSamplers = 8;

// Sample positions inside a pixel in 1/256 pixel units (D3D standard patterns).
struct SamplePattern {
    int count;
    int x[4], y[4];
};
const SamplePattern& sample_pattern(int samples);

enum class CullMode { None, Back, Front };
enum class BlendMode { Opaque, Alpha, Additive };
enum class DepthFunc { Less, LessEqual, Always };

struct RasterState {
    CullMode cull = CullMode::Back;
    bool depth_test = true;
    bool depth_write = true;
    DepthFunc depth_func = DepthFunc::Less;
    BlendMode blend = BlendMode::Opaque;
};

// A linked vertex + fragment program pair.
struct ShaderProgram {
    Program vs, fs;
    struct Varying {
        std::string name;
        int vs_reg, fs_reg, width, offset;
    };
    std::vector<Varying> varyings;
    int num_varying_floats = 0;
    // Compiles and links; throws std::runtime_error with a readable message.
    static std::shared_ptr<ShaderProgram> build(const std::string& vs_src, const std::string& fs_src);
};

struct Mesh {
    std::vector<float> vertices;  // interleaved
    int stride = 0;               // floats per vertex
    struct Attribute {
        std::string name;
        int offset;
    };
    std::vector<Attribute> attributes;
    std::vector<uint32_t> indices;  // triangle list
    int vertex_count() const { return stride ? int(vertices.size()) / stride : 0; }
};

struct UniformSet {
    std::map<std::string, std::vector<float>> values;
    std::map<std::string, const Texture*> textures;
    void set(const std::string& n, float v) { values[n] = {v}; }
    void set(const std::string& n, vec2 v) { values[n] = {v.x, v.y}; }
    void set(const std::string& n, vec3 v) { values[n] = {v.x, v.y, v.z}; }
    void set(const std::string& n, vec4 v) { values[n] = {v.x, v.y, v.z, v.w}; }
    void set(const std::string& n, const mat4& m) { values[n].assign(m.m, m.m + 16); }
    void set_texture(const std::string& n, const Texture* t) { textures[n] = t; }
};

struct DrawCall {
    const ShaderProgram* program = nullptr;
    const Mesh* mesh = nullptr;  // must stay alive until Renderer::finish()
    UniformSet uniforms;
    RasterState state;
};

class RenderTarget {
public:
    RenderTarget(int width, int height, int samples);
    int width() const { return w_; }
    int height() const { return h_; }
    int samples() const { return s_; }
    void clear(vec4 color, float depth = 1.0f);
    size_t index(int x, int y, int s) const { return (size_t(y) * size_t(w_) + size_t(x)) * size_t(s_) + size_t(s); }
    vec4& color(int x, int y, int s) { return color_[index(x, y, s)]; }
    const vec4& color(int x, int y, int s) const { return color_[index(x, y, s)]; }
    float& depth(int x, int y, int s) { return depth_[index(x, y, s)]; }
    float depth(int x, int y, int s) const { return depth_[index(x, y, s)]; }
    // Box-filter resolve of all samples of each pixel.
    std::vector<vec4> resolve() const;
    Image8 resolve8() const;  // resolve + clamp + round to 8-bit

private:
    int w_, h_, s_;
    std::vector<vec4> color_;
    std::vector<float> depth_;
};

struct FrameStats {
    double vertex_ms = 0, clip_ms = 0, bin_ms = 0, raster_ms = 0, resolve_ms = 0;
    uint64_t draws = 0, vertices_shaded = 0, triangles_in = 0, triangles_clipped = 0,
             triangles_culled = 0, triangles_setup = 0, bin_entries = 0, quads_shaded = 0,
             samples_written = 0;
    int threads = 1;
    int tiles = 0;
};

struct ScreenTri;
struct DrawRecord;
struct TileWorker;

class Renderer {
public:
    explicit Renderer(int threads = 4, int tile_size = 32);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void begin(RenderTarget* target);
    // Runs vertex shading, clipping and triangle setup immediately.
    void draw(const DrawCall& call);
    // Bins all triangles of the frame into tiles and rasterizes them in parallel.
    void finish();
    const FrameStats& stats() const { return stats_; }
    int threads() const { return threads_; }

private:
    int threads_, tile_;
    RenderTarget* rt_ = nullptr;
    FrameStats stats_;
    std::vector<ScreenTri> tris_;
    std::vector<float> varying_pool_;
    std::vector<std::unique_ptr<DrawRecord>> draws_;

    void raster_tile(int tile_index, const std::vector<uint32_t>& bin, TileWorker& w);
};

// Runs fn(i) for i in [0, n) on up to `threads` threads (work stealing).
void parallel_for(int threads, int n, const std::function<void(int index, int worker)>& fn);

}  // namespace gw
