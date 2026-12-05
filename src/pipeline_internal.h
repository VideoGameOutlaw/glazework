// Internal pipeline structures shared by pipeline.cpp, clip.cpp, raster.cpp
// and the tests.
#pragma once

#include <cstdint>
#include <vector>

#include "pipeline.h"

namespace gw {

// A clipped, projected, snapped triangle ready for rasterization. Vertices are
// ordered so that `area` (twice the signed area in 1/256^2 pixel units) is
// positive; edge i runs from vertex i to vertex (i + 1) % 3.
struct ScreenTri {
    int32_t x[3], y[3];  // 24.8 fixed point, y down
    float z[3];          // window depth in [0, 1]
    float invw[3];       // 1 / clip w
    int64_t area;
    int64_t dx[3], dy[3];
    int32_t bias[3];     // 0 for top/left edges, -1 otherwise (fill rule)
    int minx, miny, maxx, maxy;  // inclusive pixel bounds, clamped to the target
    uint32_t var_offset;         // 3 * num_varying_floats floats in the pool
    uint32_t draw;
};

struct DrawRecord {
    const ShaderProgram* program;
    RasterState state;
    std::vector<float> fs_uniforms;
    const Texture* fs_textures[kMaxSamplers] = {};
};

struct TileWorker {
    ShaderVM vm;
    int bound_draw = -1;
    uint64_t quads = 0, samples = 0;
};

struct SetupContext {
    int width, height;
    CullMode cull;
    uint32_t draw;
    int nvar;
    std::vector<ScreenTri>* out;
    std::vector<float>* pool;
    FrameStats* stats;
};

// Each vertex is 4 clip-space position floats followed by nvar varyings.
void clip_and_setup(const float* v0, const float* v1, const float* v2, SetupContext& ctx);

// Edge function value at a sample position (fixed point).
inline int64_t edge_eval(const ScreenTri& t, int e, int64_t sx, int64_t sy) {
    return t.dx[e] * (sy - t.y[e]) - t.dy[e] * (sx - t.x[e]);
}

}  // namespace gw
