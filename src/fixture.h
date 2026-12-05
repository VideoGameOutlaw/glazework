// Coverage rendering helpers shared by the tests and the web explainer fixture.
#pragma once

#include <string>
#include <vector>

#include "pipeline.h"

namespace gw {

// Renders triangles given in window coordinates (pixels, y down) through the
// full pipeline with additive blending of 1.0 per fragment, so every sample of
// the result holds the number of triangles that covered it. Culling is off.
// Coordinates are mapped to NDC with x / w * 2 - 1, which is exact for
// power-of-two sizes and coordinates on the 1/256 sub-pixel grid.
RenderTarget render_coverage(const std::vector<vec2>& tri_vertices, int width, int height, int samples,
                             int threads = 1, int tile = 32);

// JSON with a set of triangles (including exact tie cases) and the per-pixel
// 4x sample coverage masks the C++ rasterizer produced for them.
std::string coverage_fixture_json();

}  // namespace gw
