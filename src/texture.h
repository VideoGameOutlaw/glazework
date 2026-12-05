// Mipmapped RGBA float textures with nearest, bilinear and trilinear sampling.
#pragma once

#include <vector>

#include "gw_math.h"

namespace gw {

enum class Filter { Nearest, Bilinear, BilinearMipNearest, Trilinear };
enum class Wrap { Repeat, Clamp };

// Level of detail from screen-space UV derivatives (UV units, i.e. 0..1 over
// the texture): lambda = log2(max(|dUV/dx|, |dUV/dy|) measured in level-0 texels).
float compute_lod(int width, int height, float dudx, float dvdx, float dudy, float dvdy);

class Texture {
public:
    struct Level {
        int w = 0, h = 0;
        std::vector<vec4> texels;
    };
    std::vector<Level> levels;
    Filter filter = Filter::Trilinear;
    Wrap wrap = Wrap::Repeat;

    Texture() = default;
    Texture(int w, int h, std::vector<vec4> texels);
    void generate_mips();  // 2x2 box filter down to 1x1
    int width() const { return levels.empty() ? 0 : levels[0].w; }
    int height() const { return levels.empty() ? 0 : levels[0].h; }

    vec4 fetch(int level, int x, int y) const;
    vec4 sample_nearest(int level, float u, float v) const;
    vec4 sample_bilinear(int level, float u, float v) const;
    vec4 sample(float u, float v, float lod) const;
};

}  // namespace gw
