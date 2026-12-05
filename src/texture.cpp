#include "texture.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace gw {

float compute_lod(int width, int height, float dudx, float dvdx, float dudy, float dvdy) {
    const float ax = dudx * float(width), bx = dvdx * float(height);
    const float ay = dudy * float(width), by = dvdy * float(height);
    const float rx = ax * ax + bx * bx;
    const float ry = ay * ay + by * by;
    const float rho2 = std::max(rx, ry);
    // log2(sqrt(r)) = 0.5 * log2(r); log2 is exact for powers of two.
    return 0.5f * float(log2_d(double(rho2)));
}

Texture::Texture(int w, int h, std::vector<vec4> texels) {
    levels.push_back(Level{w, h, std::move(texels)});
}

void Texture::generate_mips() {
    levels.resize(1);
    while (levels.back().w > 1 || levels.back().h > 1) {
        const Level& src = levels.back();
        Level dst;
        dst.w = std::max(1, src.w / 2);
        dst.h = std::max(1, src.h / 2);
        dst.texels.resize(size_t(dst.w) * size_t(dst.h));
        for (int y = 0; y < dst.h; ++y)
            for (int x = 0; x < dst.w; ++x) {
                const int x0 = std::min(2 * x, src.w - 1), x1 = std::min(2 * x + 1, src.w - 1);
                const int y0 = std::min(2 * y, src.h - 1), y1 = std::min(2 * y + 1, src.h - 1);
                vec4 s = src.texels[size_t(y0) * size_t(src.w) + size_t(x0)] +
                         src.texels[size_t(y0) * size_t(src.w) + size_t(x1)] +
                         src.texels[size_t(y1) * size_t(src.w) + size_t(x0)] +
                         src.texels[size_t(y1) * size_t(src.w) + size_t(x1)];
                dst.texels[size_t(y) * size_t(dst.w) + size_t(x)] = s * 0.25f;
            }
        levels.push_back(std::move(dst));
    }
}

vec4 Texture::fetch(int level, int x, int y) const {
    const Level& l = levels[size_t(level)];
    if (wrap == Wrap::Repeat) {
        x %= l.w; if (x < 0) x += l.w;
        y %= l.h; if (y < 0) y += l.h;
    } else {
        x = std::clamp(x, 0, l.w - 1);
        y = std::clamp(y, 0, l.h - 1);
    }
    return l.texels[size_t(y) * size_t(l.w) + size_t(x)];
}

namespace {
// NaN, infinite and absurdly large coordinates (whose product with the level
// size could overflow to infinity) sample texel 0.
float sanitize(float t) { return std::fabs(t) < 1e30f ? t : 0.0f; }

// Converts a floored (integer-valued) texel coordinate to an int that fetch()
// maps to the same texel. Coordinates like u = 1e6 on a 4096-texel level
// exceed INT_MAX, so the range is reduced first; fmod is exact in IEEE.
int texel_index(float f, int size, Wrap wrap) {
    if (!std::isfinite(f)) return 0;
    if (wrap == Wrap::Repeat) {
        double r = std::fmod(double(f), double(size));
        if (r < 0.0) r += double(size);
        return int(r);
    }
    return int(clampf(f, -1.0f, float(size)));
}
}  // namespace

vec4 Texture::sample_nearest(int level, float u, float v) const {
    const Level& l = levels[size_t(level)];
    const float x = std::floor(sanitize(u) * float(l.w));
    const float y = std::floor(sanitize(v) * float(l.h));
    return fetch(level, texel_index(x, l.w, wrap), texel_index(y, l.h, wrap));
}

vec4 Texture::sample_bilinear(int level, float u, float v) const {
    const Level& l = levels[size_t(level)];
    // Texel centres sit at (i + 0.5) / size.
    const float x = sanitize(u) * float(l.w) - 0.5f;
    const float y = sanitize(v) * float(l.h) - 0.5f;
    const float fx0 = std::floor(x), fy0 = std::floor(y);
    const float tx = x - fx0, ty = y - fy0;
    const int x0 = texel_index(fx0, l.w, wrap), y0 = texel_index(fy0, l.h, wrap);
    const vec4 a = fetch(level, x0, y0), b = fetch(level, x0 + 1, y0);
    const vec4 c = fetch(level, x0, y0 + 1), d = fetch(level, x0 + 1, y0 + 1);
    return lerp4(lerp4(a, b, tx), lerp4(c, d, tx), ty);
}

vec4 Texture::sample(float u, float v, float lod) const {
    if (levels.empty()) return {1, 0, 1, 1};
    const int max_level = int(levels.size()) - 1;
    if (!(lod == lod)) lod = 0.0f;  // NaN derivatives (e.g. degenerate helper lanes)
    switch (filter) {
        case Filter::Nearest: return sample_nearest(0, u, v);
        case Filter::Bilinear: return sample_bilinear(0, u, v);
        case Filter::BilinearMipNearest: {
            const float l = clampf(std::floor(lod + 0.5f), 0.0f, float(max_level));
            return sample_bilinear(int(l), u, v);
        }
        case Filter::Trilinear: break;
    }
    const float l = clampf(lod, 0.0f, float(max_level));
    const int l0 = int(std::floor(l));
    const int l1 = std::min(l0 + 1, max_level);
    const float t = l - float(l0);
    const vec4 a = sample_bilinear(l0, u, v);
    if (t == 0.0f || l0 == l1) return a;
    return lerp4(a, sample_bilinear(l1, u, v), t);
}

}  // namespace gw
