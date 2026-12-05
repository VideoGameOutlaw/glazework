// Tile rasterization: walks 2x2 pixel quads inside a tile, evaluates the three
// integer edge functions at every sample, shades covered quads once per pixel
// (helper lanes included so derivatives work), then depth-tests and blends per
// sample. A tile is owned by exactly one thread, so the result is independent
// of the thread count.
#include <algorithm>
#include <cmath>

#include "pipeline_internal.h"

namespace gw {

const SamplePattern& sample_pattern(int samples) {
    // Pixel centre is (128, 128). The 4x pattern is the D3D standard pattern
    // (-2,-6) (6,-2) (-6,2) (2,6) in 1/16 pixel, scaled to 1/256.
    static const SamplePattern one = {1, {128, 0, 0, 0}, {128, 0, 0, 0}};
    static const SamplePattern four = {4, {96, 224, 32, 160}, {32, 96, 160, 224}};
    return samples == 4 ? four : one;
}

namespace {

inline bool depth_pass(DepthFunc f, float z, float stored) {
    switch (f) {
        case DepthFunc::Less: return z < stored;
        case DepthFunc::LessEqual: return z <= stored;
        default: return true;
    }
}

inline void blend(BlendMode m, vec4& dst, const vec4& src) {
    switch (m) {
        case BlendMode::Opaque: dst = src; break;
        case BlendMode::Alpha: {
            const float a = src.w, ia = 1.0f - src.w;
            dst = vec4(src.x * a + dst.x * ia, src.y * a + dst.y * ia, src.z * a + dst.z * ia, a + dst.w * ia);
            break;
        }
        case BlendMode::Additive: dst = dst + src; break;
    }
}

}  // namespace

void Renderer::raster_tile(int tile_index, const std::vector<uint32_t>& bin, TileWorker& wk) {
    RenderTarget& rt = *rt_;
    const int W = rt.width(), H = rt.height();
    const int tiles_x = (W + tile_ - 1) / tile_;
    const int tx0 = (tile_index % tiles_x) * tile_, ty0 = (tile_index / tiles_x) * tile_;
    const int tx1 = std::min(tx0 + tile_, W), ty1 = std::min(ty0 + tile_, H);  // exclusive
    const SamplePattern& sp = sample_pattern(rt.samples());
    const int S = sp.count;

    for (uint32_t ti : bin) {
        const ScreenTri& t = tris_[ti];
        const DrawRecord& d = *draws_[t.draw];
        const Program& fs = d.program->fs;
        if (wk.bound_draw != int(t.draw)) {
            wk.vm.bind(&fs, d.fs_uniforms, d.fs_textures);
            wk.bound_draw = int(t.draw);
        }
        const float* va = varying_pool_.data() + t.var_offset;
        const int nvar = d.program->num_varying_floats;
        const double inv_area = 1.0 / double(t.area);
        const bool early_z = d.state.depth_test && !fs.uses_discard;

        // Clamp the triangle bounds to this tile; quads start on even pixels.
        const int x0 = std::max(t.minx, tx0) & ~1;
        const int y0 = std::max(t.miny, ty0) & ~1;
        const int x1 = std::min(t.maxx, tx1 - 1);
        const int y1 = std::min(t.maxy, ty1 - 1);

        for (int qy = y0; qy <= y1; qy += 2) {
            for (int qx = x0; qx <= x1; qx += 2) {
                // Coverage: bit (p * 4 + s) for pixel p of the quad and sample s.
                unsigned cover = 0;
                for (int p = 0; p < 4; ++p) {
                    const int px = qx + (p & 1), py = qy + (p >> 1);
                    if (px >= W || py >= H) continue;
                    for (int s = 0; s < S; ++s) {
                        const int64_t sx = int64_t(px) * kSubpixel + sp.x[s];
                        const int64_t sy = int64_t(py) * kSubpixel + sp.y[s];
                        if (edge_eval(t, 0, sx, sy) + t.bias[0] >= 0 &&
                            edge_eval(t, 1, sx, sy) + t.bias[1] >= 0 &&
                            edge_eval(t, 2, sx, sy) + t.bias[2] >= 0)
                            cover |= 1U << (p * 4 + s);
                    }
                }
                if (!cover) continue;

                // Per-sample depth (window z is affine in screen space).
                float sz[16];
                for (int p = 0; p < 4; ++p)
                    for (int s = 0; s < S; ++s) {
                        if (!(cover & (1U << (p * 4 + s)))) continue;
                        const int64_t sx = int64_t(qx + (p & 1)) * kSubpixel + sp.x[s];
                        const int64_t sy = int64_t(qy + (p >> 1)) * kSubpixel + sp.y[s];
                        const double b0 = double(edge_eval(t, 1, sx, sy)) * inv_area;
                        const double b1 = double(edge_eval(t, 2, sx, sy)) * inv_area;
                        const double b2 = 1.0 - b0 - b1;
                        sz[p * 4 + s] = float(b0 * t.z[0] + b1 * t.z[1] + b2 * t.z[2]);
                    }
                if (early_z) {
                    for (int p = 0; p < 4; ++p)
                        for (int s = 0; s < S; ++s) {
                            const unsigned bit = 1U << (p * 4 + s);
                            if ((cover & bit) &&
                                !depth_pass(d.state.depth_func, sz[p * 4 + s], rt.depth(qx + (p & 1), qy + (p >> 1), s)))
                                cover &= ~bit;
                        }
                    if (!cover) continue;
                }

                // Fragment inputs at the four pixel centres (helper lanes too).
                for (int p = 0; p < 4; ++p) {
                    const int px = qx + (p & 1), py = qy + (p >> 1);
                    const int64_t cx = int64_t(px) * kSubpixel + kSubpixel / 2;
                    const int64_t cy = int64_t(py) * kSubpixel + kSubpixel / 2;
                    const double b0 = double(edge_eval(t, 1, cx, cy)) * inv_area;
                    const double b1 = double(edge_eval(t, 2, cx, cy)) * inv_area;
                    const double b2 = 1.0 - b0 - b1;
                    // Perspective-correct weights: interpolate a/w and 1/w linearly.
                    const double pw0 = b0 * t.invw[0], pw1 = b1 * t.invw[1], pw2 = b2 * t.invw[2];
                    double sum = pw0 + pw1 + pw2;
                    if (!(std::fabs(sum) > 1e-30)) sum = 1e-30;
                    const double r = 1.0 / sum;
                    for (const auto& v : d.program->varyings) {
                        ShaderVM::Reg& reg = wk.vm.reg(v.fs_reg);
                        for (int c = 0; c < v.width; ++c) {
                            const int k = v.offset + c;
                            const double val = (pw0 * va[k] + pw1 * va[nvar + k] + pw2 * va[2 * nvar + k]) * r;
                            reg.v[c][p] = float(val);
                        }
                    }
                    if (fs.frag_coord_reg >= 0) {
                        ShaderVM::Reg& reg = wk.vm.reg(fs.frag_coord_reg);
                        reg.v[0][p] = float(px) + 0.5f;
                        reg.v[1][p] = float(py) + 0.5f;
                        reg.v[2][p] = float(b0 * t.z[0] + b1 * t.z[1] + b2 * t.z[2]);
                        reg.v[3][p] = float(sum);
                    }
                }
                const unsigned alive = wk.vm.run(0xF, true);
                wk.quads++;

                const ShaderVM::Reg& col = wk.vm.reg(fs.color_reg);
                for (int p = 0; p < 4; ++p) {
                    if (!(alive & (1U << p))) continue;
                    const int px = qx + (p & 1), py = qy + (p >> 1);
                    const vec4 src(col.v[0][p], col.v[1][p], col.v[2][p], col.v[3][p]);
                    for (int s = 0; s < S; ++s) {
                        if (!(cover & (1U << (p * 4 + s)))) continue;
                        float& dz = rt.depth(px, py, s);
                        if (d.state.depth_test) {
                            if (!depth_pass(d.state.depth_func, sz[p * 4 + s], dz)) continue;
                            if (d.state.depth_write) dz = sz[p * 4 + s];
                        }
                        blend(d.state.blend, rt.color(px, py, s), src);
                        wk.samples++;
                    }
                }
            }
        }
    }
}

}  // namespace gw
