// Homogeneous clipping (Sutherland-Hodgman against the six frustum planes),
// perspective divide, viewport transform, snapping to 8 sub-pixel bits,
// back-face culling and edge-function setup with the top-left fill rule.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <utility>

#include "pipeline_internal.h"

namespace gw {
namespace {

constexpr int kMaxPoly = 9;  // a triangle clipped by 6 planes has at most 9 vertices
constexpr int kVertFloats = 4 + kMaxVaryings;

enum Plane { kLeft, kRight, kBottom, kTop, kNear, kFar };

struct Poly {
    int n = 0;
    float v[kMaxPoly + 1][kVertFloats];
};

inline float plane_dist(const float* p, int plane) {
    const float x = p[0], y = p[1], z = p[2], w = p[3];
    switch (plane) {
        case kLeft: return w + x;
        case kRight: return w - x;
        case kBottom: return w + y;
        case kTop: return w - y;
        case kNear: return w + z;
        default: return w - z;
    }
}

inline unsigned outcode(const float* p) {
    unsigned c = 0;
    for (int pl = 0; pl < 6; ++pl)
        if (plane_dist(p, pl) < 0.0f) c |= 1U << pl;
    return c;
}

// Clip `in` against one plane. The intersection on an edge is always computed
// from the inside vertex towards the outside vertex, so two triangles sharing
// an edge produce bit-identical new vertices and stay watertight.
void clip_plane(const Poly& in, Poly& out, int plane, int nf) {
    out.n = 0;
    for (int i = 0; i < in.n; ++i) {
        const float* a = in.v[i];
        const float* b = in.v[(i + 1) % in.n];
        const float da = plane_dist(a, plane), db = plane_dist(b, plane);
        const bool ina = da >= 0.0f, inb = db >= 0.0f;
        if (ina) std::memcpy(out.v[out.n++], a, sizeof(float) * size_t(nf));
        if (ina != inb) {
            const float* from = ina ? a : b;
            const float* to = ina ? b : a;
            const float df = ina ? da : db, dt = ina ? db : da;
            const float t = df / (df - dt);
            float* o = out.v[out.n++];
            for (int k = 0; k < nf; ++k) o[k] = from[k] + (to[k] - from[k]) * t;
        }
        if (out.n > kMaxPoly) { out.n = 0; return; }  // cannot happen for convex input
    }
}

void setup_triangle(const float* a, const float* b, const float* c, SetupContext& ctx) {
    const float* src[3] = {a, b, c};
    ScreenTri t{};
    for (int i = 0; i < 3; ++i) {
        const float w = src[i][3];
        if (!(w > 0.0f)) return;  // degenerate after clipping (w == 0 on the eye plane)
        const float iw = 1.0f / w;
        const float nx = src[i][0] * iw, ny = src[i][1] * iw, nz = src[i][2] * iw;
        const float sx = (nx * 0.5f + 0.5f) * float(ctx.width);
        const float sy = (0.5f - ny * 0.5f) * float(ctx.height);
        // After clipping sx, sy lie in (or a rounding error outside) the
        // viewport. NaN or huge values (a denormal w) would make the int
        // conversion below undefined, so such triangles are dropped.
        if (!(std::fabs(sx) < 1e8f && std::fabs(sy) < 1e8f && std::fabs(nz) < 1e8f)) {
            ctx.stats->triangles_culled++;
            return;
        }
        t.x[i] = int32_t(std::floor(sx * float(kSubpixel) + 0.5f));
        t.y[i] = int32_t(std::floor(sy * float(kSubpixel) + 0.5f));
        t.z[i] = clampf(nz * 0.5f + 0.5f, 0.0f, 1.0f);
        t.invw[i] = iw;
    }
    int64_t area = int64_t(t.x[1] - t.x[0]) * (t.y[2] - t.y[0]) - int64_t(t.y[1] - t.y[0]) * (t.x[2] - t.x[0]);
    if (area == 0) { ctx.stats->triangles_culled++; return; }
    // In y-down window space a counter-clockwise (front-facing) NDC triangle has area < 0.
    const bool front = area < 0;
    if ((ctx.cull == CullMode::Back && !front) || (ctx.cull == CullMode::Front && front)) {
        ctx.stats->triangles_culled++;
        return;
    }
    int order[3] = {0, 1, 2};
    if (area < 0) {
        std::swap(t.x[1], t.x[2]);
        std::swap(t.y[1], t.y[2]);
        std::swap(t.z[1], t.z[2]);
        std::swap(t.invw[1], t.invw[2]);
        std::swap(order[1], order[2]);
        area = -area;
    }
    t.area = area;
    for (int e = 0; e < 3; ++e) {
        const int n = (e + 1) % 3;
        t.dx[e] = int64_t(t.x[n]) - t.x[e];
        t.dy[e] = int64_t(t.y[n]) - t.y[e];
        // Top-left rule for clockwise (positive-area, y-down) triangles: a top
        // edge is horizontal and runs right, a left edge runs upwards.
        const bool top_left = (t.dy[e] < 0) || (t.dy[e] == 0 && t.dx[e] > 0);
        t.bias[e] = top_left ? 0 : -1;
    }
    const int32_t minx = std::min({t.x[0], t.x[1], t.x[2]}), maxx = std::max({t.x[0], t.x[1], t.x[2]});
    const int32_t miny = std::min({t.y[0], t.y[1], t.y[2]}), maxy = std::max({t.y[0], t.y[1], t.y[2]});
    t.minx = std::max(0, minx >> kSubpixelBits);
    t.miny = std::max(0, miny >> kSubpixelBits);
    t.maxx = std::min(ctx.width - 1, maxx >> kSubpixelBits);
    t.maxy = std::min(ctx.height - 1, maxy >> kSubpixelBits);
    if (t.minx > t.maxx || t.miny > t.maxy) { ctx.stats->triangles_culled++; return; }
    t.draw = ctx.draw;
    t.var_offset = uint32_t(ctx.pool->size());
    for (int i = 0; i < 3; ++i) ctx.pool->insert(ctx.pool->end(), src[order[i]] + 4, src[order[i]] + 4 + ctx.nvar);
    ctx.out->push_back(t);
    ctx.stats->triangles_setup++;
}

}  // namespace

void clip_and_setup(const float* v0, const float* v1, const float* v2, SetupContext& ctx) {
    const int nf = 4 + ctx.nvar;
    // A NaN position passes every plane test (comparisons are false) and an
    // infinite one turns into NaN when clipped (inf * 0), so a triangle with
    // any non-finite position is dropped.
    for (const float* v : {v0, v1, v2})
        for (int k = 0; k < 4; ++k)
            if (!std::isfinite(v[k])) { ctx.stats->triangles_culled++; return; }
    const unsigned c0 = outcode(v0), c1 = outcode(v1), c2 = outcode(v2);
    if (c0 & c1 & c2) { ctx.stats->triangles_culled++; return; }  // all outside one plane
    if ((c0 | c1 | c2) == 0) { setup_triangle(v0, v1, v2, ctx); return; }

    ctx.stats->triangles_clipped++;
    Poly bufs[2];
    Poly* cur = &bufs[0];
    Poly* nxt = &bufs[1];
    cur->n = 3;
    std::memcpy(cur->v[0], v0, sizeof(float) * size_t(nf));
    std::memcpy(cur->v[1], v1, sizeof(float) * size_t(nf));
    std::memcpy(cur->v[2], v2, sizeof(float) * size_t(nf));
    static const int kPlanes[6] = {kNear, kFar, kLeft, kRight, kBottom, kTop};
    const unsigned any = c0 | c1 | c2;
    for (int plane : kPlanes) {
        if (!(any & (1U << plane))) continue;
        clip_plane(*cur, *nxt, plane, nf);
        std::swap(cur, nxt);
        if (cur->n < 3) return;
    }
    for (int i = 1; i + 1 < cur->n; ++i) setup_triangle(cur->v[0], cur->v[i], cur->v[i + 1], ctx);
}

}  // namespace gw
