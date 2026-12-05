// Rasterization truths: fill rule, watertightness, MSAA coverage, thread and
// tile-size invariance.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "fixture.h"
#include "png.h"
#include "pipeline_internal.h"
#include "scenes.h"
#include "test.h"

using namespace gw;

namespace {

// Covered pixel set of a 1x render as a string grid ('#' covered).
std::string grid(const RenderTarget& rt) {
    std::string s;
    for (int y = 0; y < rt.height(); ++y) {
        for (int x = 0; x < rt.width(); ++x) s += rt.color(x, y, 0).x > 0.5f ? '#' : '.';
        s += '\n';
    }
    return s;
}

std::vector<vec2> rect(float x0, float y0, float x1, float y1, bool other_diagonal) {
    if (other_diagonal) return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y0}, {x1, y1}, {x0, y1}};
    return {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y0}, {x1, y1}, {x0, y1}};
}

}  // namespace

TEST(fill_rule_rectangle_on_pixel_centres) {
    // Edges at x = 1.5 / 3.5 and y = 1.5 / 3.5 pass exactly through pixel
    // centres. Top-left rule: the left and top edges own them, so exactly
    // pixels x in {1, 2}, y in {1, 2} are covered, once each.
    const std::string expect = "........\n.##.....\n.##.....\n........\n";
    for (bool diag : {false, true}) {
        RenderTarget rt = render_coverage(rect(1.5f, 1.5f, 3.5f, 3.5f, diag), 8, 4, 1);
        CHECK_MSG(grid(rt) == expect, "diag=%d got\n%s", int(diag), grid(rt).c_str());
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 8; ++x) CHECK(rt.color(x, y, 0).x <= 1.0f);
    }
}

TEST(fill_rule_single_edges) {
    // A horizontal top edge through the centres of row 1 includes the row ...
    RenderTarget top = render_coverage({{0.0f, 1.5f}, {8.0f, 1.5f}, {4.0f, 4.0f}}, 8, 4, 1);
    CHECK(top.color(4, 1, 0).x == 1.0f);
    // ... a horizontal bottom edge through row 2 excludes it.
    RenderTarget bottom = render_coverage({{4.0f, 0.0f}, {8.0f, 2.5f}, {0.0f, 2.5f}}, 8, 4, 1);
    CHECK(bottom.color(4, 2, 0).x == 0.0f);
    CHECK(bottom.color(4, 1, 0).x == 1.0f);
    // A vertical left edge through column 2 includes it; a right edge excludes it.
    RenderTarget left = render_coverage({{2.5f, 0.0f}, {8.0f, 2.0f}, {2.5f, 4.0f}}, 8, 4, 1);
    CHECK(left.color(2, 2, 0).x == 1.0f);
    RenderTarget right = render_coverage({{2.5f, 0.0f}, {2.5f, 4.0f}, {0.0f, 2.0f}}, 8, 4, 1);
    CHECK(right.color(2, 2, 0).x == 0.0f);
    // Winding must not matter (culling is off): reversed order gives the same set.
    RenderTarget left_rev = render_coverage({{2.5f, 4.0f}, {8.0f, 2.0f}, {2.5f, 0.0f}}, 8, 4, 1);
    CHECK(grid(left_rev) == grid(left));
}

namespace {

// Full-screen mesh of jittered quads, split along alternating diagonals.
// Jitter stays below 0.2 cells (plus <= 0.5 px snapping) so quads stay convex.
std::vector<vec2> jittered_grid(int w, int h, int cells, uint64_t seed) {
    std::vector<vec2> p(size_t((cells + 1) * (cells + 1)));
    Rng rng(seed);
    for (int j = 0; j <= cells; ++j)
        for (int i = 0; i <= cells; ++i) {
            float x = float(i) * float(w) / float(cells), y = float(j) * float(h) / float(cells);
            if (i > 0 && i < cells && j > 0 && j < cells) {
                const float jx = rng.uniform() - 0.5f;
                const float jy = rng.uniform() - 0.5f;
                // Every third vertex lands exactly on a pixel centre to force ties.
                if ((i + j) % 3 == 0) { x = std::floor(x) + 0.5f; y = std::floor(y) + 0.5f; }
                else { x += jx * float(w) / float(cells) * 0.4f; y += jy * float(h) / float(cells) * 0.4f; }
            }
            p[size_t(j * (cells + 1) + i)] = {x, y};
        }
    std::vector<vec2> tris;
    for (int j = 0; j < cells; ++j)
        for (int i = 0; i < cells; ++i) {
            const vec2 a = p[size_t(j * (cells + 1) + i)], b = p[size_t(j * (cells + 1) + i + 1)];
            const vec2 c = p[size_t((j + 1) * (cells + 1) + i)], d = p[size_t((j + 1) * (cells + 1) + i + 1)];
            if ((i + j) % 2) tris.insert(tris.end(), {a, b, d, a, d, c});
            else tris.insert(tris.end(), {a, b, c, b, d, c});
        }
    return tris;
}

int count_bad(const RenderTarget& rt, float expect) {
    int bad = 0;
    for (int y = 0; y < rt.height(); ++y)
        for (int x = 0; x < rt.width(); ++x)
            for (int s = 0; s < rt.samples(); ++s)
                if (rt.color(x, y, s).x != expect) ++bad;
    return bad;
}

}  // namespace

TEST(watertight_jittered_mesh_every_sample_once) {
    for (int samples : {1, 4})
        for (int threads : {1, 4}) {
            RenderTarget rt = render_coverage(jittered_grid(96, 64, 12, 7), 96, 64, samples, threads);
            const int bad = count_bad(rt, 1.0f);
            CHECK_MSG(bad == 0, "samples=%d threads=%d: %d samples not covered exactly once", samples, threads, bad);
        }
}

TEST(watertight_fan_through_sample_points) {
    // A fan around a pixel centre: all spokes start on a sample, and with 16
    // spokes many interior edges pass exactly through samples.
    const float cx = 32.5f, cy = 32.5f, r = 26.0f;
    const int n = 16;
    std::vector<vec2> ring, tris;
    for (int i = 0; i < n; ++i) {
        const double a = 2.0 * kPi * i / n;
        // Snap ring vertices to whole pixels so the boundary is exact.
        ring.push_back({std::round(cx + float(r * cos_d(a))), std::round(cy + float(r * sin_d(a)))});
    }
    for (int i = 0; i < n; ++i) tris.insert(tris.end(), {{cx, cy}, ring[size_t(i)], ring[size_t((i + 1) % n)]});
    for (int samples : {1, 4}) {
        RenderTarget rt = render_coverage(tris, 64, 64, samples, 4);
        const SamplePattern& sp = sample_pattern(samples);
        int bad = 0;
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x)
                for (int s = 0; s < samples; ++s) {
                    const double px = x + sp.x[s] / 256.0, py = y + sp.y[s] / 256.0;
                    // Independent inside test against the polygon outline only.
                    double mind = 1e9;
                    bool inside = true;
                    for (int i = 0; i < n; ++i) {
                        const vec2 a = ring[size_t(i)], b = ring[size_t((i + 1) % n)];
                        const double ex = b.x - a.x, ey = b.y - a.y;
                        const double d = (ex * (py - a.y) - ey * (px - a.x)) / std::sqrt(ex * ex + ey * ey);
                        mind = std::min(mind, std::fabs(d));
                        if (d < 0) inside = false;
                    }
                    if (mind < 1e-6) continue;  // exactly on the outline: owned by the fill rule
                    const float want = inside ? 1.0f : 0.0f;
                    if (rt.color(x, y, s).x != want) ++bad;
                }
        CHECK_MSG(bad == 0, "samples=%d: %d samples wrong", samples, bad);
    }
}

TEST(tile_size_and_thread_count_do_not_change_pixels) {
    const std::vector<vec2> mesh = jittered_grid(100, 70, 9, 3);  // odd size: partial tiles
    RenderTarget ref = render_coverage(mesh, 100, 70, 4, 1, 32);
    for (int tile : {8, 16, 64})
        for (int threads : {1, 3, 4}) {
            RenderTarget rt = render_coverage(mesh, 100, 70, 4, threads, tile);
            CHECK_MSG(count_bad(rt, 1.0f) == 0 && count_bad(ref, 1.0f) == 0, "tile=%d threads=%d", tile, threads);
        }
    // Full scenes: 1 thread vs 4 threads must be bit-identical.
    for (const char* scene : {"cube", "courtyard", "terrain"}) {
        RenderOptions o;
        o.width = 200;
        o.height = 120;
        o.threads = 1;
        const Image8 a = render_scene(scene, o).image;
        o.threads = 4;
        const Image8 b = render_scene(scene, o).image;
        CHECK_MSG(a.rgba == b.rgba, "%s differs between 1 and 4 threads", scene);
    }
}

TEST(msaa_resolve_matches_analytic_edge) {
    // A half-plane edge across a 64x64 target. Each resolved
    // pixel must equal (covered samples) / 4 where coverage is computed here
    // independently from the sample pattern, and its average error against the
    // exact area coverage must be small.
    const int W = 64, H = 64;
    // The line crosses x = 0 and x = W exactly at points of the 1/256 grid, so
    // the clipped and snapped edge is exactly this line. The triangle extends
    // past the left, right and bottom borders; only its top edge is visible.
    const double ax = 0, ay = 5200.0 / 256.0;   // 20.3125
    const double bx = W, by = 11261.0 / 256.0;  // 43.98828125
    const double d = by - ay;
    const std::vector<vec2> tri = {{float(-W), float(ay - d)}, {float(2 * W), float(by + d)}, {float(2 * W), float(H * 4)}};
    RenderTarget rt = render_coverage(tri, W, H, 4);
    const std::vector<vec4> res = rt.resolve();
    const SamplePattern& sp = sample_pattern(4);
    double err_area = 0;
    int wrong = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int cnt = 0;
            for (int s = 0; s < 4; ++s) {
                const double px = x + sp.x[s] / 256.0, py = y + sp.y[s] / 256.0;
                const double line = ay + (by - ay) * (px - ax) / (bx - ax);
                if (py > line) ++cnt;
            }
            const float v = res[size_t(y * W + x)].x;
            if (v != float(cnt) / 4.0f) ++wrong;
            // Exact area of the pixel below the line (integrate the clipped column).
            double area = 0;
            for (int k = 0; k < 64; ++k) {
                const double px = x + (k + 0.5) / 64.0;
                const double line = ay + (by - ay) * (px - ax) / (bx - ax);
                area += std::clamp(double(y + 1) - line, 0.0, 1.0) / 64.0;
            }
            err_area += std::fabs(v - area);
        }
    CHECK_MSG(wrong == 0, "%d pixels differ from the sample-exact coverage", wrong);
    const double mean = err_area / (W * H);
    CHECK_MSG(mean < 0.01, "mean |resolved - area| = %f", mean);
}

TEST(web_fixture_is_current) {
    // web/test/fixture.json feeds the TypeScript explainer's test; it must be
    // what the current rasterizer produces (regenerate: glazework fixture).
    std::vector<uint8_t> bytes;
    const std::string path = gwtest::source_dir() + "/web/test/fixture.json";
    CHECK_MSG(read_file(path, bytes), "cannot read %s", path.c_str());
    CHECK(std::string(bytes.begin(), bytes.end()) == coverage_fixture_json());
}
