#include "meshes.h"

#include <cmath>
#include <utility>

namespace gw {

MeshBuilder::MeshBuilder() {
    mesh_.stride = 8;
    mesh_.attributes = {{"a_pos", 0}, {"a_normal", 3}, {"a_uv", 6}};
}

void MeshBuilder::vertex(vec3 p, vec3 n, vec2 uv) {
    mesh_.vertices.insert(mesh_.vertices.end(), {p.x, p.y, p.z, n.x, n.y, n.z, uv.x, uv.y});
}

void MeshBuilder::tri(uint32_t a, uint32_t b, uint32_t c) {
    mesh_.indices.insert(mesh_.indices.end(), {a, b, c});
}

void MeshBuilder::quad(vec3 a, vec3 b, vec3 c, vec3 d, vec3 n, vec2 uv0, vec2 uv1) {
    const uint32_t i = next_index();
    vertex(a, n, {uv0.x, uv1.y});
    vertex(b, n, {uv1.x, uv1.y});
    vertex(c, n, {uv1.x, uv0.y});
    vertex(d, n, {uv0.x, uv0.y});
    tri(i, i + 1, i + 2);
    tri(i, i + 2, i + 3);
}

void MeshBuilder::box(vec3 c, vec3 s, float k) {
    const float hx = s.x * 0.5f, hy = s.y * 0.5f, hz = s.z * 0.5f;
    const float x0 = c.x - hx, x1 = c.x + hx, y0 = c.y - hy, y1 = c.y + hy, z0 = c.z - hz, z1 = c.z + hz;
    quad({x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, {0, 0, 1}, {0, 0}, {s.x * k, s.y * k});
    quad({x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, {0, 0, -1}, {0, 0}, {s.x * k, s.y * k});
    quad({x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {1, 0, 0}, {0, 0}, {s.z * k, s.y * k});
    quad({x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}, {-1, 0, 0}, {0, 0}, {s.z * k, s.y * k});
    quad({x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}, {0, 1, 0}, {0, 0}, {s.x * k, s.z * k});
    quad({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, {0, -1, 0}, {0, 0}, {s.x * k, s.z * k});
}

void MeshBuilder::cylinder(vec3 base, float r, float h, int seg, float k) {
    const uint32_t first = next_index();
    const float circ = 2.0f * float(kPi) * r;
    for (int i = 0; i <= seg; ++i) {
        const float a = 2.0f * float(kPi) * float(i) / float(seg);
        const float cx = cos(a), sz = sin(a);
        const vec3 n(cx, 0, sz);
        const float u = float(i) / float(seg) * circ * k;
        vertex({base.x + cx * r, base.y, base.z + sz * r}, n, {u, h * k});
        vertex({base.x + cx * r, base.y + h, base.z + sz * r}, n, {u, 0});
    }
    for (int i = 0; i < seg; ++i) {
        const uint32_t a = first + uint32_t(2 * i);
        // Outward-facing, counter-clockwise when seen from outside.
        tri(a, a + 1, a + 3);
        tri(a, a + 3, a + 2);
    }
}

// ------------------------------------------------------------------ noise --

namespace {
float lattice(int x, int y, uint32_t seed, int period) {
    x = ((x % period) + period) % period;
    y = ((y % period) + period) % period;
    return float(hash32(uint32_t(x) * 73856093U ^ uint32_t(y) * 19349663U ^ seed) & 0xFFFF) / 65535.0f;
}
float smooth(float t) { return t * t * (3.0f - 2.0f * t); }
vec4 rgb(float r, float g, float b) { return {r, g, b, 1.0f}; }
}  // namespace

float value_noise(float x, float y, uint32_t seed, int period) {
    const float fx = std::floor(x), fy = std::floor(y);
    const int ix = int(fx), iy = int(fy);
    const float tx = smooth(x - fx), ty = smooth(y - fy);
    const float a = lattice(ix, iy, seed, period), b = lattice(ix + 1, iy, seed, period);
    const float c = lattice(ix, iy + 1, seed, period), d = lattice(ix + 1, iy + 1, seed, period);
    return lerpf(lerpf(a, b, tx), lerpf(c, d, tx), ty);
}

float fbm(float x, float y, uint32_t seed, int octaves, int period) {
    float sum = 0, amp = 0.5f, norm = 0;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * value_noise(x, y, seed + uint32_t(o) * 1013U, period);
        norm += amp;
        x *= 2.0f;
        y *= 2.0f;
        period *= 2;
        amp *= 0.5f;
    }
    return sum / norm;
}

// --------------------------------------------------------------- textures --

namespace {
template <class F>
Texture make_texture(int w, int h, F f) {
    std::vector<vec4> px(size_t(w) * size_t(h));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) px[size_t(y) * size_t(w) + size_t(x)] = f(x, y);
    Texture t(w, h, std::move(px));
    t.generate_mips();
    return t;
}
}  // namespace

Texture make_tile_texture(int size) {
    const int tiles = 4, cell = size / tiles;
    return make_texture(size, size, [&](int x, int y) {
        const int cx = x / cell, cy = y / cell;
        const int lx = x % cell, ly = y % cell;
        const int grout = cell / 16 + 1;
        if (lx < grout || ly < grout) return rgb(0.82f, 0.80f, 0.74f);
        const uint32_t hsh = hash32(uint32_t(cx * 7 + cy * 131));
        const float tone = float(hsh & 255) / 255.0f;
        // Glaze pools darker towards the tile centre.
        const float u = (float(lx) / float(cell) - 0.5f), v = (float(ly) / float(cell) - 0.5f);
        const float pool = 1.0f - 0.35f * (1.0f - 4.0f * (u * u + v * v));
        const float n = fbm(float(x) / 8.0f, float(y) / 8.0f, 7, 3, size / 8);
        const float k = pool * (0.85f + 0.3f * n);
        if ((hsh >> 8) % 5 == 0) return rgb(0.88f * k, 0.62f * k, 0.22f * k);  // ochre accent tile
        // Cobalt to turquoise.
        return rgb((0.15f + 0.1f * tone) * k, (0.35f + 0.35f * tone) * k, (0.80f - 0.1f * tone) * k);
    });
}

Texture make_marble_texture(int size) {
    return make_texture(size, size, [&](int x, int y) {
        const bool dark = ((x * 2 / size) + (y * 2 / size)) % 2 == 1;
        const float n = fbm(float(x) / 16.0f, float(y) / 16.0f, 3, 4, size / 16);
        const float vein = std::fabs(n - 0.5f) < 0.03f ? 0.75f : 1.0f;
        const float base = dark ? 0.32f : 0.86f;
        const float v = (base + 0.08f * (n - 0.5f)) * vein;
        return rgb(v, v * 0.97f, v * 0.92f);
    });
}

Texture make_brick_texture(int size) {
    const int bh = size / 8, bw = size / 4;
    return make_texture(size, size, [&](int x, int y) {
        const int row = y / bh;
        const int xs = x + (row % 2) * bw / 2;
        const int col = xs / bw;
        if (y % bh < 2 || xs % bw < 2) return rgb(0.55f, 0.52f, 0.47f);
        const float tone = float(hash32(uint32_t(row * 977 + col * 31)) & 255) / 255.0f;
        const float n = value_noise(float(x) / 4.0f, float(y) / 4.0f, 11, size / 4);
        return rgb(0.62f + 0.12f * tone + 0.06f * n, 0.36f + 0.08f * tone, 0.26f + 0.05f * n);
    });
}

Texture make_stone_texture(int size) {
    return make_texture(size, size, [&](int x, int y) {
        const float n = fbm(float(x) / 8.0f, float(y) / 8.0f, 5, 4, size / 8);
        const float v = 0.72f + 0.2f * n;
        return rgb(v, v * 0.95f, v * 0.86f);
    });
}

Texture make_banner_texture(int w, int h) {
    Texture t = make_texture(w, h, [&](int x, int y) {
        const float u = (float(x) + 0.5f) / float(w), v = (float(y) + 0.5f) / float(h);
        // Swallow-tail cut-out at the bottom.
        const float notch = 0.85f + 0.15f * std::fabs(u - 0.5f) * 2.0f;
        if (v > notch) return vec4(0, 0, 0, 0);
        const bool stripe = std::fabs(u - 0.5f) < 0.08f || (v > 0.08f && v < 0.13f);
        if (stripe) return vec4(0.85f, 0.68f, 0.22f, 1.0f);
        return vec4(0.55f, 0.08f, 0.10f, 1.0f);
    });
    t.wrap = Wrap::Clamp;
    return t;
}

Texture make_grass_texture(int size) {
    return make_texture(size, size, [&](int x, int y) {
        const float n = fbm(float(x) / 4.0f, float(y) / 4.0f, 21, 4, size / 4);
        return rgb(0.8f + 0.4f * n, 0.8f + 0.4f * n, 0.8f + 0.4f * n);
    });
}

Texture make_heightmap(int size) {
    std::vector<vec4> px(size_t(size) * size_t(size));
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            float h = fbm(float(x) / 32.0f, float(y) / 32.0f, 1234, 6, size / 32);
            const float t = clampf((h - 0.3f) / 0.48f, 0.0f, 1.0f);
            h = t * t;  // flat valleys (later flooded), sharper peaks
            px[size_t(y) * size_t(size) + size_t(x)] = {h, h, h, 1.0f};
        }
    Texture t(size, size, std::move(px));
    t.generate_mips();
    t.filter = Filter::Bilinear;
    t.wrap = Wrap::Clamp;
    return t;
}

}  // namespace gw
