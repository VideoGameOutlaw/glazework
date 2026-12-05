// Procedural geometry and textures for the built-in scenes.
#pragma once

#include <utility>

#include "pipeline.h"

namespace gw {

// Builds meshes with the layout a_pos (3), a_normal (3), a_uv (2).
class MeshBuilder {
public:
    MeshBuilder();
    void vertex(vec3 p, vec3 n, vec2 uv);
    void tri(uint32_t a, uint32_t b, uint32_t c);
    uint32_t next_index() const { return uint32_t(mesh_.vertex_count()); }
    // Counter-clockwise quad (as seen from the side the normal points to).
    void quad(vec3 a, vec3 b, vec3 c, vec3 d, vec3 n, vec2 uv0, vec2 uv1);
    // Axis-aligned box; uv_density = texture repeats per world unit.
    void box(vec3 center, vec3 size, float uv_density);
    void cylinder(vec3 base, float radius, float height, int segments, float uv_density);
    Mesh build() { return std::move(mesh_); }

private:
    Mesh mesh_;
};

// Fractal value noise in [0, 1], integer-hash lattice, wraps every `period` cells.
float value_noise(float x, float y, uint32_t seed, int period);
float fbm(float x, float y, uint32_t seed, int octaves, int period);

Texture make_tile_texture(int size);     // glazed ceramic tiles
Texture make_marble_texture(int size);   // checkered marble floor
Texture make_brick_texture(int size);    // staggered bricks
Texture make_stone_texture(int size);    // speckled stone
Texture make_banner_texture(int w, int h);  // cloth with alpha cut-out
Texture make_grass_texture(int size);    // terrain detail
Texture make_heightmap(int size);        // terrain height in .r

}  // namespace gw
