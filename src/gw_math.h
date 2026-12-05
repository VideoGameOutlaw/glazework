// Small vector/matrix library plus libm-free transcendental functions.
//
// sin/cos/exp2/log2 are implemented with plain IEEE + - * / so rendered
// images do not depend on the platform's libm. sqrt is IEEE correctly rounded
// everywhere and floor/ldexp/frexp are exact, so those come from <cmath>.
#pragma once

#include <cmath>
#include <cstdint>

namespace gw {

constexpr double kPi = 3.14159265358979323846;

// sin(x) for |x| <= pi/2, Taylor series to x^15 in double precision.
inline double sin_core(double x) {
    const double x2 = x * x;
    double term = x, sum = x;
    for (int k = 1; k <= 7; ++k) {
        term = -term * x2 / double((2 * k) * (2 * k + 1));
        sum += term;
    }
    return sum;
}

inline double sin_d(double x) {
    const double two_pi = 2.0 * kPi;
    double k = std::floor(x / two_pi + 0.5);
    double r = x - k * two_pi;  // r in [-pi, pi]
    if (r > kPi / 2) r = kPi - r;
    else if (r < -kPi / 2) r = -kPi - r;
    return sin_core(r);
}
inline double cos_d(double x) { return sin_d(x + kPi / 2); }
inline float sin(float x) { return float(sin_d(x)); }
inline float cos(float x) { return float(cos_d(x)); }
inline float tan(float x) { return float(sin_d(x) / cos_d(x)); }

// 2^x: integer part via ldexp (exact), fraction via a Taylor series of e^(f ln2).
inline double exp2_d(double x) {
    if (x != x) return x;  // NaN: int(floor(NaN)) below would be undefined
    if (x > 126.0) x = 126.0;
    if (x < -126.0) return 0.0;
    double i = std::floor(x);
    double f = (x - i) * 0.69314718055994530942;
    double term = 1.0, sum = 1.0;
    for (int k = 1; k <= 14; ++k) {
        term = term * f / double(k);
        sum += term;
    }
    return std::ldexp(sum, int(i));
}

// log2(x) via frexp and the atanh series; exact for powers of two.
inline double log2_d(double x) {
    if (!(x > 0.0)) return x != x ? x : -1e30;  // NaN stays NaN
    if (x - x != 0.0) return x;                  // +inf (frexp's exponent is unspecified)
    int e = 0;
    double m = std::frexp(x, &e);  // m in [0.5, 1)
    if (m < 0.70710678118654752440) { m *= 2.0; e -= 1; }
    const double s = (m - 1.0) / (m + 1.0);
    const double s2 = s * s;
    double term = s, sum = 0.0;
    for (int k = 0; k < 10; ++k) {
        sum += term / double(2 * k + 1);
        term *= s2;
    }
    return double(e) + 2.0 * sum * 1.44269504088896340736;
}
inline float exp2(float x) { return float(exp2_d(x)); }
inline float log2(float x) { return float(log2_d(x)); }
inline float exp(float x) { return float(exp2_d(double(x) * 1.44269504088896340736)); }
inline float pow(float a, float b) { return a <= 0.0f ? 0.0f : float(exp2_d(log2_d(a) * b)); }

inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

struct vec2 {
    float x = 0, y = 0;
    vec2() = default;
    constexpr vec2(float x_, float y_) : x(x_), y(y_) {}
};
struct vec3 {
    float x = 0, y = 0, z = 0;
    vec3() = default;
    constexpr vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    vec3 operator+(vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    vec3 operator-(vec3 o) const { return {x - o.x, y - o.y, z - o.z}; }
    vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};
struct vec4 {
    float x = 0, y = 0, z = 0, w = 0;
    vec4() = default;
    constexpr vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    // A switch instead of (&x)[i]: indexing past a single member is undefined.
    float& operator[](int i) { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
    float operator[](int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
    vec4 operator+(vec4 o) const { return {x + o.x, y + o.y, z + o.z, w + o.w}; }
    vec4 operator-(vec4 o) const { return {x - o.x, y - o.y, z - o.z, w - o.w}; }
    vec4 operator*(float s) const { return {x * s, y * s, z * s, w * s}; }
};

inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline vec3 cross(vec3 a, vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(vec3 a) { return std::sqrt(dot(a, a)); }
inline vec3 normalize(vec3 a) {
    float l = length(a);
    return l > 0 ? a * (1.0f / l) : a;
}
inline vec4 lerp4(vec4 a, vec4 b, float t) { return a + (b - a) * t; }

// Column-major 4x4 matrix: m[col * 4 + row], matching the shader layout.
struct mat4 {
    float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float& at(int row, int col) { return m[col * 4 + row]; }
    float at(int row, int col) const { return m[col * 4 + row]; }
    static mat4 identity() { return mat4{}; }
    mat4 operator*(const mat4& o) const {
        mat4 r;
        for (int c = 0; c < 4; ++c)
            for (int rr = 0; rr < 4; ++rr) {
                float s = 0;
                for (int k = 0; k < 4; ++k) s += at(rr, k) * o.at(k, c);
                r.at(rr, c) = s;
            }
        return r;
    }
    vec4 operator*(vec4 v) const {
        vec4 r;
        for (int rr = 0; rr < 4; ++rr)
            r[rr] = at(rr, 0) * v.x + at(rr, 1) * v.y + at(rr, 2) * v.z + at(rr, 3) * v.w;
        return r;
    }
};

inline mat4 rotate_y(float a) {
    mat4 r;
    float c = cos(a), s = sin(a);
    r.at(0, 0) = c; r.at(0, 2) = s; r.at(2, 0) = -s; r.at(2, 2) = c;
    return r;
}
inline mat4 rotate_x(float a) {
    mat4 r;
    float c = cos(a), s = sin(a);
    r.at(1, 1) = c; r.at(1, 2) = -s; r.at(2, 1) = s; r.at(2, 2) = c;
    return r;
}
// OpenGL-style projection: clip z in [-w, w], camera looks down -z.
inline mat4 perspective(float fovy, float aspect, float znear, float zfar) {
    mat4 r;
    float f = 1.0f / tan(fovy * 0.5f);
    r.at(0, 0) = f / aspect;
    r.at(1, 1) = f;
    r.at(2, 2) = (zfar + znear) / (znear - zfar);
    r.at(2, 3) = 2.0f * zfar * znear / (znear - zfar);
    r.at(3, 2) = -1.0f;
    r.at(3, 3) = 0.0f;
    return r;
}
inline mat4 look_at(vec3 eye, vec3 target, vec3 up) {
    vec3 f = normalize(target - eye);
    vec3 s = normalize(cross(f, up));
    vec3 u = cross(s, f);
    mat4 r;
    r.at(0, 0) = s.x; r.at(0, 1) = s.y; r.at(0, 2) = s.z;
    r.at(1, 0) = u.x; r.at(1, 1) = u.y; r.at(1, 2) = u.z;
    r.at(2, 0) = -f.x; r.at(2, 1) = -f.y; r.at(2, 2) = -f.z;
    r.at(0, 3) = -dot(s, eye);
    r.at(1, 3) = -dot(u, eye);
    r.at(2, 3) = dot(f, eye);
    return r;
}

// Deterministic 32-bit hash and LCG for procedural content.
inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1) {}
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(s >> 33);
    }
    float uniform() { return float(next() & 0xFFFFFF) / float(0x1000000); }
};

}  // namespace gw
