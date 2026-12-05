// Glaze shading language: a small GLSL-like language compiled to a register
// bytecode. Every register holds a vec4 for each of 4 lanes (SoA layout), so
// one interpreter step processes 4 vertices or one 2x2 fragment quad.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace gw {

class Texture;

enum class Stage { Vertex, Fragment };

enum class Type : uint8_t { Void, Float, Vec2, Vec3, Vec4, Mat4, Sampler, Bool };
int type_width(Type t);  // components (mat4 = 16, sampler = 0)
const char* type_name(Type t);

enum class Op : uint8_t {
    // dst[i] = a[sw_i] for i < n           (read swizzle)
    Swz,
    // dst[sw_i] = a[i] for i < n           (write mask / masked move)
    Wmask,
    Add, Sub, Mul, Div, Min, Max,           // n components, a op b
    Lt, Le, Gt, Ge, Eq, Ne,                 // n components, result 1.0 / 0.0
    And, Or, Not,                           // booleans as 1.0 / 0.0
    Neg, Abs, Floor, Fract, Sqrt, Rsq, Exp2, Log2, Sin, Cos,
    Dot,                                    // dst.x = sum_{i<n} a[i]*b[i]
    Cross,                                  // dst.xyz = cross(a.xyz, b.xyz)
    Mix,                                    // dst = a + (b - a) * c
    Sel,                                    // dst = c.x != 0 ? a : b
    MatVec,                                 // dst.xyzw = mat(a..a+3) * b
    Tex,                                    // dst = texture(unit imm, a.xy), LOD from quad
    TexLod,                                 // dst = texture(unit imm, a.xy, lod b.x)
    Ddx, Ddy,                               // screen-space derivatives across the quad
    If,                                     // push mask; mask &= a.x; if none: jump imm
    Else,                                   // mask = parent & !cond; if none: jump imm
    EndIf,                                  // pop
    LoopBegin,                              // push mask
    LoopTest,                               // mask &= a.x; if none: jump imm (to LoopExit)
    LoopEnd,                                // jump imm (back to the condition)
    LoopExit,                               // pop
    Discard,                                // active lanes stop writing output (demote)
};
const char* op_name(Op op);

struct Instr {
    Op op;
    uint8_t n = 4;       // component count
    uint8_t sw = 0xE4;   // swizzle: 4 x 2-bit indices, identity = 0b11100100
    uint16_t dst = 0, a = 0, b = 0, c = 0;
    int32_t imm = 0;
};

struct Binding {
    std::string name;
    Type type;
    uint16_t reg;   // first register
    int unit = -1;  // sampler unit for sampler uniforms
};

struct Program {
    Stage stage = Stage::Vertex;
    std::vector<Instr> code;
    uint16_t num_regs = 0;
    std::vector<std::pair<uint16_t, float>> constants;  // (reg, value) splatted to .xyzw
    std::vector<Binding> uniforms;
    std::vector<Binding> inputs;   // attributes (VS) or varyings (FS)
    std::vector<Binding> outputs;  // varyings (VS) or colour (FS)
    int position_reg = -1;         // VS: gl_Position
    int frag_coord_reg = -1;       // FS: gl_FragCoord (or -1 if unused)
    int color_reg = -1;            // FS: first vec4 output
    bool uses_discard = false;
    int num_samplers = 0;

    std::string disassemble() const;
};

struct CompileResult {
    bool ok = false;
    std::string error;  // "line:col: message"
    Program program;
};

CompileResult compile_shader(const std::string& source, Stage stage);

// Interpreter. One VM per thread; registers persist between runs, so
// constants and uniforms are loaded once per draw by bind().
class ShaderVM {
public:
    static constexpr int kLanes = 4;
    struct Reg {
        float v[4][kLanes];  // [component][lane]
    };

    void bind(const Program* prog, const std::vector<float>& uniform_data,
              const Texture* const* samplers);
    // Runs the program for the lanes in `mask` and returns the lanes still alive
    // (lanes that did not discard). quad: lanes are a 2x2 pixel quad. Inputs
    // (and gl_FragCoord) must be set before; every other non-uniform,
    // non-constant register starts at 0 in the lanes of `mask`.
    uint8_t run(uint8_t mask, bool quad);
    Reg& reg(int r) { return regs_[size_t(r)]; }
    const Reg& reg(int r) const { return regs_[size_t(r)]; }
    bool error() const { return error_; }

private:
    const Program* prog_ = nullptr;
    const Texture* const* samplers_ = nullptr;
    std::vector<Reg> regs_;
    // Outputs, locals and temporaries: zeroed in the active lanes at the start
    // of every run, so nothing leaks from the previous quad or vertex batch.
    std::vector<uint16_t> scratch_regs_;
    bool error_ = false;
};

// Uniform data block layout: each uniform occupies type_width floats in
// declaration order (samplers take no space). Offsets are computed from the
// program so the host can fill a flat vector.
struct UniformLayout {
    std::vector<std::pair<std::string, int>> offsets;  // name -> float offset
    int size = 0;
    explicit UniformLayout(const Program& p);
    int offset(const std::string& name) const;
};

}  // namespace gw
