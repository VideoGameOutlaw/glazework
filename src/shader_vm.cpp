// Bytecode interpreter. Registers are [component][lane] so every arithmetic op
// is a plain nested loop over n components x 4 lanes that compilers vectorise.
// Divergent control flow is handled with an execution mask stack, as on a GPU.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gw_math.h"
#include "shader.h"
#include "texture.h"

namespace gw {

const char* op_name(Op op) {
    static const char* names[] = {
        "swz", "wmask", "add", "sub", "mul", "div", "min", "max", "lt", "le", "gt", "ge", "eq", "ne",
        "and", "or", "not", "neg", "abs", "floor", "fract", "sqrt", "rsq", "exp2", "log2", "sin",
        "cos", "dot", "cross", "mix", "sel", "matvec", "tex", "texlod", "ddx", "ddy", "if", "else",
        "endif", "loop", "looptest", "loopend", "loopexit", "discard"};
    return names[int(op)];
}

std::string Program::disassemble() const {
    std::string out;
    char buf[160];
    auto regname = [&](int r) {
        for (const auto& [reg, val] : constants)
            if (reg == r) {
                std::snprintf(buf, sizeof buf, "#%g", double(val));
                return std::string(buf);
            }
        return "r" + std::to_string(r);
    };
    for (size_t i = 0; i < code.size(); ++i) {
        const Instr& in = code[i];
        std::string args;
        const char* comp = "xyzw";
        std::string sw;
        for (int k = 0; k < in.n; ++k) sw += comp[(in.sw >> (2 * k)) & 3];
        switch (in.op) {
            case Op::Swz: args = regname(in.dst) + ", " + regname(in.a) + "." + sw; break;
            case Op::Wmask: args = regname(in.dst) + "." + sw + ", " + regname(in.a); break;
            case Op::If: case Op::LoopTest:
                args = regname(in.a) + " -> " + std::to_string(in.imm); break;
            case Op::Else: case Op::LoopEnd: args = "-> " + std::to_string(in.imm); break;
            case Op::EndIf: case Op::LoopBegin: case Op::LoopExit: case Op::Discard: break;
            case Op::Tex: args = regname(in.dst) + ", unit" + std::to_string(in.imm) + ", " + regname(in.a); break;
            case Op::TexLod:
                args = regname(in.dst) + ", unit" + std::to_string(in.imm) + ", " + regname(in.a) + ", " + regname(in.b);
                break;
            default:
                args = regname(in.dst) + ", " + regname(in.a);
                if (in.op >= Op::Add && in.op <= Op::Or) args += ", " + regname(in.b);
                if (in.op == Op::Dot || in.op == Op::Cross || in.op == Op::MatVec) args += ", " + regname(in.b);
                if (in.op == Op::Mix || in.op == Op::Sel) args += ", " + regname(in.b) + ", " + regname(in.c);
        }
        std::snprintf(buf, sizeof buf, "%4zu  %-8s n=%d  ", i, op_name(in.op), in.n);
        out += buf + args + "\n";
    }
    return out;
}

UniformLayout::UniformLayout(const Program& p) {
    for (const Binding& b : p.uniforms) {
        if (b.type == Type::Sampler) continue;
        offsets.push_back({b.name, size});
        size += type_width(b.type);
    }
}

int UniformLayout::offset(const std::string& name) const {
    for (const auto& [n, o] : offsets)
        if (n == name) return o;
    return -1;
}

void ShaderVM::bind(const Program* prog, const std::vector<float>& uniform_data,
                    const Texture* const* samplers) {
    prog_ = prog;
    samplers_ = samplers;
    regs_.assign(prog->num_regs, Reg{});
    for (const auto& [r, v] : prog->constants)
        for (int c = 0; c < 4; ++c)
            for (int l = 0; l < kLanes; ++l) regs_[r].v[c][l] = v;
    size_t off = 0;
    for (const Binding& b : prog->uniforms) {
        if (b.type == Type::Sampler) continue;
        const int w = type_width(b.type);
        for (int k = 0; k < w; ++k) {
            const float v = off + size_t(k) < uniform_data.size() ? uniform_data[off + size_t(k)] : 0.0f;
            Reg& r = regs_[size_t(b.reg + k / 4)];
            for (int l = 0; l < kLanes; ++l) r.v[k % 4][l] = v;
        }
        off += size_t(w);
    }
    // Everything except uniforms, inputs, gl_FragCoord and constants is
    // scratch. Without the reset, an output written only in a divergent
    // branch, or a derivative taken in one, would read whatever the previous
    // quad left behind, which depends on tile size and thread scheduling.
    std::vector<char> keep(prog->num_regs, 0);
    for (const Binding& b : prog->uniforms)
        if (b.type != Type::Sampler)
            for (int k = 0; k < (b.type == Type::Mat4 ? 4 : 1); ++k) keep[size_t(b.reg + k)] = 1;
    for (const Binding& b : prog->inputs) keep[b.reg] = 1;
    if (prog->frag_coord_reg >= 0) keep[size_t(prog->frag_coord_reg)] = 1;
    for (const auto& c : prog->constants) keep[c.first] = 1;
    scratch_regs_.clear();
    for (size_t r = 0; r < keep.size(); ++r)
        if (!keep[r]) scratch_regs_.push_back(uint16_t(r));
}

uint8_t ShaderVM::run(uint8_t init_mask, bool quad) {
    constexpr int L = kLanes;
    const std::vector<Instr>& code = prog_->code;
    unsigned mask = init_mask & 0xF;
    unsigned alive = mask;
    struct Frame { unsigned parent, cond; };
    Frame stack[64];
    int sp = 0;
    int loop_counts[64];
    int lsp = 0;
    float t[4][L];

    for (uint16_t r : scratch_regs_) {
        Reg& d = regs_[r];
        if (mask == 0xF) {
            std::memset(d.v, 0, sizeof d.v);
        } else {
            for (int c = 0; c < 4; ++c)
                for (int l = 0; l < L; ++l)
                    if (mask & (1U << l)) d.v[c][l] = 0.0f;
        }
    }

    auto write = [&](uint16_t dst, int n) {
        Reg& d = regs_[dst];
        if (mask == 0xF) {
            std::memcpy(d.v, t, sizeof(float) * size_t(n) * L);
        } else {
            for (int c = 0; c < n; ++c)
                for (int l = 0; l < L; ++l)
                    if (mask & (1U << l)) d.v[c][l] = t[c][l];
        }
    };
    auto cond_mask = [&](uint16_t r) {
        unsigned m = 0;
        for (int l = 0; l < L; ++l)
            if (regs_[r].v[0][l] != 0.0f) m |= 1U << l;
        return m;
    };

#define GW_BINARY(EXPR)                                                     \
    {                                                                      \
        const Reg& A = regs_[in.a];                                        \
        const Reg& B = regs_[in.b];                                        \
        for (int c = 0; c < n; ++c)                                        \
            for (int l = 0; l < L; ++l) {                                  \
                const float a = A.v[c][l], b = B.v[c][l];                  \
                t[c][l] = (EXPR);                                          \
            }                                                              \
        write(in.dst, n);                                                  \
        break;                                                             \
    }
#define GW_UNARY(EXPR)                                                      \
    {                                                                      \
        const Reg& A = regs_[in.a];                                        \
        for (int c = 0; c < n; ++c)                                        \
            for (int l = 0; l < L; ++l) {                                  \
                const float a = A.v[c][l];                                 \
                t[c][l] = (EXPR);                                          \
            }                                                              \
        write(in.dst, n);                                                  \
        break;                                                             \
    }

    for (size_t pc = 0; pc < code.size(); ++pc) {
        const Instr& in = code[pc];
        const int n = in.n;
        switch (in.op) {
            case Op::Swz: {
                const Reg& A = regs_[in.a];
                for (int c = 0; c < n; ++c) {
                    const int s = (in.sw >> (2 * c)) & 3;
                    for (int l = 0; l < L; ++l) t[c][l] = A.v[s][l];
                }
                write(in.dst, n);
                break;
            }
            case Op::Wmask: {
                const Reg& A = regs_[in.a];
                float src[4][L];
                std::memcpy(src, A.v, sizeof src);
                Reg& d = regs_[in.dst];
                for (int c = 0; c < n; ++c) {
                    const int s = (in.sw >> (2 * c)) & 3;
                    for (int l = 0; l < L; ++l)
                        if (mask & (1U << l)) d.v[s][l] = src[c][l];
                }
                break;
            }
            case Op::Add: GW_BINARY(a + b)
            case Op::Sub: GW_BINARY(a - b)
            case Op::Mul: GW_BINARY(a * b)
            case Op::Div: GW_BINARY(a / b)
            case Op::Min: GW_BINARY(b < a ? b : a)
            case Op::Max: GW_BINARY(a < b ? b : a)
            case Op::Lt: GW_BINARY(a < b ? 1.0f : 0.0f)
            case Op::Le: GW_BINARY(a <= b ? 1.0f : 0.0f)
            case Op::Gt: GW_BINARY(a > b ? 1.0f : 0.0f)
            case Op::Ge: GW_BINARY(a >= b ? 1.0f : 0.0f)
            case Op::Eq: GW_BINARY(a == b ? 1.0f : 0.0f)
            case Op::Ne: GW_BINARY(a != b ? 1.0f : 0.0f)
            case Op::And: GW_BINARY((a != 0.0f && b != 0.0f) ? 1.0f : 0.0f)
            case Op::Or: GW_BINARY((a != 0.0f || b != 0.0f) ? 1.0f : 0.0f)
            case Op::Not: GW_UNARY(a == 0.0f ? 1.0f : 0.0f)
            case Op::Neg: GW_UNARY(-a)
            case Op::Abs: GW_UNARY(std::fabs(a))
            case Op::Floor: GW_UNARY(std::floor(a))
            case Op::Fract: GW_UNARY(a - std::floor(a))
            case Op::Sqrt: GW_UNARY(std::sqrt(a))
            case Op::Rsq: GW_UNARY(1.0f / std::sqrt(a))
            case Op::Exp2: GW_UNARY(gw::exp2(a))
            case Op::Log2: GW_UNARY(gw::log2(a))
            case Op::Sin: GW_UNARY(gw::sin(a))
            case Op::Cos: GW_UNARY(gw::cos(a))
            case Op::Dot: {
                const Reg& A = regs_[in.a];
                const Reg& B = regs_[in.b];
                for (int l = 0; l < L; ++l) {
                    float s = 0.0f;
                    for (int c = 0; c < n; ++c) s += A.v[c][l] * B.v[c][l];
                    t[0][l] = s;
                }
                write(in.dst, 1);
                break;
            }
            case Op::Cross: {
                const Reg& A = regs_[in.a];
                const Reg& B = regs_[in.b];
                for (int l = 0; l < L; ++l) {
                    t[0][l] = A.v[1][l] * B.v[2][l] - A.v[2][l] * B.v[1][l];
                    t[1][l] = A.v[2][l] * B.v[0][l] - A.v[0][l] * B.v[2][l];
                    t[2][l] = A.v[0][l] * B.v[1][l] - A.v[1][l] * B.v[0][l];
                }
                write(in.dst, 3);
                break;
            }
            case Op::Mix: {
                const Reg& A = regs_[in.a];
                const Reg& B = regs_[in.b];
                const Reg& C = regs_[in.c];
                for (int c = 0; c < n; ++c)
                    for (int l = 0; l < L; ++l) t[c][l] = A.v[c][l] + (B.v[c][l] - A.v[c][l]) * C.v[c][l];
                write(in.dst, n);
                break;
            }
            case Op::Sel: {
                const Reg& A = regs_[in.a];
                const Reg& B = regs_[in.b];
                const Reg& C = regs_[in.c];
                for (int c = 0; c < n; ++c)
                    for (int l = 0; l < L; ++l) t[c][l] = C.v[0][l] != 0.0f ? A.v[c][l] : B.v[c][l];
                write(in.dst, n);
                break;
            }
            case Op::MatVec: {
                const Reg& V = regs_[in.b];
                for (int r = 0; r < 4; ++r)
                    for (int l = 0; l < L; ++l) {
                        float s = 0.0f;
                        for (int k = 0; k < 4; ++k) s += regs_[size_t(in.a + k)].v[r][l] * V.v[k][l];
                        t[r][l] = s;
                    }
                write(in.dst, 4);
                break;
            }
            case Op::Tex:
            case Op::TexLod: {
                const Texture* tex = samplers_ ? samplers_[in.imm] : nullptr;
                const Reg& A = regs_[in.a];
                float lod[L] = {0, 0, 0, 0};
                if (in.op == Op::TexLod) {
                    for (int l = 0; l < L; ++l) lod[l] = regs_[in.b].v[0][l];
                } else if (quad && tex) {
                    // Coarse derivatives: one LOD for the whole 2x2 quad.
                    const float dudx = A.v[0][1] - A.v[0][0], dvdx = A.v[1][1] - A.v[1][0];
                    const float dudy = A.v[0][2] - A.v[0][0], dvdy = A.v[1][2] - A.v[1][0];
                    const float q = compute_lod(tex->width(), tex->height(), dudx, dvdx, dudy, dvdy);
                    for (int l = 0; l < L; ++l) lod[l] = q;
                }
                for (int l = 0; l < L; ++l) {
                    vec4 s = {1, 0, 1, 1};
                    if (tex && (mask & (1U << l))) s = tex->sample(A.v[0][l], A.v[1][l], lod[l]);
                    for (int c = 0; c < 4; ++c) t[c][l] = s[c];
                }
                write(in.dst, 4);
                break;
            }
            case Op::Ddx:
            case Op::Ddy: {
                const Reg& A = regs_[in.a];
                for (int c = 0; c < n; ++c)
                    for (int l = 0; l < L; ++l) {
                        if (!quad) { t[c][l] = 0.0f; continue; }
                        // Fine derivatives: per row for x, per column for y.
                        if (in.op == Op::Ddx) {
                            const int row = l & 2;
                            t[c][l] = A.v[c][row + 1] - A.v[c][row];
                        } else {
                            const int col = l & 1;
                            t[c][l] = A.v[c][col + 2] - A.v[c][col];
                        }
                    }
                write(in.dst, n);
                break;
            }
            case Op::If: {
                if (sp >= 64) { error_ = true; return 0; }
                const unsigned c = cond_mask(in.a);
                stack[sp++] = {mask, c};
                mask &= c;
                if (mask == 0) pc = size_t(in.imm) - 1;  // run the Else instruction next
                break;
            }
            case Op::Else: {
                const Frame& f = stack[sp - 1];
                mask = f.parent & ~f.cond;
                if (mask == 0) pc = size_t(in.imm) - 1;  // run EndIf next
                break;
            }
            case Op::EndIf:
                mask = stack[--sp].parent;
                break;
            case Op::LoopBegin:
                if (sp >= 64) { error_ = true; return 0; }
                stack[sp++] = {mask, 0};
                loop_counts[lsp++] = 0;
                break;
            case Op::LoopTest:
                mask &= cond_mask(in.a);
                if (mask == 0) pc = size_t(in.imm) - 1;  // run LoopExit next
                break;
            case Op::LoopEnd:
                if (++loop_counts[lsp - 1] > 65536) {  // runaway loop guard
                    error_ = true;
                    return 0;
                }
                pc = size_t(in.imm) - 1;
                break;
            case Op::LoopExit:
                mask = stack[--sp].parent;
                --lsp;
                break;
            case Op::Discard:
                // Demote: the lanes stop producing output but keep running as
                // helper lanes so quad derivatives stay valid.
                alive &= ~mask;
                break;
        }
    }
#undef GW_BINARY
#undef GW_UNARY
    return uint8_t(alive);
}

}  // namespace gw
