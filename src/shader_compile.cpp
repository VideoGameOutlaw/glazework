// Code generation: AST -> register bytecode.
//
// Every expression result lives in components 0..w-1 of a register (mat4 uses
// four consecutive registers, one per column). Temporaries are bump-allocated
// above a watermark that is reset after each statement; locals raise the
// watermark until their block closes. Constants get provisional ids (0x8000+k)
// and are relocated after the last temporary once code generation is done.
#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "shader_ast.h"

namespace gw {

int type_width(Type t) {
    switch (t) {
        case Type::Float: case Type::Bool: return 1;
        case Type::Vec2: return 2;
        case Type::Vec3: return 3;
        case Type::Vec4: return 4;
        case Type::Mat4: return 16;
        default: return 0;
    }
}

const char* type_name(Type t) {
    static const char* names[] = {"void", "float", "vec2", "vec3", "vec4", "mat4", "sampler2D", "bool"};
    return names[int(t)];
}

namespace {

using namespace sl;

constexpr uint16_t kConstBase = 0x8000;

struct Value {
    uint16_t reg = 0;
    Type type = Type::Void;
    int width() const { return type_width(type); }
};

struct Var {
    Type type;
    uint16_t reg;
    bool writable;
    int unit = -1;
};

Type vec_type(int n) {
    switch (n) {
        case 1: return Type::Float;
        case 2: return Type::Vec2;
        case 3: return Type::Vec3;
        default: return Type::Vec4;
    }
}

uint8_t make_sw(const int* idx, int n) {
    uint8_t sw = 0;
    for (int i = 0; i < 4; ++i) sw |= uint8_t((i < n ? idx[i] : i) << (2 * i));
    return sw;
}

class Codegen {
public:
    explicit Codegen(Stage st) { prog_.stage = st; }

    Program run(const Ast& ast) {
        int unit = 0;
        for (const Global& g : ast.globals) {
            if (lookup_global(g.name)) throw CompileError{g.line, g.col, "redeclaration of '" + g.name + "'"};
            if (g.type == Type::Void) throw CompileError{g.line, g.col, "variable of type void"};
            if (g.type == Type::Sampler && g.qual != Global::Uniform)
                throw CompileError{g.line, g.col, "sampler2D must be a uniform"};
            if (g.type == Type::Mat4 && g.qual != Global::Uniform)
                throw CompileError{g.line, g.col, "mat4 inputs/outputs are not supported"};
            Var v{g.type, 0, g.qual == Global::Out, -1};
            if (g.type == Type::Sampler) v.unit = unit++;
            else v.reg = alloc(g.type == Type::Mat4 ? 4 : 1);
            globals_[g.name] = v;
            Binding b{g.name, g.type, v.reg, v.unit};
            if (g.qual == Global::Uniform) prog_.uniforms.push_back(b);
            else if (g.qual == Global::In) prog_.inputs.push_back(b);
            else prog_.outputs.push_back(b);
            if (prog_.stage == Stage::Fragment && g.qual == Global::Out && prog_.color_reg < 0) {
                if (g.type != Type::Vec4) throw CompileError{g.line, g.col, "fragment output must be vec4"};
                prog_.color_reg = v.reg;
            }
        }
        prog_.num_samplers = unit;
        if (prog_.stage == Stage::Vertex) {
            uint16_t r = alloc(1);
            globals_["gl_Position"] = Var{Type::Vec4, r, true, -1};
            prog_.position_reg = r;
        } else {
            if (prog_.color_reg < 0) throw CompileError{1, 1, "fragment shader needs an 'out vec4'"};
            uint16_t r = alloc(1);
            globals_["gl_FragCoord"] = Var{Type::Vec4, r, false, -1};
            prog_.frag_coord_reg = r;
        }
        watermark_ = next_;
        gen_stmt(*ast.main_body);
        relocate_constants();
        return std::move(prog_);
    }

private:
    Program prog_;
    std::map<std::string, Var> globals_;
    std::vector<std::map<std::string, Var>> scopes_;
    std::vector<float> consts_;
    uint16_t next_ = 0, watermark_ = 0, max_ = 0;
    int flow_depth_ = 0;  // open if/for statements; the VM mask stack holds 64

    void enter_flow(const Stmt& s) {
        if (++flow_depth_ > 64) throw CompileError{s.line, s.col, "if/for nested more than 64 deep"};
    }

    uint16_t alloc(int n) {
        uint16_t r = next_;
        next_ = uint16_t(next_ + n);
        if (next_ >= kConstBase - 1) throw CompileError{1, 1, "shader too large"};
        max_ = std::max(max_, next_);
        return r;
    }
    const Var* lookup_global(const std::string& n) const {
        auto it = globals_.find(n);
        return it == globals_.end() ? nullptr : &it->second;
    }
    const Var* lookup(const std::string& n) const {
        for (auto s = scopes_.rbegin(); s != scopes_.rend(); ++s) {
            auto it = s->find(n);
            if (it != s->end()) return &it->second;
        }
        return lookup_global(n);
    }
    size_t emit(Op op, uint16_t dst, uint16_t a = 0, uint16_t b = 0, uint16_t c = 0, int n = 4,
                uint8_t sw = 0xE4, int32_t imm = 0) {
        Instr in;
        in.op = op;
        in.n = uint8_t(n);
        in.sw = sw;
        in.dst = dst;
        in.a = a;
        in.b = b;
        in.c = c;
        in.imm = imm;
        prog_.code.push_back(in);
        return prog_.code.size() - 1;
    }
    Value konst(float v) {
        for (size_t i = 0; i < consts_.size(); ++i)
            if (std::memcmp(&consts_[i], &v, sizeof v) == 0) return {uint16_t(kConstBase + i), Type::Float};
        consts_.push_back(v);
        return {uint16_t(kConstBase + consts_.size() - 1), Type::Float};
    }
    Value temp(Type t) { return {alloc(t == Type::Mat4 ? 4 : 1), t}; }

    void relocate_constants() {
        const uint16_t base = max_;
        auto fix = [&](uint16_t& r) { if (r >= kConstBase) r = uint16_t(base + (r - kConstBase)); };
        for (Instr& in : prog_.code) {
            fix(in.dst); fix(in.a); fix(in.b); fix(in.c);
        }
        for (size_t i = 0; i < consts_.size(); ++i) prog_.constants.push_back({uint16_t(base + i), consts_[i]});
        prog_.num_regs = uint16_t(base + consts_.size());
    }

    // Broadcast a scalar to n components.
    Value splat(Value s, int n) {
        Value t = temp(vec_type(n));
        emit(Op::Swz, t.reg, s.reg, 0, 0, n, 0x00);
        return t;
    }
    Value unop(Op op, Value a) {
        Value t = temp(a.type);
        emit(op, t.reg, a.reg, 0, 0, a.width());
        return t;
    }
    Value binop(Op op, Value a, Value b, const Expr& e) {
        int wa = a.width(), wb = b.width();
        if (a.type == Type::Mat4 || b.type == Type::Mat4 || wa == 0 || wb == 0)
            throw CompileError{e.line, e.col, std::string("invalid operands ") + type_name(a.type) + " and " + type_name(b.type)};
        if (wa != wb) {
            if (wa == 1) a = splat(a, wb);
            else if (wb == 1) b = splat(b, wa);
            else throw CompileError{e.line, e.col, std::string("type mismatch: ") + type_name(a.type) + " vs " + type_name(b.type)};
        }
        int n = std::max(wa, wb);
        Value t = temp(vec_type(n));
        emit(op, t.reg, a.reg, b.reg, 0, n);
        return t;
    }
    Value need_scalar(Value v, const Expr& e, const char* what) {
        if (v.width() != 1) throw CompileError{e.line, e.col, std::string(what) + " must be a scalar"};
        return v;
    }

    Value gen(const Expr& e) {
        switch (e.kind) {
            case Expr::Num: return konst(e.num);
            case Expr::Var: {
                const Var* v = lookup(e.name);
                if (!v) throw CompileError{e.line, e.col, "undeclared identifier '" + e.name + "'"};
                if (v->type == Type::Sampler) throw CompileError{e.line, e.col, "sampler used outside texture()"};
                return {v->reg, v->type};
            }
            case Expr::Swizzle: return gen_swizzle(e);
            case Expr::Unary: {
                Value a = gen(*e.kids[0]);
                if (a.type == Type::Mat4) throw CompileError{e.line, e.col, "unary operator on mat4"};
                if (e.op == "-") return unop(Op::Neg, a);
                need_scalar(a, e, "operand of '!'");
                Value t = unop(Op::Not, a);
                t.type = Type::Bool;
                return t;
            }
            case Expr::Binary: return gen_binary(e);
            case Expr::Ternary: {
                Value c = need_scalar(gen(*e.kids[0]), e, "condition");
                Value a = gen(*e.kids[1]), b = gen(*e.kids[2]);
                if (a.type == Type::Mat4 || b.type == Type::Mat4) throw CompileError{e.line, e.col, "?: on mat4"};
                if (a.width() != b.width()) {
                    if (a.width() == 1) a = splat(a, b.width());
                    else if (b.width() == 1) b = splat(b, a.width());
                    else throw CompileError{e.line, e.col, "?: branches have different types"};
                }
                Value t = temp(a.type);
                emit(Op::Sel, t.reg, a.reg, b.reg, c.reg, a.width());
                return t;
            }
            case Expr::Call: return gen_call(e);
        }
        throw CompileError{e.line, e.col, "bad expression"};
    }

    static bool parse_swizzle(const std::string& p, int* idx) {
        if (p.empty() || p.size() > 4) return false;
        static const char* sets[] = {"xyzw", "rgba", "stpq"};
        for (const char* set : sets) {
            bool ok = true;
            for (size_t i = 0; i < p.size() && ok; ++i) {
                const char* f = std::strchr(set, p[i]);
                if (!f) ok = false;
                else idx[i] = int(f - set);
            }
            if (ok) return true;
        }
        return false;
    }

    Value gen_swizzle(const Expr& e) {
        Value base = gen(*e.kids[0]);
        int idx[4];
        if (base.type == Type::Mat4 || base.width() == 0 || !parse_swizzle(e.name, idx))
            throw CompileError{e.line, e.col, "invalid swizzle '." + e.name + "'"};
        int n = int(e.name.size());
        for (int i = 0; i < n; ++i)
            if (idx[i] >= base.width()) throw CompileError{e.line, e.col, "swizzle '." + e.name + "' out of range for " + type_name(base.type)};
        Value t = temp(vec_type(n));
        emit(Op::Swz, t.reg, base.reg, 0, 0, n, make_sw(idx, n));
        return t;
    }

    Value gen_binary(const Expr& e) {
        Value a = gen(*e.kids[0]);
        Value b = gen(*e.kids[1]);
        const std::string& op = e.op;
        if (op == "*" && a.type == Type::Mat4) {
            if (b.type != Type::Vec4) throw CompileError{e.line, e.col, "mat4 can only multiply a vec4"};
            Value t = temp(Type::Vec4);
            emit(Op::MatVec, t.reg, a.reg, b.reg, 0, 4);
            return t;
        }
        if (op == "+") return binop(Op::Add, a, b, e);
        if (op == "-") return binop(Op::Sub, a, b, e);
        if (op == "*") return binop(Op::Mul, a, b, e);
        if (op == "/") return binop(Op::Div, a, b, e);
        need_scalar(a, e, "comparison/logic operand");
        need_scalar(b, e, "comparison/logic operand");
        Op o = op == "<" ? Op::Lt : op == "<=" ? Op::Le : op == ">" ? Op::Gt : op == ">=" ? Op::Ge
             : op == "==" ? Op::Eq : op == "!=" ? Op::Ne : op == "&&" ? Op::And : Op::Or;
        Value t = binop(o, a, b, e);
        t.type = Type::Bool;
        return t;
    }

    void want_args(const Expr& e, size_t n) {
        if (e.kids.size() != n)
            throw CompileError{e.line, e.col, e.name + "() expects " + std::to_string(n) + " argument(s)"};
    }
    Value same_width(Value v, int n, const Expr& e) {
        if (v.width() == n) return v;
        if (v.width() == 1) return splat(v, n);
        throw CompileError{e.line, e.col, e.name + "(): argument type mismatch"};
    }
    Value dot_of(Value a, Value b) {
        Value t = temp(Type::Float);
        emit(Op::Dot, t.reg, a.reg, b.reg, 0, a.width());
        return t;
    }
    int sampler_unit(const Expr& arg) {
        const Var* v = arg.kind == Expr::Var ? lookup(arg.name) : nullptr;
        if (!v || v->type != Type::Sampler) throw CompileError{arg.line, arg.col, "first argument must be a sampler2D"};
        return v->unit;
    }

    Value gen_call(const Expr& e) {
        const std::string& f = e.name;
        if (f == "vec2" || f == "vec3" || f == "vec4" || f == "float") {
            int n = f == "float" ? 1 : f[3] - '0';
            std::vector<Value> args;
            for (const auto& k : e.kids) args.push_back(gen(*k));
            if (args.size() == 1 && args[0].width() == 1) return splat(args[0], n);
            Value t = temp(vec_type(n));
            int filled = 0;
            for (Value a : args) {
                int w = a.width();
                if (w == 0 || w > 4 || filled + w > n) throw CompileError{e.line, e.col, f + "(): wrong number of components"};
                int idx[4];
                for (int i = 0; i < w; ++i) idx[i] = filled + i;
                emit(Op::Wmask, t.reg, a.reg, 0, 0, w, make_sw(idx, w));
                filled += w;
            }
            if (filled != n) throw CompileError{e.line, e.col, f + "(): wrong number of components"};
            return t;
        }
        if (f == "texture" || f == "textureLod") {
            want_args(e, f == "texture" ? 2 : 3);
            int unit = sampler_unit(*e.kids[0]);
            Value uv = gen(*e.kids[1]);
            if (uv.type != Type::Vec2) throw CompileError{e.line, e.col, f + "(): coordinate must be vec2"};
            Value t = temp(Type::Vec4);
            if (f == "texture") {
                emit(Op::Tex, t.reg, uv.reg, 0, 0, 4, 0xE4, unit);
            } else {
                Value lod = need_scalar(gen(*e.kids[2]), e, "lod");
                emit(Op::TexLod, t.reg, uv.reg, lod.reg, 0, 4, 0xE4, unit);
            }
            return t;
        }
        std::vector<Value> a;
        for (const auto& k : e.kids) {
            a.push_back(gen(*k));
            if (a.back().type == Type::Mat4) throw CompileError{e.line, e.col, f + "(): mat4 argument"};
        }
        static const std::pair<const char*, Op> unary[] = {
            {"abs", Op::Abs}, {"floor", Op::Floor}, {"fract", Op::Fract}, {"sqrt", Op::Sqrt},
            {"inversesqrt", Op::Rsq}, {"exp2", Op::Exp2}, {"log2", Op::Log2}, {"sin", Op::Sin},
            {"cos", Op::Cos}, {"dFdx", Op::Ddx}, {"dFdy", Op::Ddy}};
        for (const auto& [name, op] : unary)
            if (f == name) { want_args(e, 1); return unop(op, a[0]); }
        if (f == "min" || f == "max") {
            want_args(e, 2);
            return binop(f == "min" ? Op::Min : Op::Max, a[0], a[1], e);
        }
        if (f == "exp") {
            want_args(e, 1);
            return unop(Op::Exp2, binop(Op::Mul, a[0], konst(1.44269504088896340736f), e));
        }
        if (f == "pow") {
            want_args(e, 2);
            return unop(Op::Exp2, binop(Op::Mul, unop(Op::Log2, a[0]), a[1], e));
        }
        if (f == "dot") {
            want_args(e, 2);
            if (a[0].width() != a[1].width()) throw CompileError{e.line, e.col, "dot(): type mismatch"};
            return dot_of(a[0], a[1]);
        }
        if (f == "length") { want_args(e, 1); return unop(Op::Sqrt, dot_of(a[0], a[0])); }
        if (f == "distance") {
            want_args(e, 2);
            Value d = binop(Op::Sub, a[0], a[1], e);
            return unop(Op::Sqrt, dot_of(d, d));
        }
        if (f == "normalize") {
            want_args(e, 1);
            Value r = unop(Op::Rsq, dot_of(a[0], a[0]));
            return binop(Op::Mul, a[0], r, e);
        }
        if (f == "cross") {
            want_args(e, 2);
            if (a[0].type != Type::Vec3 || a[1].type != Type::Vec3) throw CompileError{e.line, e.col, "cross() needs vec3"};
            Value t = temp(Type::Vec3);
            emit(Op::Cross, t.reg, a[0].reg, a[1].reg, 0, 3);
            return t;
        }
        if (f == "mix") {
            want_args(e, 3);
            int n = a[0].width();
            Value b = same_width(a[1], n, e), t = same_width(a[2], n, e);
            Value r = temp(a[0].type);
            emit(Op::Mix, r.reg, a[0].reg, b.reg, t.reg, n);
            return r;
        }
        if (f == "clamp") {
            want_args(e, 3);
            return binop(Op::Min, binop(Op::Max, a[0], a[1], e), a[2], e);
        }
        if (f == "step") {  // step(edge, x) = x >= edge ? 1 : 0
            want_args(e, 2);
            return binop(Op::Ge, a[1], a[0], e);
        }
        if (f == "smoothstep") {
            want_args(e, 3);
            Value t = binop(Op::Div, binop(Op::Sub, a[2], a[0], e), binop(Op::Sub, a[1], a[0], e), e);
            t = binop(Op::Min, binop(Op::Max, t, konst(0.0f), e), konst(1.0f), e);
            Value k = binop(Op::Sub, konst(3.0f), binop(Op::Mul, konst(2.0f), t, e), e);
            return binop(Op::Mul, binop(Op::Mul, t, t, e), k, e);
        }
        if (f == "reflect") {  // i - 2 dot(n, i) n
            want_args(e, 2);
            Value d = binop(Op::Mul, konst(2.0f), dot_of(a[1], a[0]), e);
            return binop(Op::Sub, a[0], binop(Op::Mul, a[1], d, e), e);
        }
        throw CompileError{e.line, e.col, "unknown function '" + f + "'"};
    }

    void store(const Expr& lhs, Value v, int line, int col) {
        const Expr* base = &lhs;
        int idx[4] = {0, 1, 2, 3};
        int n = 0;
        if (lhs.kind == Expr::Swizzle) {
            base = lhs.kids[0].get();
            if (!parse_swizzle(lhs.name, idx)) throw CompileError{line, col, "invalid swizzle '." + lhs.name + "'"};
            n = int(lhs.name.size());
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < i; ++j)
                    if (idx[i] == idx[j]) throw CompileError{line, col, "repeated component in assignment swizzle"};
        }
        if (base->kind != Expr::Var) throw CompileError{line, col, "left side is not assignable"};
        const Var* var = lookup(base->name);
        if (!var) throw CompileError{line, col, "undeclared identifier '" + base->name + "'"};
        if (!var->writable) throw CompileError{line, col, "'" + base->name + "' is read-only"};
        if (lhs.kind == Expr::Swizzle) {
            for (int i = 0; i < n; ++i)
                if (idx[i] >= type_width(var->type)) throw CompileError{line, col, "swizzle out of range"};
            if (v.width() == 1 && n > 1) v = splat(v, n);
            if (v.width() != n) throw CompileError{line, col, "assignment type mismatch"};
            emit(Op::Wmask, var->reg, v.reg, 0, 0, n, make_sw(idx, n));
            return;
        }
        if (var->type == Type::Mat4) {
            if (v.type != Type::Mat4) throw CompileError{line, col, "assignment type mismatch"};
            for (int c = 0; c < 4; ++c) emit(Op::Wmask, uint16_t(var->reg + c), uint16_t(v.reg + c));
            return;
        }
        int w = type_width(var->type);
        if (v.width() == 1 && w > 1) v = splat(v, w);
        if (v.width() != w) throw CompileError{line, col, std::string("cannot assign ") + type_name(v.type) + " to " + type_name(var->type)};
        emit(Op::Wmask, var->reg, v.reg, 0, 0, w);
    }

    void gen_stmt(const Stmt& s) {
        switch (s.kind) {
            case Stmt::Block: {
                scopes_.emplace_back();
                uint16_t saved = watermark_;
                for (const auto& st : s.body) gen_stmt(*st);
                watermark_ = saved;
                next_ = saved;
                scopes_.pop_back();
                break;
            }
            case Stmt::Decl: {
                if (s.type == Type::Void || s.type == Type::Sampler)
                    throw CompileError{s.line, s.col, "invalid local variable type"};
                if (scopes_.back().count(s.name)) throw CompileError{s.line, s.col, "redeclaration of '" + s.name + "'"};
                next_ = watermark_;
                Var v{s.type, alloc(s.type == Type::Mat4 ? 4 : 1), true, -1};
                watermark_ = next_;
                if (s.rhs) {
                    Value init = gen(*s.rhs);
                    scopes_.back()[s.name] = v;
                    Expr lhs;
                    lhs.kind = Expr::Var;
                    lhs.name = s.name;
                    store(lhs, init, s.line, s.col);
                } else {
                    scopes_.back()[s.name] = v;
                    Value z = konst(0.0f);
                    int w = s.type == Type::Mat4 ? 4 : type_width(s.type);
                    for (int c = 0; c < (s.type == Type::Mat4 ? 4 : 1); ++c)
                        emit(Op::Swz, uint16_t(v.reg + c), z.reg, 0, 0, s.type == Type::Mat4 ? 4 : w, 0x00);
                }
                next_ = watermark_;
                break;
            }
            case Stmt::Assign: {
                Value v = gen(*s.rhs);
                if (s.op != "=") {
                    Value cur = gen(*s.lhs);
                    Expr fake;
                    fake.line = s.line;
                    fake.col = s.col;
                    Op op = s.op == "+=" ? Op::Add : s.op == "-=" ? Op::Sub : s.op == "*=" ? Op::Mul : Op::Div;
                    v = binop(op, cur, v, fake);
                }
                store(*s.lhs, v, s.line, s.col);
                next_ = watermark_;
                break;
            }
            case Stmt::Eval:
                throw CompileError{s.line, s.col, "call result is unused"};
            case Stmt::If: {
                enter_flow(s);
                Value c = gen(*s.rhs);
                need_scalar(c, *s.rhs, "if condition");
                size_t if_at = emit(Op::If, 0, c.reg, 0, 0, 1);
                next_ = watermark_;
                gen_stmt(*s.then_s);
                size_t else_at = emit(Op::Else, 0);
                prog_.code[if_at].imm = int32_t(else_at);
                if (s.else_s) gen_stmt(*s.else_s);
                size_t end_at = emit(Op::EndIf, 0);
                prog_.code[else_at].imm = int32_t(end_at);
                --flow_depth_;
                break;
            }
            case Stmt::For: {
                enter_flow(s);
                scopes_.emplace_back();
                uint16_t saved = watermark_;
                if (s.init) gen_stmt(*s.init);
                emit(Op::LoopBegin, 0);
                size_t cond_at = prog_.code.size();
                Value c = s.rhs ? gen(*s.rhs) : konst(1.0f);
                if (s.rhs) need_scalar(c, *s.rhs, "loop condition");
                size_t test_at = emit(Op::LoopTest, 0, c.reg, 0, 0, 1);
                next_ = watermark_;
                gen_stmt(*s.then_s);
                if (s.step) gen_stmt(*s.step);
                emit(Op::LoopEnd, 0, 0, 0, 0, 1, 0xE4, int32_t(cond_at));
                size_t exit_at = emit(Op::LoopExit, 0);
                prog_.code[test_at].imm = int32_t(exit_at);
                watermark_ = saved;
                next_ = saved;
                scopes_.pop_back();
                --flow_depth_;
                break;
            }
            case Stmt::Discard:
                if (prog_.stage != Stage::Fragment) throw CompileError{s.line, s.col, "discard outside fragment shader"};
                prog_.uses_discard = true;
                emit(Op::Discard, 0);
                break;
        }
    }
};

}  // namespace

CompileResult compile_shader(const std::string& source, Stage stage) {
    CompileResult r;
    try {
        sl::Ast ast = sl::parse(source);
        Codegen cg(stage);
        r.program = cg.run(ast);
        r.ok = true;
    } catch (const sl::CompileError& e) {
        r.error = std::to_string(e.line) + ":" + std::to_string(e.col) + ": " + e.msg;
    }
    return r;
}

}  // namespace gw
