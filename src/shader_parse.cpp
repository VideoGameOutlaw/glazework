// Lexer and recursive-descent parser for the Glaze shading language.
#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "shader_ast.h"

namespace gw::sl {
namespace {

struct Token {
    enum Kind { Ident, Number, Punct, End } kind;
    std::string text;
    float value = 0;
    int line = 1, col = 1;
};

std::vector<Token> lex(const std::string& s) {
    std::vector<Token> out;
    int line = 1, col = 1;
    size_t i = 0;
    auto adv = [&](size_t k) {
        for (size_t j = 0; j < k; ++j) {
            if (s[i] == '\n') { ++line; col = 1; } else { ++col; }
            ++i;
        }
    };
    static const char* puncts[] = {"+=", "-=", "*=", "/=", "==", "!=", "<=", ">=", "&&", "||",
                                   "++", "--", "+", "-", "*", "/", "=", "<", ">", "!", "?",
                                   ":", ";", ",", ".", "(", ")", "{", "}"};
    while (i < s.size()) {
        char ch = s[i];
        if (std::isspace(static_cast<unsigned char>(ch))) { adv(1); continue; }
        if (ch == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') adv(1);
            continue;
        }
        if (ch == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            adv(2);
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) adv(1);
            if (i + 1 >= s.size()) throw CompileError{line, col, "unterminated comment"};
            adv(2);
            continue;
        }
        Token t;
        t.line = line;
        t.col = col;
        if (std::isalpha(static_cast<unsigned char>(ch)) || ch == '_') {
            size_t j = i;
            while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
            t.kind = Token::Ident;
            t.text = s.substr(i, j - i);
            adv(j - i);
        } else if (std::isdigit(static_cast<unsigned char>(ch)) ||
                   (ch == '.' && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1])))) {
            size_t j = i;
            int dots = 0;
            while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == '.')) dots += s[j++] == '.';
            if (dots > 1) throw CompileError{line, col, "malformed number '" + s.substr(i, j - i) + "'"};
            if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
                ++j;
                if (j < s.size() && (s[j] == '+' || s[j] == '-')) ++j;
                const size_t digits = j;
                while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
                if (j == digits) throw CompileError{line, col, "malformed number '" + s.substr(i, j - i) + "': exponent has no digits"};
            }
            t.kind = Token::Number;
            t.text = s.substr(i, j - i);
            t.value = std::strtof(t.text.c_str(), nullptr);
            if (j < s.size() && s[j] == 'f') ++j;  // allow 1.0f
            adv(j - i);
        } else {
            t.kind = Token::Punct;
            for (const char* p : puncts) {
                size_t n = std::char_traits<char>::length(p);
                if (s.compare(i, n, p) == 0) { t.text = p; break; }
            }
            if (t.text.empty()) throw CompileError{line, col, std::string("unexpected character '") + ch + "'"};
            adv(t.text.size());
        }
        out.push_back(std::move(t));
    }
    Token end;
    end.kind = Token::End;
    end.line = line;
    end.col = col;
    out.push_back(end);
    return out;
}

bool type_from_name(const std::string& n, Type& t) {
    if (n == "float" || n == "int") t = Type::Float;
    else if (n == "bool") t = Type::Bool;
    else if (n == "vec2") t = Type::Vec2;
    else if (n == "vec3") t = Type::Vec3;
    else if (n == "vec4") t = Type::Vec4;
    else if (n == "mat4") t = Type::Mat4;
    else if (n == "sampler2D") t = Type::Sampler;
    else if (n == "void") t = Type::Void;
    else return false;
    return true;
}

class Parser {
public:
    explicit Parser(std::vector<Token> toks) : t_(std::move(toks)) {}

    Ast parse_unit() {
        Ast ast;
        while (peek().kind != Token::End) {
            const Token& tk = peek();
            if (tk.text == "precision") {  // accepted and ignored for GLSL familiarity
                while (peek().text != ";" && peek().kind != Token::End) next();
                expect(";");
                continue;
            }
            if (tk.text == "uniform" || tk.text == "in" || tk.text == "out") {
                Global g;
                g.qual = tk.text == "uniform" ? Global::Uniform : tk.text == "in" ? Global::In : Global::Out;
                g.line = tk.line;
                g.col = tk.col;
                next();
                g.type = parse_type();
                g.name = ident();
                expect(";");
                ast.globals.push_back(g);
                continue;
            }
            if (tk.text == "void" && t_[pos_ + 1].text == "main") {
                next();
                next();
                expect("(");
                expect(")");
                if (ast.main_body) throw err("main() defined twice");
                ast.main_body = parse_block();
                continue;
            }
            throw err("expected 'uniform', 'in', 'out' or 'void main()'");
        }
        if (!ast.main_body) throw CompileError{1, 1, "missing void main()"};
        return ast;
    }

private:
    std::vector<Token> t_;
    size_t pos_ = 0;
    int depth_ = 0;

    // Bounds the recursion of the descent so that malformed input such as
    // 100000 '(' gives an error instead of overflowing the stack.
    struct DepthGuard {
        Parser& p;
        explicit DepthGuard(Parser& parser) : p(parser) {
            if (++p.depth_ > kMaxDepth) throw p.err("nesting is too deep (limit " + std::to_string(kMaxDepth) + ")");
        }
        ~DepthGuard() { --p.depth_; }
        DepthGuard(const DepthGuard&) = delete;
        DepthGuard& operator=(const DepthGuard&) = delete;
    };
    static constexpr int kMaxDepth = 200;

    const Token& peek() const { return t_[pos_]; }
    const Token& next() { return t_[pos_ < t_.size() - 1 ? pos_++ : pos_]; }
    CompileError err(const std::string& m) const { return {peek().line, peek().col, m}; }
    bool accept(const char* p) {
        if (peek().kind == Token::Punct && peek().text == p) { next(); return true; }
        return false;
    }
    void expect(const char* p) {
        if (!accept(p)) throw err(std::string("expected '") + p + "' but found '" + peek().text + "'");
    }
    std::string ident() {
        if (peek().kind != Token::Ident) throw err("expected identifier but found '" + peek().text + "'");
        return next().text;
    }
    Type parse_type() {
        Type t;
        if (peek().kind != Token::Ident || !type_from_name(peek().text, t)) throw err("expected a type");
        next();
        return t;
    }
    bool at_type() const {
        Type t;
        return peek().kind == Token::Ident && type_from_name(peek().text, t) &&
               t_[pos_ + 1].kind == Token::Ident;  // "vec3 x" is a declaration, "vec3(" is not
    }
    template <class T>
    std::unique_ptr<T> node(typename T::Kind k) {
        auto n = std::make_unique<T>();
        n->kind = k;
        n->line = peek().line;
        n->col = peek().col;
        return n;
    }

    StmtP parse_block() {
        auto b = node<Stmt>(Stmt::Block);
        expect("{");
        while (!accept("}")) {
            if (peek().kind == Token::End) throw err("unexpected end of input, missing '}'");
            b->body.push_back(parse_stmt());
        }
        return b;
    }

    StmtP parse_simple() {  // declaration, assignment, ++/-- or call; no trailing ';'
        if (at_type()) {
            auto d = node<Stmt>(Stmt::Decl);
            d->type = parse_type();
            d->name = ident();
            if (accept("=")) d->rhs = parse_expr();
            return d;
        }
        auto s = node<Stmt>(Stmt::Assign);
        ExprP lhs = parse_expr();
        const std::string op = peek().text;
        if (op == "=" || op == "+=" || op == "-=" || op == "*=" || op == "/=") {
            next();
            s->op = op;
            s->lhs = std::move(lhs);
            s->rhs = parse_expr();
        } else if (op == "++" || op == "--") {
            next();
            s->op = op == "++" ? "+=" : "-=";
            auto one = std::make_unique<Expr>();
            one->kind = Expr::Num;
            one->num = 1.0f;
            s->lhs = std::move(lhs);
            s->rhs = std::move(one);
        } else {
            if (lhs->kind != Expr::Call) throw err("expression statement has no effect");
            s->kind = Stmt::Eval;
            s->rhs = std::move(lhs);
        }
        return s;
    }

    StmtP parse_stmt() {
        DepthGuard guard(*this);
        if (peek().text == "{") return parse_block();
        if (peek().text == "if") {
            auto s = node<Stmt>(Stmt::If);
            next();
            expect("(");
            s->rhs = parse_expr();
            expect(")");
            s->then_s = parse_stmt();
            if (peek().text == "else") {
                next();
                s->else_s = parse_stmt();
            }
            return s;
        }
        if (peek().text == "for") {
            auto s = node<Stmt>(Stmt::For);
            next();
            expect("(");
            if (!accept(";")) { s->init = parse_simple(); expect(";"); }
            if (peek().text != ";") s->rhs = parse_expr();
            expect(";");
            if (peek().text != ")") s->step = parse_simple();
            expect(")");
            s->then_s = parse_stmt();
            return s;
        }
        if (peek().text == "discard") {
            auto s = node<Stmt>(Stmt::Discard);
            next();
            expect(";");
            return s;
        }
        if (peek().text == "while" || peek().text == "break" || peek().text == "continue" ||
            peek().text == "return")
            throw err("'" + peek().text + "' is not supported by this language");
        StmtP s = parse_simple();
        expect(";");
        return s;
    }

    ExprP parse_expr() { return parse_ternary(); }

    ExprP parse_ternary() {
        ExprP c = parse_binary(0);
        if (peek().text == "?") {
            auto t = node<Expr>(Expr::Ternary);
            next();
            t->kids.push_back(std::move(c));
            t->kids.push_back(parse_expr());
            expect(":");
            t->kids.push_back(parse_expr());
            return t;
        }
        return c;
    }

    static int prec(const std::string& op) {
        if (op == "||") return 1;
        if (op == "&&") return 2;
        if (op == "==" || op == "!=") return 3;
        if (op == "<" || op == ">" || op == "<=" || op == ">=") return 4;
        if (op == "+" || op == "-") return 5;
        if (op == "*" || op == "/") return 6;
        return -1;
    }

    ExprP parse_binary(int min_prec) {
        ExprP lhs = parse_unary();
        for (;;) {
            if (peek().kind != Token::Punct) return lhs;
            int p = prec(peek().text);
            if (p < 0 || p < min_prec) return lhs;
            auto b = node<Expr>(Expr::Binary);
            b->op = next().text;
            ExprP rhs = parse_binary(p + 1);
            b->kids.push_back(std::move(lhs));
            b->kids.push_back(std::move(rhs));
            lhs = std::move(b);
        }
    }

    ExprP parse_unary() {
        DepthGuard guard(*this);
        if (peek().text == "-" || peek().text == "!" || peek().text == "+") {
            auto u = node<Expr>(Expr::Unary);
            u->op = next().text;
            u->kids.push_back(parse_unary());
            if (u->op == "+") return std::move(u->kids[0]);
            return u;
        }
        return parse_postfix();
    }

    ExprP parse_postfix() {
        ExprP e = parse_primary();
        while (peek().text == ".") {
            auto s = node<Expr>(Expr::Swizzle);
            next();
            s->name = ident();
            s->kids.push_back(std::move(e));
            e = std::move(s);
        }
        return e;
    }

    ExprP parse_primary() {
        const Token& tk = peek();
        if (tk.kind == Token::Number) {
            auto n = node<Expr>(Expr::Num);
            n->num = next().value;
            return n;
        }
        if (tk.text == "true" || tk.text == "false") {
            auto n = node<Expr>(Expr::Num);
            n->num = next().text == "true" ? 1.0f : 0.0f;
            return n;
        }
        if (tk.kind == Token::Ident) {
            auto e = node<Expr>(Expr::Var);
            e->name = next().text;
            if (accept("(")) {
                e->kind = Expr::Call;
                if (!accept(")")) {
                    do e->kids.push_back(parse_expr());
                    while (accept(","));
                    expect(")");
                }
            }
            return e;
        }
        if (accept("(")) {
            ExprP e = parse_expr();
            expect(")");
            return e;
        }
        throw err("unexpected '" + tk.text + "' in expression");
    }
};

}  // namespace

Ast parse(const std::string& src) {
    Parser p(lex(src));
    return p.parse_unit();
}

}  // namespace gw::sl
