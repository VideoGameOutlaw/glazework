// AST and parser for the Glaze shading language (internal to the compiler).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "shader.h"

namespace gw::sl {

struct CompileError {
    int line, col;
    std::string msg;
};

struct Expr;
struct Stmt;
using ExprP = std::unique_ptr<Expr>;
using StmtP = std::unique_ptr<Stmt>;

struct Expr {
    enum Kind { Num, Var, Binary, Unary, Call, Swizzle, Ternary } kind;
    int line = 0, col = 0;
    float num = 0;
    std::string name;  // variable, function or swizzle pattern
    std::string op;    // operator for Binary/Unary
    std::vector<ExprP> kids;
};

struct Stmt {
    enum Kind { Decl, Assign, Eval, If, For, Block, Discard } kind;
    int line = 0, col = 0;
    Type type = Type::Void;  // Decl
    std::string name;        // Decl
    std::string op;          // Assign: "=", "+=", ...
    ExprP lhs, rhs;          // Assign: lhs = rhs. Decl: rhs = init. If/For: rhs = condition
    StmtP init, step, then_s, else_s;
    std::vector<StmtP> body;  // Block / For body (as a single Block in then_s)
};

struct Global {
    enum Qual { Uniform, In, Out } qual;
    Type type;
    std::string name;
    int line, col;
};

struct Ast {
    std::vector<Global> globals;
    StmtP main_body;
};

Ast parse(const std::string& src);  // throws CompileError

}  // namespace gw::sl
