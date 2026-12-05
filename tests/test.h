// Minimal test framework: TEST(name) registers a test, CHECK* record failures.
#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace gwtest {

struct Case {
    const char* name;
    void (*fn)();
};
std::vector<Case>& registry();
struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};
void fail(const char* file, int line, const std::string& msg);
int failures();
std::string source_dir();

}  // namespace gwtest

#define TEST(name)                                                   \
    static void test_##name();                                       \
    static gwtest::Registrar reg_##name(#name, test_##name);         \
    static void test_##name()

#define CHECK(cond)                                                  \
    do {                                                             \
        if (!(cond)) gwtest::fail(__FILE__, __LINE__, #cond);        \
    } while (0)

#define CHECK_MSG(cond, ...)                                         \
    do {                                                             \
        if (!(cond)) {                                               \
            char buf_[512];                                          \
            std::snprintf(buf_, sizeof buf_, __VA_ARGS__);           \
            gwtest::fail(__FILE__, __LINE__, std::string(#cond) + ": " + buf_); \
        }                                                            \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                        \
    do {                                                             \
        const double a_ = double(a), b_ = double(b);                 \
        if (!(std::fabs(a_ - b_) <= double(tol))) {                  \
            char buf_[256];                                          \
            std::snprintf(buf_, sizeof buf_, "%s = %.9g, expected %.9g (tol %g)", #a, a_, b_, double(tol)); \
            gwtest::fail(__FILE__, __LINE__, buf_);                  \
        }                                                            \
    } while (0)
