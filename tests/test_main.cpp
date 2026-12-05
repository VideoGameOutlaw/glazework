// Test runner. Usage: glaze_tests [name-substring ...]
// Prints one line per test and exits non-zero if any check failed.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "test.h"

namespace gwtest {

namespace {
int g_failures = 0;
int g_case_failures = 0;
}  // namespace

std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}

void fail(const char* file, int line, const std::string& msg) {
    ++g_failures;
    if (++g_case_failures <= 5) {
        const char* base = std::strrchr(file, '/');
        std::printf("    %s:%d: %s\n", base ? base + 1 : file, line, msg.c_str());
    }
}

int failures() { return g_failures; }

std::string source_dir() {
    if (const char* env = std::getenv("GLAZE_SOURCE_DIR")) return env;
#ifdef GLAZE_SOURCE_DIR
    return GLAZE_SOURCE_DIR;
#else
    return ".";
#endif
}

}  // namespace gwtest

int main(int argc, char** argv) {
    int run = 0, failed = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const gwtest::Case& c : gwtest::registry()) {
        bool selected = argc < 2;
        for (int i = 1; i < argc; ++i)
            if (std::strstr(c.name, argv[i])) selected = true;
        if (!selected) continue;
        ++run;
        gwtest::g_case_failures = 0;
        const auto s0 = std::chrono::steady_clock::now();
        try {
            c.fn();
        } catch (const std::exception& e) {
            gwtest::fail(__FILE__, __LINE__, std::string("exception: ") + e.what());
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        const bool ok = gwtest::g_case_failures == 0;
        if (!ok) ++failed;
        std::printf("%s %-40s %8.1f ms%s\n", ok ? "PASS" : "FAIL", c.name, ms,
                    gwtest::g_case_failures > 5 ? "  (more failures hidden)" : "");
    }
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%d/%d tests passed in %.1f s\n", run - failed, run, total);
    return failed == 0 && run > 0 ? 0 : 1;
}
