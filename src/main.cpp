// glazework command-line tool: render scenes, record frames for the web page,
// benchmark thread scaling, dump shader bytecode and preview PNGs as text.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.h"
#include "png.h"
#include "scenes.h"

using namespace gw;

namespace {

void usage() {
    std::puts(
        "usage:\n"
        "  glazework render <cube|terrain|courtyard> [--width N] [--height N] [--msaa 1|4]\n"
        "                   [--threads N] [--frame N] [--out file.png] [--stored] [--ascii]\n"
        "  glazework record <dir>        render the web page frames and stats.json\n"
        "  glazework bench [--runs N]    frame-time breakdown for 1, 2 and 4 threads\n"
        "  glazework dump-shader <scene> print the compiled bytecode of a scene's shaders\n"
        "  glazework ascii <file.png> [columns]   text preview of a PNG\n"
        "  glazework fixture             coverage fixture JSON shared with the web explainer");
}

int int_arg(int& i, int argc, char** argv) {
    if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
    return std::atoi(argv[++i]);
}

void print_ascii(const Image8& img, int cols) {
    static const char ramp[] = " .:-=+*#%@";
    cols = std::max(8, std::min(cols, img.width));
    const int rows = std::max(1, int(double(img.height) / img.width * cols * 0.5));
    for (int r = 0; r < rows; ++r) {
        std::string line;
        for (int c = 0; c < cols; ++c) {
            const int x0 = c * img.width / cols, x1 = std::max(x0 + 1, (c + 1) * img.width / cols);
            const int y0 = r * img.height / rows, y1 = std::max(y0 + 1, (r + 1) * img.height / rows);
            double sum = 0;
            int n = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const uint8_t* p = &img.rgba[(size_t(y) * size_t(img.width) + size_t(x)) * 4];
                    sum += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                    ++n;
                }
            line += ramp[std::min(9, int(sum / n / 256.0 * 10.0))];
        }
        std::puts(line.c_str());
    }
}

void print_stats(const std::string& name, const FrameStats& s) {
    std::printf("%s: threads=%d tiles=%d\n", name.c_str(), s.threads, s.tiles);
    std::printf("  vertex   %8.2f ms  (%llu vertices)\n", s.vertex_ms, (unsigned long long)s.vertices_shaded);
    std::printf("  clip     %8.2f ms  (%llu in, %llu clipped, %llu culled, %llu set up)\n", s.clip_ms,
                (unsigned long long)s.triangles_in, (unsigned long long)s.triangles_clipped,
                (unsigned long long)s.triangles_culled, (unsigned long long)s.triangles_setup);
    std::printf("  bin      %8.2f ms  (%llu bin entries)\n", s.bin_ms, (unsigned long long)s.bin_entries);
    std::printf("  raster   %8.2f ms  (%llu quads shaded, %llu samples written)\n", s.raster_ms,
                (unsigned long long)s.quads_shaded, (unsigned long long)s.samples_written);
    std::printf("  resolve  %8.2f ms\n", s.resolve_ms);
    std::printf("  total    %8.2f ms\n", s.vertex_ms + s.clip_ms + s.bin_ms + s.raster_ms + s.resolve_ms);
}

std::string stats_json(const FrameStats& s) {
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "{\"threads\": %d, \"tiles\": %d, \"vertex_ms\": %.3f, \"clip_ms\": %.3f, \"bin_ms\": %.3f, "
                  "\"raster_ms\": %.3f, \"resolve_ms\": %.3f, \"vertices\": %llu, \"triangles_in\": %llu, "
                  "\"triangles_clipped\": %llu, \"triangles_culled\": %llu, \"triangles_setup\": %llu, "
                  "\"bin_entries\": %llu, \"quads_shaded\": %llu, \"samples_written\": %llu}",
                  s.threads, s.tiles, s.vertex_ms, s.clip_ms, s.bin_ms, s.raster_ms, s.resolve_ms,
                  (unsigned long long)s.vertices_shaded, (unsigned long long)s.triangles_in,
                  (unsigned long long)s.triangles_clipped, (unsigned long long)s.triangles_culled,
                  (unsigned long long)s.triangles_setup, (unsigned long long)s.bin_entries,
                  (unsigned long long)s.quads_shaded, (unsigned long long)s.samples_written);
    return buf;
}

int cmd_render(int argc, char** argv) {
    if (argc < 3) { usage(); return 2; }
    const std::string scene = argv[2];
    RenderOptions o;
    std::string out = scene + ".png";
    bool stored = false, ascii = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--width") o.width = int_arg(i, argc, argv);
        else if (a == "--height") o.height = int_arg(i, argc, argv);
        else if (a == "--msaa") o.samples = int_arg(i, argc, argv);
        else if (a == "--threads") o.threads = int_arg(i, argc, argv);
        else if (a == "--frame") o.frame = int_arg(i, argc, argv);
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--stored") stored = true;
        else if (a == "--ascii") ascii = true;
        else throw std::runtime_error("unknown option " + a);
    }
    if (o.width < 1 || o.height < 1 || o.width > 8192 || o.height > 8192)
        throw std::runtime_error("size must be between 1 and 8192");
    if (o.samples != 1 && o.samples != 4) throw std::runtime_error("--msaa must be 1 or 4");
    if (o.threads < 1 || o.threads > 64) throw std::runtime_error("--threads must be between 1 and 64");
    RenderOutput r = render_scene(scene, o);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> png = encode_png(r.image, stored ? PngMode::Stored : PngMode::Deflate);
    const double png_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!write_file(out, png)) throw std::runtime_error("cannot write " + out);
    print_stats(scene, r.stats);
    std::printf("  png      %8.2f ms  (%zu bytes, %s) -> %s\n", png_ms, png.size(), stored ? "stored" : "deflate", out.c_str());
    if (ascii) print_ascii(r.image, 100);
    return 0;
}

int cmd_record(int argc, char** argv) {
    if (argc < 3) { usage(); return 2; }
    const std::string dir = argv[2];
    std::string json = "{\n  \"note\": \"Recorded by 'glazework record' on the machine that built this page; 4 threads, 4x MSAA.\",\n  \"frames\": [\n";
    bool first = true;
    auto add = [&](const std::string& scene, int frame, int w, int h) {
        RenderOptions o;
        o.width = w;
        o.height = h;
        o.frame = frame;
        RenderOutput r = render_scene(scene, o);
        const std::string file = scene + "-" + std::to_string(frame) + ".png";
        if (!write_file(dir + "/" + file, encode_png(r.image))) throw std::runtime_error("cannot write into " + dir);
        if (!first) json += ",\n";
        first = false;
        json += "    {\"scene\": \"" + scene + "\", \"frame\": " + std::to_string(frame) + ", \"file\": \"" + file +
                "\", \"width\": " + std::to_string(w) + ", \"height\": " + std::to_string(h) +
                ", \"stats\": " + stats_json(r.stats) + "}";
        std::printf("recorded %s\n", file.c_str());
    };
    for (int f = 0; f < 8; ++f) add("cube", f, 480, 270);
    add("terrain", 0, 640, 360);
    add("terrain", 6, 640, 360);
    add("courtyard", 0, 640, 360);
    json += "\n  ]\n}\n";
    if (!write_file(dir + "/stats.json", std::vector<uint8_t>(json.begin(), json.end())))
        throw std::runtime_error("cannot write stats.json");
    return 0;
}

int cmd_bench(int argc, char** argv) {
    int runs = 3;
    for (int i = 2; i < argc; ++i)
        if (std::strcmp(argv[i], "--runs") == 0) runs = std::max(1, int_arg(i, argc, argv));
    std::printf("%-10s %3s %9s %9s %9s %9s %9s %9s\n", "scene", "thr", "vertex", "clip", "bin", "raster", "resolve", "total");
    for (const std::string& scene : scene_names())
        for (int threads : {1, 2, 4}) {
            std::vector<FrameStats> all;
            for (int r = 0; r < runs; ++r) {
                RenderOptions o;
                o.threads = threads;
                all.push_back(render_scene(scene, o).stats);
            }
            auto total = [](const FrameStats& s) { return s.vertex_ms + s.clip_ms + s.bin_ms + s.raster_ms + s.resolve_ms; };
            std::sort(all.begin(), all.end(), [&](const FrameStats& a, const FrameStats& b) { return total(a) < total(b); });
            const FrameStats& m = all[all.size() / 2];  // median run by total time
            std::printf("%-10s %3d %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f\n", scene.c_str(), threads, m.vertex_ms, m.clip_ms,
                        m.bin_ms, m.raster_ms, m.resolve_ms, total(m));
        }
    std::printf("(640x360, 4x MSAA, median of %d runs, milliseconds)\n", runs);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    const std::string cmd = argv[1];
    try {
        if (cmd == "render") return cmd_render(argc, argv);
        if (cmd == "record") return cmd_record(argc, argv);
        if (cmd == "bench") return cmd_bench(argc, argv);
        if (cmd == "dump-shader") {
            if (argc < 3) { usage(); return 2; }
            for (const auto& [name, prog] : scene_programs(argv[2])) {
                std::printf("== %s vertex shader (%zu instructions, %d registers)\n%s", name.c_str(), prog->vs.code.size(),
                            prog->vs.num_regs, prog->vs.disassemble().c_str());
                std::printf("== %s fragment shader (%zu instructions, %d registers)\n%s", name.c_str(), prog->fs.code.size(),
                            prog->fs.num_regs, prog->fs.disassemble().c_str());
            }
            return 0;
        }
        if (cmd == "ascii") {
            if (argc < 3) { usage(); return 2; }
            std::vector<uint8_t> bytes;
            Image8 img;
            std::string err;
            if (!read_file(argv[2], bytes) || !decode_png(bytes, img, &err))
                throw std::runtime_error(std::string("cannot read PNG ") + argv[2] + " " + err);
            print_ascii(img, argc > 3 ? std::atoi(argv[3]) : 100);
            return 0;
        }
        if (cmd == "fixture") {
            std::fputs(coverage_fixture_json().c_str(), stdout);
            return 0;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "glazework: %s\n", e.what());
        return 1;
    }
    usage();
    return 2;
}
