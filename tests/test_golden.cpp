// Golden images: each built-in scene rendered at 192x108 (4x MSAA, 4 threads)
// is compared with tests/golden/<scene>.png, which the program generated and
// a human reviewed. Tolerance: the mean absolute channel difference must be
// below 0.5 levels and at most 0.5% of channel values may differ by more than
// 2 levels. Set GLAZE_UPDATE_GOLDEN=1 to rewrite the files.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "png.h"
#include "scenes.h"
#include "test.h"

using namespace gw;

namespace {

void golden(const char* scene, int frame) {
    RenderOptions o;
    o.width = 192;
    o.height = 108;
    o.frame = frame;
    const Image8 img = render_scene(scene, o).image;
    const std::string path = gwtest::source_dir() + "/tests/golden/" + scene + ".png";
    const char* update = std::getenv("GLAZE_UPDATE_GOLDEN");
    if (update && std::string(update) == "1") {
        CHECK_MSG(write_file(path, encode_png(img)), "cannot write %s", path.c_str());
        std::printf("    updated %s\n", path.c_str());
        return;
    }
    std::vector<uint8_t> bytes;
    Image8 ref;
    std::string err;
    if (!read_file(path, bytes) || !decode_png(bytes, ref, &err)) {
        CHECK_MSG(false, "cannot read golden %s %s", path.c_str(), err.c_str());
        return;
    }
    CHECK(ref.width == img.width && ref.height == img.height);
    if (ref.rgba.size() != img.rgba.size()) return;
    double sum = 0;
    size_t over = 0;
    int worst = 0;
    for (size_t i = 0; i < img.rgba.size(); ++i) {
        const int d = std::abs(int(img.rgba[i]) - int(ref.rgba[i]));
        sum += d;
        if (d > 2) ++over;
        worst = std::max(worst, d);
    }
    const double mean = sum / double(img.rgba.size());
    const double frac = double(over) / double(img.rgba.size());
    CHECK_MSG(mean < 0.5 && frac <= 0.005, "%s: mean diff %.3f, %.3f%% over 2 levels, worst %d", scene, mean,
              frac * 100.0, worst);
}

}  // namespace

TEST(golden_cube) { golden("cube", 3); }
TEST(golden_terrain) { golden("terrain", 0); }
TEST(golden_courtyard) { golden("courtyard", 0); }
