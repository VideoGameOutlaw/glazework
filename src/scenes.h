// Built-in scenes rendered by the CLI, the golden-image tests and the web page.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pipeline.h"

namespace gw {

struct RenderOptions {
    int width = 640, height = 360;
    int samples = 4;
    int threads = 4;
    int frame = 0;  // animation frame (cube rotation, terrain camera path)
};

struct RenderOutput {
    Image8 image;
    FrameStats stats;
};

const std::vector<std::string>& scene_names();
// Throws std::runtime_error for an unknown scene.
RenderOutput render_scene(const std::string& name, const RenderOptions& opt);
// The shader programs a scene uses, for `glazework dump-shader`.
std::vector<std::pair<std::string, std::shared_ptr<ShaderProgram>>> scene_programs(const std::string& name);

}  // namespace gw
