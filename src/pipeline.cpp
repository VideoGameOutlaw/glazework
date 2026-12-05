// Renderer orchestration: vertex stage, triangle setup, binning, threading,
// render targets and program linking.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>

#include "pipeline_internal.h"

namespace gw {

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

void parallel_for(int threads, int n, const std::function<void(int, int)>& fn) {
    if (n <= 0) return;
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) {
        for (int i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    std::atomic<int> next{0};
    auto work = [&](int worker) {
        for (int i = next.fetch_add(1); i < n; i = next.fetch_add(1)) fn(i, worker);
    };
    std::vector<std::thread> pool;
    pool.reserve(size_t(threads - 1));
    for (int t = 1; t < threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (std::thread& th : pool) th.join();
}

// ---------------------------------------------------------------- programs --

std::shared_ptr<ShaderProgram> ShaderProgram::build(const std::string& vs_src, const std::string& fs_src) {
    CompileResult v = compile_shader(vs_src, Stage::Vertex);
    if (!v.ok) throw std::runtime_error("vertex shader: " + v.error);
    CompileResult f = compile_shader(fs_src, Stage::Fragment);
    if (!f.ok) throw std::runtime_error("fragment shader: " + f.error);
    auto p = std::make_shared<ShaderProgram>();
    p->vs = std::move(v.program);
    p->fs = std::move(f.program);
    for (const Binding& in : p->fs.inputs) {
        const Binding* out = nullptr;
        for (const Binding& o : p->vs.outputs)
            if (o.name == in.name) out = &o;
        if (!out) throw std::runtime_error("link: fragment input '" + in.name + "' is not written by the vertex shader");
        if (out->type != in.type) throw std::runtime_error("link: varying '" + in.name + "' has different types");
        const int w = type_width(in.type);
        p->varyings.push_back({in.name, out->reg, in.reg, w, p->num_varying_floats});
        p->num_varying_floats += w;
    }
    if (p->num_varying_floats > kMaxVaryings) throw std::runtime_error("link: too many varyings");
    return p;
}

// ----------------------------------------------------------- render target --

RenderTarget::RenderTarget(int width, int height, int samples)
    : w_(width), h_(height), s_(samples == 4 ? 4 : 1) {
    color_.resize(size_t(w_) * size_t(h_) * size_t(s_));
    depth_.resize(color_.size());
    clear({0, 0, 0, 1});
}

void RenderTarget::clear(vec4 color, float depth) {
    std::fill(color_.begin(), color_.end(), color);
    std::fill(depth_.begin(), depth_.end(), depth);
}

std::vector<vec4> RenderTarget::resolve() const {
    std::vector<vec4> out(size_t(w_) * size_t(h_));
    const float inv = 1.0f / float(s_);
    for (int y = 0; y < h_; ++y)
        for (int x = 0; x < w_; ++x) {
            vec4 sum(0, 0, 0, 0);
            for (int s = 0; s < s_; ++s) sum = sum + color_[index(x, y, s)];
            out[size_t(y) * size_t(w_) + size_t(x)] = sum * inv;
        }
    return out;
}

Image8 RenderTarget::resolve8() const {
    std::vector<vec4> px = resolve();
    Image8 img;
    img.width = w_;
    img.height = h_;
    img.rgba.resize(px.size() * 4);
    for (size_t i = 0; i < px.size(); ++i)
        for (int c = 0; c < 4; ++c) {
            // NaN (e.g. 0/0 in a shader) becomes 0 instead of an undefined
            // float-to-integer conversion.
            const float v = px[i][c] > 0.0f ? clampf(px[i][c], 0.0f, 1.0f) : 0.0f;
            img.rgba[i * 4 + size_t(c)] = uint8_t(std::floor(v * 255.0f + 0.5f));
        }
    return img;
}

// ---------------------------------------------------------------- renderer --

Renderer::Renderer(int threads, int tile_size)
    : threads_(std::clamp(threads, 1, 64)), tile_(std::max(8, tile_size & ~1)) {}

Renderer::~Renderer() = default;

void Renderer::begin(RenderTarget* target) {
    rt_ = target;
    stats_ = FrameStats{};
    stats_.threads = threads_;
    tris_.clear();
    varying_pool_.clear();
    draws_.clear();
}

namespace {
std::vector<float> flatten_uniforms(const Program& p, const UniformSet& u, const Texture** textures) {
    UniformLayout layout(p);
    std::vector<float> data(size_t(layout.size), 0.0f);
    for (const Binding& b : p.uniforms) {
        if (b.type == Type::Sampler) {
            auto it = u.textures.find(b.name);
            if (b.unit < kMaxSamplers) textures[b.unit] = it == u.textures.end() ? nullptr : it->second;
            continue;
        }
        auto it = u.values.find(b.name);
        if (it == u.values.end()) continue;
        const int off = layout.offset(b.name);
        const size_t w = std::min(size_t(type_width(b.type)), it->second.size());
        std::copy(it->second.begin(), it->second.begin() + long(w), data.begin() + off);
    }
    return data;
}
}  // namespace

void Renderer::draw(const DrawCall& call) {
    if (!rt_ || !call.program || !call.mesh) throw std::runtime_error("draw: missing target, program or mesh");
    const ShaderProgram& prog = *call.program;
    const Mesh& mesh = *call.mesh;
    const Program& vs = prog.vs;
    if (vs.num_samplers > kMaxSamplers || prog.fs.num_samplers > kMaxSamplers)
        throw std::runtime_error("draw: too many samplers");
    stats_.draws++;

    auto rec = std::make_unique<DrawRecord>();
    rec->program = call.program;
    rec->state = call.state;
    rec->fs_uniforms = flatten_uniforms(prog.fs, call.uniforms, rec->fs_textures);
    const Texture* vs_textures[kMaxSamplers] = {};
    const std::vector<float> vs_uniforms = flatten_uniforms(vs, call.uniforms, vs_textures);

    // Vertex fetch: map VS inputs to mesh attributes.
    struct Fetch { int reg, width, offset; };
    std::vector<Fetch> fetch;
    for (const Binding& in : vs.inputs) {
        int off = -1;
        for (const auto& a : mesh.attributes)
            if (a.name == in.name) off = a.offset;
        if (off < 0) throw std::runtime_error("draw: mesh has no attribute '" + in.name + "'");
        fetch.push_back({in.reg, type_width(in.type), off});
    }

    // Vertex shading, 4 vertices per VM run, chunks distributed over threads.
    const int nvar = prog.num_varying_floats;
    const int vstride = 4 + nvar;
    const int nverts = mesh.vertex_count();
    std::vector<float> post(size_t(nverts) * size_t(vstride));
    auto t0 = std::chrono::steady_clock::now();
    constexpr int kChunk = 256;
    const int chunks = (nverts + kChunk - 1) / kChunk;
    std::vector<ShaderVM> vms(static_cast<size_t>(threads_));
    std::vector<char> bound(static_cast<size_t>(threads_), 0);
    parallel_for(threads_, chunks, [&](int chunk, int worker) {
        ShaderVM& vm = vms[size_t(worker)];
        if (!bound[size_t(worker)]) {
            vm.bind(&vs, vs_uniforms, vs_textures);
            bound[size_t(worker)] = 1;
        }
        const int end = std::min(nverts, (chunk + 1) * kChunk);
        for (int base = chunk * kChunk; base < end; base += 4) {
            const int count = std::min(4, end - base);
            for (int l = 0; l < count; ++l) {
                const float* src = &mesh.vertices[size_t(base + l) * size_t(mesh.stride)];
                for (const Fetch& f : fetch)
                    for (int c = 0; c < f.width; ++c) vm.reg(f.reg).v[c][l] = src[f.offset + c];
            }
            vm.run(uint8_t((1U << count) - 1U), false);
            for (int l = 0; l < count; ++l) {
                float* dst = &post[size_t(base + l) * size_t(vstride)];
                for (int c = 0; c < 4; ++c) dst[c] = vm.reg(vs.position_reg).v[c][l];
                for (const auto& v : prog.varyings)
                    for (int c = 0; c < v.width; ++c) dst[4 + v.offset + c] = vm.reg(v.vs_reg).v[c][l];
            }
        }
    });
    for (const ShaderVM& vm : vms)
        if (vm.error()) throw std::runtime_error("draw: vertex shader exceeded the loop limit");
    stats_.vertices_shaded += uint64_t(nverts);
    stats_.vertex_ms += ms_since(t0);

    // Primitive assembly, clipping and setup (sequential: keeps API order).
    t0 = std::chrono::steady_clock::now();
    SetupContext ctx{rt_->width(), rt_->height(), call.state.cull, uint32_t(draws_.size()), nvar,
                     &tris_, &varying_pool_, &stats_};
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const uint32_t a = mesh.indices[i], b = mesh.indices[i + 1], c = mesh.indices[i + 2];
        if (a >= uint32_t(nverts) || b >= uint32_t(nverts) || c >= uint32_t(nverts))
            throw std::runtime_error("draw: index out of range");
        stats_.triangles_in++;
        clip_and_setup(&post[size_t(a) * size_t(vstride)], &post[size_t(b) * size_t(vstride)],
                       &post[size_t(c) * size_t(vstride)], ctx);
    }
    stats_.clip_ms += ms_since(t0);
    draws_.push_back(std::move(rec));
}

void Renderer::finish() {
    if (!rt_) return;
    const int W = rt_->width(), H = rt_->height();
    const int tiles_x = (W + tile_ - 1) / tile_, tiles_y = (H + tile_ - 1) / tile_;
    const int ntiles = tiles_x * tiles_y;
    stats_.tiles = ntiles;

    // Binning: each triangle goes to every tile its bounding box touches,
    // unless one edge function proves the tile rectangle is entirely outside.
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> bins(static_cast<size_t>(ntiles));
    for (uint32_t i = 0; i < uint32_t(tris_.size()); ++i) {
        const ScreenTri& t = tris_[i];
        for (int ty = t.miny / tile_; ty <= t.maxy / tile_; ++ty)
            for (int tx = t.minx / tile_; tx <= t.maxx / tile_; ++tx) {
                const int64_t X0 = int64_t(tx) * tile_ * kSubpixel, X1 = int64_t(tx + 1) * tile_ * kSubpixel;
                const int64_t Y0 = int64_t(ty) * tile_ * kSubpixel, Y1 = int64_t(ty + 1) * tile_ * kSubpixel;
                bool outside = false;
                for (int e = 0; e < 3 && !outside; ++e) {
                    // The corner that maximises this edge function.
                    const int64_t cx = t.dy[e] > 0 ? X0 : X1;
                    const int64_t cy = t.dx[e] > 0 ? Y1 : Y0;
                    if (edge_eval(t, e, cx, cy) + t.bias[e] < 0) outside = true;
                }
                if (outside) continue;
                bins[size_t(ty * tiles_x + tx)].push_back(i);
                stats_.bin_entries++;
            }
    }
    stats_.bin_ms = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    std::vector<TileWorker> workers(static_cast<size_t>(threads_));
    parallel_for(threads_, ntiles, [&](int tile, int worker) {
        if (!bins[size_t(tile)].empty()) raster_tile(tile, bins[size_t(tile)], workers[size_t(worker)]);
    });
    for (const TileWorker& w : workers) {
        if (w.vm.error()) throw std::runtime_error("finish: fragment shader exceeded the loop limit");
        stats_.quads_shaded += w.quads;
        stats_.samples_written += w.samples;
    }
    stats_.raster_ms = ms_since(t0);
    rt_ = nullptr;
}

}  // namespace gw
