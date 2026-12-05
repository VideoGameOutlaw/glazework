# Glazework

Glazework is a GPU-style rasterization pipeline written in dependency-free C++20 that runs entirely on the CPU, from a small shading language down to 4x MSAA resolve.

[Open the live demo](https://videogameoutlaw.github.io/glazework/)

![The procedural courtyard scene, rendered by Glazework at 640x360 with 4x MSAA](web/frames/courtyard-0.png)

> Built by Claude Opus 5.5, published as an experiment.

## Features

- A GLSL-like shading language with vertex and fragment stages: `float`, `vec2/3/4`, `mat4`, `sampler2D`, uniforms, attributes, varyings, `if`/`else`, `for`, `discard`, swizzles and write masks, and built-ins (`dot`, `cross`, `normalize`, `mix`, `clamp`, `smoothstep`, `pow`, `exp`, `sin`, `cos`, `texture`, `textureLod`, `dFdx`, `dFdy` and more). Compile errors carry line and column.
- A register bytecode and interpreter that processes 4 lanes at once: 4 vertices, or one 2x2 pixel quad. Divergent control flow uses an execution-mask stack, as on a GPU.
- Vertex fetch, Sutherland-Hodgman clipping against all six frustum planes in homogeneous space, perspective divide, viewport transform and back-face culling.
- Tile-binned rasterization with integer edge functions, 8 bits of sub-pixel precision and the D3D/GL top-left fill rule.
- Perspective-correct varyings, a 32-bit float depth buffer, 4x MSAA with a box resolve, alpha and additive blending.
- Mipmapped textures with nearest, bilinear, bilinear-mip-nearest and trilinear filtering; the LOD comes from 2x2 quad derivatives.
- Multithreaded tile rendering (default 4 threads). Output is bit-identical for any thread count or tile size.
- Three procedural scenes: a textured spinning cube, a terrain with fog and alpha-blended water, and a Sponza-like courtyard. PNG output uses its own zlib encoder (stored blocks or LZ77 with fixed Huffman codes), and every frame prints a per-stage time breakdown.
- A test suite that checks known answers, a script that plants eight realistic bugs and confirms the tests catch each one, and a static web page with the recorded frames and an interactive fill-rule explainer.

## How it works

**Shaders.** A recursive-descent parser builds an AST. The code generator gives every value a register that holds a vec4 for each of 4 lanes, stored as `[component][lane]`. Temporaries are allocated above a watermark that resets after each statement. Built-ins are lowered to a small set of opcodes: `normalize(v)` becomes `dot`, `rsq`, `mul`, and `pow(a, b)` becomes `exp2(log2(a) * b)`. Constants are placed after the last temporary. The interpreter runs each opcode as a plain loop over components and lanes, so compilers can vectorise it without intrinsics. `if`, `else` and `for` push and pop an execution mask, and a loop exits once no lane is active. `discard` demotes a lane: it keeps running as a helper lane so the quad's derivatives stay valid, but writes no output. Outputs, locals and temporaries start at 0 in every run, so a value written only in a divergent branch never leaks in from the previous quad. Shader source nested deeper than 200 levels, or with more than 64 nested `if`/`for`, is a compile error with a position. `glazework dump-shader courtyard` prints the bytecode.

**Geometry.** Vertices are shaded in chunks of 256 spread across threads. Each triangle is tested against the six planes `-w <= x, y, z <= w`. Triangles fully inside skip clipping, triangles fully outside one plane are dropped, and the rest are clipped polygon by polygon. Each intersection is computed from the inside vertex towards the outside vertex, so two triangles that share a clipped edge get bit-identical new vertices. The clipped polygon is fanned into triangles. Vertices are divided by w, mapped to window space (y down) and snapped to 1/256 pixel. A triangle with a NaN or infinite clip-space position is dropped.

**Rasterization.** After snapping, every triangle is reordered to have positive area. Edge `i` gets an integer edge function `E(x, y) = dx·(y − y0) − dy·(x − x0)`. A sample is covered when `E + bias >= 0` for all three edges. The bias is 0 for top edges (horizontal, running right) and left edges (running up), and −1 otherwise. That is the top-left rule: a sample exactly on a shared edge belongs to exactly one triangle. The binner puts each triangle into every 32x32 tile its bounding box touches, except tiles where one edge function, evaluated at the tile corner that maximises it, proves the whole tile is outside. Worker threads take tiles from an atomic counter. A tile belongs to one thread and is drawn in submission order, so the image never depends on scheduling.

**Fragments.** Inside a tile, the rasterizer walks 2x2 quads and evaluates the edge functions at every sample (1 or 4 per pixel, using the standard D3D 4x pattern). A quad with any covered sample is shaded once per pixel, including helper pixels outside the triangle, because the derivatives need them. Barycentrics come from the edge functions in double precision. Varyings are interpolated as `Σ bᵢ·aᵢ/wᵢ / Σ bᵢ/wᵢ`. Depth is affine in screen space and is computed per sample. Shaders without `discard` run an early depth test. Covered samples that pass the depth test are blended into a float colour buffer. The resolve averages the samples of each pixel; conversion to 8 bits clamps to [0, 1] and turns NaN into 0.

**Textures.** Mip levels are 2x2 box-filtered. In the fragment stage, `texture()` takes coarse derivatives from the quad's lanes and computes `λ = log2(max(|∂uv/∂x|, |∂uv/∂y|))` in level-0 texels. Trilinear filtering blends bilinear samples from `floor(λ)` and the next level.

**Determinism.** Everything compiles with `-ffp-contract=off`. `sin`, `cos`, `exp2` and `log2` are implemented with plain IEEE arithmetic (the platform libm is never used), so images do not depend on the C library. On the development machine, an unoptimised `-O0` build on 4 threads and the Release build on 3 threads produce byte-identical PNGs for all three scenes.

## Build, test, run

You need a C++20 compiler and CMake 3.16 or newer.

```sh
sh scripts/build.sh                 # configure, build, run the tests
sh scripts/planted_bugs.sh          # plant 8 bugs one at a time, check each is caught
```

Build output goes to `$BUILD_DIR` (default `${TMPDIR:-/tmp}/glazework-build`).

```sh
B=${TMPDIR:-/tmp}/glazework-build
$B/glazework render courtyard --width 640 --height 360 --msaa 4 --threads 4 --out courtyard.png
$B/glazework render cube --frame 3 --stored --ascii   # zlib stored blocks, text preview
$B/glazework bench --runs 3                           # 1, 2 and 4 threads, per-stage
$B/glazework dump-shader terrain                      # compiled bytecode
$B/glazework record web/frames                        # regenerate the page frames + stats.json
```

The web page needs Node 22.18 or newer and has no dependencies:

```sh
node --test web/test/raster.test.ts   # TypeScript edge maths vs the C++ fixture
node web/build.mjs                    # writes web/dist
cd web && npm install && npm run e2e -- http://127.0.0.1:8765/   # optional browser check (Playwright), page served from web/dist
```

Emscripten was not available, so the page does not run the renderer. It shows frames recorded by `glazework record`, their stage timings and counters, and a Canvas 2D explainer. The explainer runs the same snapping, edge-function and top-left logic in TypeScript, and a test checks it against coverage masks produced by the C++ pipeline (`glazework fixture`).

## What the tests check

- **Watertightness:** a jittered full-screen mesh, with a third of its vertices on pixel centres, covers every sample exactly once at 1x and 4x, on 1 or 4 threads. A 16-spoke fan through a pixel centre matches an independent point-in-polygon test.
- **Fill rule:** a rectangle whose edges run through pixel centres covers exactly the expected 2x2 pixels, whichever diagonal splits it. Single top, bottom, left and right edges own or skip their tie pixels as the rule says.
- **Clipping:** the total window-space area after clipping matches an independent reference. The reference clips against the screen rectangle in double precision, or against the near and far planes in view space before projecting.
- **Perspective-correct interpolation:** a receding floor outputs its interpolated world position, which must match an analytic ray/plane intersection at every pixel centre within 0.2%.
- **Mip selection:** derivatives of exactly 2^k texels give LOD k. End to end, mip levels filled with red = level/10 read back the expected LOD (0, 1.5, 2, 4, nearest-mip rounding).
- **MSAA:** for an exactly representable edge, each resolved pixel equals the fraction of its 4 sample positions below the line. The mean error against the exact area coverage is under 0.01.
- **Depth, blending, culling:** interpenetrating planes resolve correctly in either draw order. Alpha, additive and opaque blending give exact values, and back and front culling behave as specified.
- **Determinism:** every scene renders bit-identically with 1 and 4 threads, and coverage is identical across tile sizes 8 to 64.
- **Shaders and PNG:** results of arithmetic, divergent loops and branches, discard, derivatives, texture fetches and compile-error positions. CRC-32 and Adler-32 check against known vectors, the inflater decodes a real zlib dynamic-Huffman stream, and PNGs round-trip.
- **Robustness:** non-finite vertex positions, NaN colours and NaN maths, texture coordinates beyond `INT_MAX` texels, malformed numbers, 100000-deep nesting, a truncated PNG header, outputs written only in a divergent branch (identical for 1 or 4 threads and tile sizes 16 or 32), opaque scene frames, and terrain shading normals that must match the cross product of the displaced surface. CI also runs the whole suite under AddressSanitizer and UndefinedBehaviorSanitizer.
- **Golden images:** `tests/golden/*.png` hold the three scenes at 192x108. They were generated by the program and reviewed: I can't view images directly, so I checked them through text previews and per-region colour averages. The tolerance: mean absolute channel difference below 0.5 levels, and at most 0.5% of channel values more than 2 levels off. Regenerate them with `GLAZE_UPDATE_GOLDEN=1`.

The planted bugs are: a wrong top-left tie, missing perspective correction, a skipped near plane, an LOD one level off, an MSAA resolve that reads the wrong samples, an inclusive tile clamp, an `else` that re-enables the lanes that took the `if` branch, and a VM that keeps scratch registers from the previous quad. Each one makes its named test fail.

## Measured performance

Output of `glazework bench --runs 3` on the development machine: x86-64 macOS, Apple clang 17, `-O3` via CMake Release, 640x360 with 4x MSAA, median of 5 runs, total in milliseconds. The machine was busy with other work during the run (load average 9 to 13), so treat these as rough.

| scene     | 1 thread | 2 threads | 4 threads |
|-----------|---------:|----------:|----------:|
| cube      | 201      | 104       | 54        |
| terrain   | 522      | 276       | 145       |
| courtyard | 358      | 190       | 103       |

Raster plus fragment shading accounts for over 90% of the time in every scene.

## Limitations

- The shader interpreter is a plain switch loop with no JIT and no real SIMD, so a 640x360 frame with 4x MSAA takes about 0.1 s on 4 threads.
- The language has no user functions, arrays, `while`, `break`, `continue` or `return`, and no integer type (`int` is stored as a float). Comparisons only work on scalars.
- Only triangle lists. No guard band (everything is clipped geometrically), no scissor, no stencil, no centroid sampling, no per-sample shading, no anisotropic filtering (the LOD uses the longer of the two derivative vectors, as OpenGL does, so surfaces at grazing angles blur).
- There is no sRGB handling anywhere. Textures, lighting, blending, mip generation and the MSAA resolve all work directly on the stored 0..1 values, and the PNG is written without a colour-space chunk, so lighting and edge antialiasing happen in gamma space rather than linear light.
- Mip levels of non-power-of-two textures are box-filtered with the last odd row or column dropped (every built-in texture is a power of two).
- A render target keeps a float RGBA colour and a float depth per sample: about 5.4 GB at the 8192x8192 limit with 4x MSAA.
- Fragment shading is once per pixel at the pixel centre; MSAA only multiplies coverage and depth.
- Clipping and setup run on one thread, which costs a little on the terrain scene.
- Golden images have only been generated and compared on macOS x86-64 with Apple clang. No g++ was available on the development machine, so the libstdc++ build is checked only by an include audit and by CI (g++ and clang on Ubuntu, clang on macOS arm64). The libm-free maths and `-ffp-contract=off` should keep those within the tolerance, but CI is the first real check.
- The web page shows recorded frames and does not render anything live; no WebGL is used anywhere.

## License

MIT, see [LICENSE](LICENSE).
