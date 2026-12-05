// PNG encoding (zlib stored blocks or LZ77 + fixed-Huffman deflate) and a
// small inflate-based PNG decoder used to read golden images back.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gw {

struct Image8 {
    int width = 0, height = 0;
    std::vector<uint8_t> rgba;  // width * height * 4
};

enum class PngMode { Stored, Deflate };

uint32_t crc32(const uint8_t* data, size_t n, uint32_t crc = 0);
uint32_t adler32(const uint8_t* data, size_t n);

std::vector<uint8_t> zlib_compress(const std::vector<uint8_t>& raw, PngMode mode);
// Returns false on malformed input. Supports stored, fixed and dynamic blocks.
bool zlib_decompress(const uint8_t* data, size_t n, std::vector<uint8_t>& out);

std::vector<uint8_t> encode_png(const Image8& img, PngMode mode = PngMode::Deflate);
bool decode_png(const std::vector<uint8_t>& file, Image8& out, std::string* err = nullptr);

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes);
bool read_file(const std::string& path, std::vector<uint8_t>& bytes);

}  // namespace gw
