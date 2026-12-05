#include "png.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gw {

uint32_t crc32(const uint8_t* data, size_t n, uint32_t crc) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320U ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

uint32_t adler32(const uint8_t* data, size_t n) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) {
        a = (a + data[i]) % 65521U;
        b = (b + a) % 65521U;
    }
    return (b << 16) | a;
}

namespace {

struct BitWriter {
    std::vector<uint8_t>& out;
    uint32_t acc = 0;
    int count = 0;
    explicit BitWriter(std::vector<uint8_t>& o) : out(o) {}
    void put(uint32_t bits, int n) {  // LSB-first
        acc |= bits << count;
        count += n;
        while (count >= 8) {
            out.push_back(uint8_t(acc & 0xFF));
            acc >>= 8;
            count -= 8;
        }
    }
    void put_huff(uint32_t code, int n) {  // Huffman codes go MSB-first
        uint32_t rev = 0;
        for (int i = 0; i < n; ++i) rev |= ((code >> i) & 1U) << (n - 1 - i);
        put(rev, n);
    }
    void flush() {
        if (count > 0) out.push_back(uint8_t(acc & 0xFF));
        acc = 0;
        count = 0;
    }
};

const uint16_t kLenBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                               35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                               3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const uint16_t kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
                                193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
                                6145, 8193, 12289, 16385, 24577};
const uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

void put_fixed_literal(BitWriter& bw, int sym) {
    if (sym < 144) bw.put_huff(0x30 + sym, 8);
    else if (sym < 256) bw.put_huff(0x190 + (sym - 144), 9);
    else if (sym < 280) bw.put_huff(sym - 256, 7);
    else bw.put_huff(0xC0 + (sym - 280), 8);
}

void put_match(BitWriter& bw, int len, int dist) {
    int li = 28;
    while (kLenBase[li] > len) --li;
    put_fixed_literal(bw, 257 + li);
    if (kLenExtra[li]) bw.put(uint32_t(len - kLenBase[li]), kLenExtra[li]);
    int di = 29;
    while (kDistBase[di] > dist) --di;
    bw.put_huff(uint32_t(di), 5);
    if (kDistExtra[di]) bw.put(uint32_t(dist - kDistBase[di]), kDistExtra[di]);
}

// Greedy LZ77 with hash chains, emitted as one fixed-Huffman block.
void deflate_fixed(const std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    BitWriter bw(out);
    bw.put(1, 1);  // BFINAL
    bw.put(1, 2);  // BTYPE = fixed Huffman
    const int kWindow = 32768, kHashBits = 15, kMaxChain = 48;
    std::vector<int> head(1 << kHashBits, -1), prev(in.size(), -1);
    auto hash3 = [&](size_t i) {
        uint32_t v = uint32_t(in[i]) | (uint32_t(in[i + 1]) << 8) | (uint32_t(in[i + 2]) << 16);
        return (v * 2654435761U) >> (32 - kHashBits);
    };
    auto insert = [&](size_t i) {
        if (i + 2 >= in.size()) return;
        uint32_t h = hash3(i);
        prev[i] = head[h];
        head[h] = int(i);
    };
    size_t i = 0;
    const size_t n = in.size();
    while (i < n) {
        int best_len = 0, best_dist = 0;
        if (i + 2 < n) {
            int cand = head[hash3(i)];
            int chain = 0;
            while (cand >= 0 && int(i) - cand <= kWindow && chain++ < kMaxChain) {
                int len = 0;
                const int max_len = int(n - i < 258 ? n - i : 258);
                while (len < max_len && in[size_t(cand) + size_t(len)] == in[i + size_t(len)]) ++len;
                if (len > best_len) {
                    best_len = len;
                    best_dist = int(i) - cand;
                    if (len == max_len) break;
                }
                cand = prev[size_t(cand)];
            }
        }
        if (best_len >= 3) {
            put_match(bw, best_len, best_dist);
            for (int k = 0; k < best_len; ++k) insert(i + size_t(k));
            i += size_t(best_len);
        } else {
            put_fixed_literal(bw, in[i]);
            insert(i);
            ++i;
        }
    }
    put_fixed_literal(bw, 256);
    bw.flush();
}

void deflate_stored(const std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    size_t pos = 0;
    do {
        size_t len = in.size() - pos;
        if (len > 65535) len = 65535;
        const bool final = pos + len == in.size();
        out.push_back(final ? 1 : 0);
        out.push_back(uint8_t(len & 0xFF));
        out.push_back(uint8_t(len >> 8));
        out.push_back(uint8_t(~len & 0xFF));
        out.push_back(uint8_t((~len >> 8) & 0xFF));
        out.insert(out.end(), in.begin() + long(pos), in.begin() + long(pos + len));
        pos += len;
    } while (pos < in.size());
}

// ---- inflate ----
struct BitReader {
    const uint8_t* p;
    size_t n, pos = 0;
    uint32_t acc = 0;
    int count = 0;
    bool bad = false;
    uint32_t bits(int k) {
        while (count < k) {
            if (pos >= n) { bad = true; return 0; }
            acc |= uint32_t(p[pos++]) << count;
            count += 8;
        }
        uint32_t v = acc & ((1U << k) - 1U);
        acc >>= k;
        count -= k;
        return v;
    }
    void align() { acc = 0; count = 0; }
};

struct Huffman {
    uint16_t counts[16] = {};
    uint16_t symbols[320] = {};
    bool build(const uint8_t* lengths, int n) {
        std::memset(counts, 0, sizeof counts);
        for (int i = 0; i < n; ++i) counts[lengths[i]]++;
        counts[0] = 0;
        uint16_t offs[16] = {};
        for (int i = 1; i < 16; ++i) offs[i] = uint16_t(offs[i - 1] + counts[i - 1]);
        for (int i = 0; i < n; ++i)
            if (lengths[i]) symbols[offs[lengths[i]]++] = uint16_t(i);
        return true;
    }
    int decode(BitReader& br) const {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len < 16; ++len) {
            code |= int(br.bits(1));
            if (br.bad) return -1;
            int count = counts[len];
            if (code - count < first) return symbols[index + (code - first)];
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        return -1;
    }
};

bool inflate_block(BitReader& br, std::vector<uint8_t>& out, const Huffman& lit, const Huffman& dist) {
    for (;;) {
        int sym = lit.decode(br);
        if (sym < 0) return false;
        if (sym < 256) { out.push_back(uint8_t(sym)); continue; }
        if (sym == 256) return true;
        sym -= 257;
        if (sym >= 29) return false;
        int len = kLenBase[sym] + int(br.bits(kLenExtra[sym]));
        int ds = dist.decode(br);
        if (ds < 0 || ds >= 30) return false;
        size_t d = size_t(kDistBase[ds]) + br.bits(kDistExtra[ds]);
        if (br.bad || d > out.size()) return false;
        size_t start = out.size() - d;
        for (int k = 0; k < len; ++k) out.push_back(out[start + size_t(k)]);
    }
}

}  // namespace

std::vector<uint8_t> zlib_compress(const std::vector<uint8_t>& raw, PngMode mode) {
    std::vector<uint8_t> out = {0x78, 0x01};
    if (mode == PngMode::Stored) deflate_stored(raw, out);
    else deflate_fixed(raw, out);
    uint32_t a = adler32(raw.data(), raw.size());
    for (int s = 24; s >= 0; s -= 8) out.push_back(uint8_t(a >> s));
    return out;
}

bool zlib_decompress(const uint8_t* data, size_t n, std::vector<uint8_t>& out) {
    if (n < 6 || (data[0] & 0x0F) != 8 || ((data[0] << 8) | data[1]) % 31 != 0) return false;
    BitReader br{data + 2, n - 6};
    int final = 0;
    do {
        final = int(br.bits(1));
        int type = int(br.bits(2));
        if (br.bad) return false;
        if (type == 0) {
            br.align();
            if (br.pos + 4 > br.n) return false;
            uint32_t len = br.p[br.pos] | (uint32_t(br.p[br.pos + 1]) << 8);
            uint32_t nlen = br.p[br.pos + 2] | (uint32_t(br.p[br.pos + 3]) << 8);
            br.pos += 4;
            if ((len ^ 0xFFFFU) != nlen || br.pos + len > br.n) return false;
            out.insert(out.end(), br.p + br.pos, br.p + br.pos + len);
            br.pos += len;
        } else if (type == 1) {
            uint8_t l[288], d[30];
            for (int i = 0; i < 288; ++i) l[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            for (int i = 0; i < 30; ++i) d[i] = 5;
            Huffman lit, dist;
            lit.build(l, 288);
            dist.build(d, 30);
            if (!inflate_block(br, out, lit, dist)) return false;
        } else if (type == 2) {
            int hlit = int(br.bits(5)) + 257, hdist = int(br.bits(5)) + 1, hclen = int(br.bits(4)) + 4;
            static const int order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            uint8_t cl[19] = {};
            for (int i = 0; i < hclen; ++i) cl[order[i]] = uint8_t(br.bits(3));
            Huffman clh;
            clh.build(cl, 19);
            uint8_t lens[320] = {};
            int idx = 0;
            while (idx < hlit + hdist) {
                int sym = clh.decode(br);
                if (sym < 0) return false;
                if (sym < 16) { lens[idx++] = uint8_t(sym); continue; }
                int rep = 0;
                uint8_t val = 0;
                if (sym == 16) {
                    if (idx == 0) return false;
                    val = lens[idx - 1];
                    rep = 3 + int(br.bits(2));
                } else if (sym == 17) rep = 3 + int(br.bits(3));
                else rep = 11 + int(br.bits(7));
                if (idx + rep > hlit + hdist) return false;
                while (rep--) lens[idx++] = val;
            }
            Huffman lit, dist;
            lit.build(lens, hlit);
            dist.build(lens + hlit, hdist);
            if (!inflate_block(br, out, lit, dist)) return false;
        } else {
            return false;
        }
    } while (!final);
    const uint8_t* t = data + n - 4;
    uint32_t want = (uint32_t(t[0]) << 24) | (uint32_t(t[1]) << 16) | (uint32_t(t[2]) << 8) | t[3];
    return want == adler32(out.data(), out.size());
}

namespace {
void put_be32(std::vector<uint8_t>& v, uint32_t x) {
    for (int s = 24; s >= 0; s -= 8) v.push_back(uint8_t(x >> s));
}
void put_chunk(std::vector<uint8_t>& png, const char* type, const std::vector<uint8_t>& data) {
    put_be32(png, uint32_t(data.size()));
    size_t start = png.size();
    png.insert(png.end(), type, type + 4);
    png.insert(png.end(), data.begin(), data.end());
    put_be32(png, crc32(png.data() + start, png.size() - start));
}
int paeth(int a, int b, int c) {
    int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    return pb <= pc ? b : c;
}
uint32_t be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
}  // namespace

std::vector<uint8_t> encode_png(const Image8& img, PngMode mode) {
    const int w = img.width, h = img.height, bpp = 4;
    const size_t stride = size_t(w) * bpp;
    std::vector<uint8_t> raw;
    raw.reserve((stride + 1) * size_t(h));
    std::vector<uint8_t> trial(stride);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = &img.rgba[size_t(y) * stride];
        const uint8_t* up = y > 0 ? row - stride : nullptr;
        // Pick the filter with the smallest sum of absolute residuals.
        int best_f = 0;
        long best_cost = -1;
        std::vector<uint8_t> best(stride);
        for (int f = 0; f < 5; ++f) {
            if (mode == PngMode::Stored && f != 0) break;
            long cost = 0;
            for (size_t i = 0; i < stride; ++i) {
                int a = i >= size_t(bpp) ? row[i - bpp] : 0;
                int b = up ? up[i] : 0;
                int c = (up && i >= size_t(bpp)) ? up[i - bpp] : 0;
                int pred = f == 0 ? 0 : f == 1 ? a : f == 2 ? b : f == 3 ? (a + b) / 2 : paeth(a, b, c);
                trial[i] = uint8_t(row[i] - pred);
                cost += std::abs(int(int8_t(trial[i])));
            }
            if (best_cost < 0 || cost < best_cost) {
                best_cost = cost;
                best_f = f;
                best = trial;
            }
        }
        raw.push_back(uint8_t(best_f));
        raw.insert(raw.end(), best.begin(), best.end());
    }
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> ihdr;
    put_be32(ihdr, uint32_t(w));
    put_be32(ihdr, uint32_t(h));
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});  // 8-bit RGBA, no interlace
    put_chunk(png, "IHDR", ihdr);
    put_chunk(png, "IDAT", zlib_compress(raw, mode));
    put_chunk(png, "IEND", {});
    return png;
}

bool decode_png(const std::vector<uint8_t>& f, Image8& out, std::string* err) {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (f.size() < 8 || std::memcmp(f.data(), sig, 8) != 0) return fail("not a PNG");
    size_t pos = 8;
    int w = 0, h = 0, ctype = 0;
    std::vector<uint8_t> idat;
    while (pos + 12 <= f.size()) {
        uint32_t len = be32(&f[pos]);
        if (pos + 12 + len > f.size()) return fail("truncated chunk");
        const uint8_t* type = &f[pos + 4];
        const uint8_t* data = &f[pos + 8];
        if (crc32(type, len + 4) != be32(data + len)) return fail("bad CRC");
        if (std::memcmp(type, "IHDR", 4) == 0) {
            if (len != 13) return fail("bad IHDR length");
            w = int(be32(data));
            h = int(be32(data + 4));
            ctype = data[9];
            if (data[8] != 8 || (ctype != 6 && ctype != 2) || data[12] != 0)
                return fail("only 8-bit RGB/RGBA non-interlaced PNGs are supported");
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), data, data + len);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        pos += 12 + len;
    }
    if (w <= 0 || h <= 0) return fail("missing IHDR");
    std::vector<uint8_t> raw;
    if (!zlib_decompress(idat.data(), idat.size(), raw)) return fail("bad zlib stream");
    const int bpp = ctype == 6 ? 4 : 3;
    const size_t stride = size_t(w) * size_t(bpp);
    if (raw.size() != (stride + 1) * size_t(h)) return fail("bad image data size");
    std::vector<uint8_t> pix(stride * size_t(h));
    for (int y = 0; y < h; ++y) {
        int ft = raw[size_t(y) * (stride + 1)];
        const uint8_t* src = &raw[size_t(y) * (stride + 1) + 1];
        uint8_t* row = &pix[size_t(y) * stride];
        const uint8_t* up = y > 0 ? row - stride : nullptr;
        for (size_t i = 0; i < stride; ++i) {
            int a = i >= size_t(bpp) ? row[i - size_t(bpp)] : 0;
            int b = up ? up[i] : 0;
            int c = (up && i >= size_t(bpp)) ? up[i - size_t(bpp)] : 0;
            int pred = ft == 0 ? 0 : ft == 1 ? a : ft == 2 ? b : ft == 3 ? (a + b) / 2 : paeth(a, b, c);
            if (ft > 4) return fail("bad filter type");
            row[i] = uint8_t(src[i] + pred);
        }
    }
    out.width = w;
    out.height = h;
    out.rgba.resize(size_t(w) * size_t(h) * 4);
    for (size_t p = 0; p < size_t(w) * size_t(h); ++p) {
        for (int c = 0; c < 3; ++c) out.rgba[p * 4 + size_t(c)] = pix[p * size_t(bpp) + size_t(c)];
        out.rgba[p * 4 + 3] = bpp == 4 ? pix[p * 4 + 3] : 255;
    }
    return true;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    bool ok = std::fwrite(bytes.data(), 1, bytes.size(), fp) == bytes.size();
    return std::fclose(fp) == 0 && ok;
}

bool read_file(const std::string& path, std::vector<uint8_t>& bytes) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    bytes.clear();
    uint8_t buf[65536];
    size_t got;
    while ((got = std::fread(buf, 1, sizeof buf, fp)) > 0) bytes.insert(bytes.end(), buf, buf + got);
    std::fclose(fp);
    return true;
}

}  // namespace gw
