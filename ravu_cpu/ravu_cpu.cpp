// ravu_cpu - CPU port of the RAVU-Zoom-AR (r3, luma) upscaling shader.
//
// Copyright (C) 2026 Video Upscaler contributors.
// Derived from "ravu-zoom-ar-r3.hook" of mpv-prescalers by bjin
// (https://github.com/bjin/mpv-prescalers, commit b3f0a59d68f33b7162051ea5970a5169558f0ea2),
// licensed under the GNU Lesser General Public License v3.0 or later. This file is under the
// same license (see ravu_cpu.h and LICENSE.txt).
//
// The arithmetic follows the shader statement by statement (same taps, same constants, same
// order of the sums). Texture semantics reproduced on the CPU:
//   - HOOKED is sampled clamp-to-edge (the source plane is padded by replication).
//   - textureGatherOffset(P, (ox,oy)) returns the 2x2 texels (ix+ox, iy+oy) .. (+1,+1) as
//     .w=(0,0) .z=(1,0) .x=(0,1) .y=(1,1).
//   - The LUTs are rgba16f (values rounded to half on load) with LINEAR filtering,
//     clamp-to-edge; the bilinear weights use 8 fractional bits as GPU samplers do.
// Measured against the shader (p1/tests/ravu_check.sh, real frames, 1.4x-4x): PSNR 65.6-65.8 dB,
// mean difference 0.10/255; rare pixels on a class boundary differ more (max ~30/255,
// 0.03-0.05 % of pixels > 0.5/255). The Intel and NVIDIA GPUs differ from each other the
// same way (70.4 dB, max 24.8/255).
// Speed: the class (structure tensor -> angle/strength/coherence) is computed once per
// source texel; LUT positions once per output column/row; LUT blends and anti-ringing use
// SSE. 1366x768 -> 1920x1080 luma: 137 ms -> 61 ms on 8 cores / 16 threads.
#define RAVU_CPU_BUILD
#include "ravu_cpu.h"

#include <windows.h>
#include <emmintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kLutW = 45, kArW = 18, kLutH = 2592;
std::vector<float> g_lut, g_ar;   // RGBA float, row-major, kLutW / kArW x kLutH
bool g_loaded = false;

float half_to_float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp((float)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}
// float -> IEEE half, round to nearest even (finite inputs; the LUT values are small).
uint16_t float_to_half(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {   // subnormal half
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift; const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;   // may carry into the exponent: correct
    return (uint16_t)(sign | h);
}
int hexv(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
// Reads "//!TEXTURE <name>" with "//!SIZE w h" and "//!FORMAT rgba16f", then one line of hex
// bytes (little-endian half floats). Exact size check; anything else fails.
bool parse_texture(const std::string& text, const std::string& name, int w, int h, std::vector<float>& out) {
    const std::string tag = "//!TEXTURE " + name;
    size_t at = text.find(tag + "\n");
    if (at == std::string::npos) at = text.find(tag + "\r\n");
    if (at == std::string::npos) return false;
    size_t p = text.find('\n', at) + 1;
    bool sizeOk = false, fmtOk = false;
    while (p < text.size() && text.compare(p, 3, "//!") == 0) {
        size_t e = text.find('\n', p); if (e == std::string::npos) return false;
        std::string line = text.substr(p, e - p); if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "//!SIZE " + std::to_string(w) + " " + std::to_string(h)) sizeOk = true;
        if (line == "//!FORMAT rgba16f") fmtOk = true;
        p = e + 1;
    }
    if (!sizeOk || !fmtOk) return false;
    size_t e = text.find('\n', p); if (e == std::string::npos) e = text.size();
    size_t len = e - p; if (len && text[p + len - 1] == '\r') len--;
    // The hex data is the host-side upload, little-endian: the published shaders store float32
    // per component (8 hex chars) although the GPU format is rgba16f; half floats (4 hex
    // chars) are accepted too. The length must match one of the two exactly.
    const size_t comps = (size_t)w * h * 4;
    const size_t bytesPer = len == comps * 8 ? 4 : (len == comps * 4 ? 2 : 0);
    if (!bytesPer) return false;
    out.resize(comps);
    for (size_t i = 0; i < comps; i++) {
        uint32_t v = 0;
        for (size_t k = 0; k < bytesPer; k++) {
            const int hb = hexv(text[p + (i * bytesPer + k) * 2]), lb = hexv(text[p + (i * bytesPer + k) * 2 + 1]);
            if (hb < 0 || lb < 0) return false;
            v |= (uint32_t)(hb << 4 | lb) << (8 * k);
        }
        // The GPU texture is rgba16f: float32 data is rounded to half precision on upload, so
        // the same rounding is applied here.
        if (bytesPer == 4) { float f; memcpy(&f, &v, 4); out[i] = half_to_float(float_to_half(f)); }
        else out[i] = half_to_float((uint16_t)v);
        if (!std::isfinite(out[i])) return false;
    }
    return true;
}

struct V4 { float x, y, z, w; float operator[](int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; } };

// The model's class for the source texel (ix, iy): structure tensor of the 6x6 window ->
// angle (24) x strength (4) x coherence (3) = 0..287. It depends on the source texel only,
// so it is computed once per texel and shared by every output pixel that uses it.
inline int ravu_class(const float* P, int PW, int ix, int iy) {
    auto T = [&](int x, int y) { return P[(size_t)(iy + y + 3) * PW + (ix + x + 3)]; };
    auto G = [&](int ox, int oy) { V4 g; g.w = T(ox, oy); g.z = T(ox + 1, oy); g.x = T(ox, oy + 1); g.y = T(ox + 1, oy + 1); return g; };
    const V4 gather0 = G(-2, -2), gather2 = G(-2, 0), gather4 = G(-2, 2);
    const V4 gather12 = G(0, -2), gather14 = G(0, 0), gather16 = G(0, 2);
    const V4 gather24 = G(2, -2), gather26 = G(2, 0), gather28 = G(2, 2);

    float a = 0, b = 0, d = 0, gx, gy;
    auto acc = [&](float wgt) { a += gx * gx * wgt; b += gx * gy * wgt; d += gy * gy * wgt; };
    gx = (gather12.x-gather0.x)/2.0f; gy = (gather2.z-gather0.z)/2.0f; acc(0.04792235409415088f);
    gx = (gather14.w-gather2.w)/2.0f; gy = (-gather4.z+8.0f*gather2.y-8.0f*gather0.y+gather0.z)/12.0f; acc(0.06153352068439959f);
    gx = (gather14.x-gather2.x)/2.0f; gy = (-gather4.y+8.0f*gather4.z-8.0f*gather2.z+gather0.y)/12.0f; acc(0.06153352068439959f);
    gx = (gather16.w-gather4.w)/2.0f; gy = (gather4.y-gather2.y)/2.0f; acc(0.04792235409415088f);
    gx = (-gather24.x+8.0f*gather12.y-8.0f*gather0.y+gather0.x)/12.0f; gy = (gather14.w-gather12.w)/2.0f; acc(0.06153352068439959f);
    gx = (-gather26.w+8.0f*gather14.z-8.0f*gather2.z+gather2.w)/12.0f; gy = (-gather16.w+8.0f*gather14.x-8.0f*gather12.x+gather12.w)/12.0f; acc(0.07901060453704994f);
    gx = (-gather26.x+8.0f*gather14.y-8.0f*gather2.y+gather2.x)/12.0f; gy = (-gather16.x+8.0f*gather16.w-8.0f*gather14.w+gather12.x)/12.0f; acc(0.07901060453704994f);
    gx = (-gather28.w+8.0f*gather16.z-8.0f*gather4.z+gather4.w)/12.0f; gy = (gather16.x-gather14.x)/2.0f; acc(0.06153352068439959f);
    gx = (-gather24.y+8.0f*gather24.x-8.0f*gather12.x+gather0.y)/12.0f; gy = (gather14.z-gather12.z)/2.0f; acc(0.06153352068439959f);
    gx = (-gather26.z+8.0f*gather26.w-8.0f*gather14.w+gather2.z)/12.0f; gy = (-gather16.z+8.0f*gather14.y-8.0f*gather12.y+gather12.z)/12.0f; acc(0.07901060453704994f);
    gx = (-gather26.y+8.0f*gather26.x-8.0f*gather14.x+gather2.y)/12.0f; gy = (-gather16.y+8.0f*gather16.z-8.0f*gather14.z+gather12.y)/12.0f; acc(0.07901060453704994f);
    gx = (-gather28.z+8.0f*gather28.w-8.0f*gather16.w+gather4.z)/12.0f; gy = (gather16.y-gather14.y)/2.0f; acc(0.06153352068439959f);
    gx = (gather24.y-gather12.y)/2.0f; gy = (gather26.w-gather24.w)/2.0f; acc(0.04792235409415088f);
    gx = (gather26.z-gather14.z)/2.0f; gy = (-gather28.w+8.0f*gather26.x-8.0f*gather24.x+gather24.w)/12.0f; acc(0.06153352068439959f);
    gx = (gather26.y-gather14.y)/2.0f; gy = (-gather28.x+8.0f*gather28.w-8.0f*gather26.w+gather24.x)/12.0f; acc(0.06153352068439959f);
    gx = (gather28.z-gather16.z)/2.0f; gy = (gather28.x-gather26.x)/2.0f; acc(0.04792235409415088f);

    const float PI = 3.141592653589793f;
    const float T2 = a + d, D = a * d - b * b;
    const float delta = std::sqrt((std::max)(T2 * T2 / 4.0f - D, 0.0f));
    const float L1 = T2 / 2.0f + delta, L2 = T2 / 2.0f - delta;
    const float sqrtL1 = std::sqrt(L1), sqrtL2 = std::sqrt(L2);
    float theta = 0.0f;
    if (!(std::fabs(b) < 1.192092896e-7f)) { const float t = std::atan2(L1 - a, b) + PI; theta = t - PI * std::floor(t / PI); }
    const float lambda = sqrtL1;
    const float mu = (sqrtL1 + sqrtL2 < 1.192092896e-7f) ? 0.0f : (sqrtL1 - sqrtL2) / (sqrtL1 + sqrtL2);
    float angle = std::floor(theta * 24.0f / PI); if (angle > 23.f) angle = 23.f; if (!(angle >= 0.f)) angle = 0.f;
    const float strength = lambda >= 0.016f ? (lambda >= 0.05f ? 3.0f : 2.0f) : (lambda >= 0.004f ? 1.0f : 0.0f);
    const float coherence = mu >= 0.5f ? 2.0f : (mu >= 0.25f ? 1.0f : 0.0f);
    return (int)((angle * 4.0f + strength) * 3.0f + coherence);
}

// LUT texel position of a subpixel offset: the shader samples u = base + LUTPOS(s, 9) / n and
// v = (k + LUTPOS(s, 9)) / 288, which is texel x = base * W + 8 s (+ 0.5 - 0.5) and
// y = 9 k + 8 s: an integer part and a fraction, the same for every base and both tables.
struct Pos { int i; float f; };
inline Pos lut_pos(float s, bool inv) {
    float t = inv ? 8.0f - 8.0f * s : 8.0f * s;
    int i = (int)std::floor(t); float f = t - (float)i;
    f = std::floor(f * 256.f + 0.5f) / 256.f;   // GPU filtering weights have 8 fractional bits
    if (f >= 1.0f) { i += 1; f = 0.0f; }
    return { i, f };
}
// One output pixel from its source texel (ix, iy), that texel's class k and the subpixel
// LUT positions of its column (cx, cxi) and row (ry, ryi).
inline float ravu_apply(const float* P, int PW, int ix, int iy, int k, Pos cx, Pos cxi, Pos ry, Pos ryi) {
    auto T = [&](int x, int y) { return P[(size_t)(iy + y + 3) * PW + (ix + x + 3)]; };
    auto G = [&](int ox, int oy) { V4 g; g.w = T(ox, oy); g.z = T(ox + 1, oy); g.x = T(ox, oy + 1); g.y = T(ox + 1, oy + 1); return g; };
    const V4 gather0 = G(-2, -2), gather2 = G(-2, 0), gather4 = G(-2, 2);
    const V4 gather12 = G(0, -2), gather14 = G(0, 0), gather16 = G(0, 2);
    const V4 gather24 = G(2, -2), gather26 = G(2, 0), gather28 = G(2, 2);

    // The 14 filter-table samples are bilinear blends of 4 RGBA texels: done 4 lanes at once
    // (SSE). Products and sums are the shader's; only the order of the final additions differs.
    const __m128 fxa = _mm_set1_ps(cx.f), fya = _mm_set1_ps(ry.f), fxi = _mm_set1_ps(cxi.f), fyi = _mm_set1_ps(ryi.f);
    auto smp = [&](const float* t, int W, int col, Pos x, __m128 fx, Pos y, __m128 fy) -> __m128 {
        int x0 = col + x.i, x1 = x0 + 1; if (x1 > W - 1) x1 = W - 1;
        int y0 = 9 * k + y.i, y1 = y0 + 1; if (y1 > kLutH - 1) y1 = kLutH - 1;
        const __m128 ta = _mm_loadu_ps(t + ((size_t)y0 * W + x0) * 4), tb = _mm_loadu_ps(t + ((size_t)y0 * W + x1) * 4);
        const __m128 tc = _mm_loadu_ps(t + ((size_t)y1 * W + x0) * 4), td = _mm_loadu_ps(t + ((size_t)y1 * W + x1) * 4);
        const __m128 top = _mm_add_ps(ta, _mm_mul_ps(_mm_sub_ps(tb, ta), fx)), bot = _mm_add_ps(tc, _mm_mul_ps(_mm_sub_ps(td, tc), fx));
        return _mm_add_ps(top, _mm_mul_ps(_mm_sub_ps(bot, top), fy));
    };
    const float* L = g_lut.data(); const float* A = g_ar.data();
    __m128 acc = _mm_setzero_ps();
    auto dot = [&](__m128 w, float t0, float t1, float t2, float t3) { acc = _mm_add_ps(acc, _mm_mul_ps(w, _mm_setr_ps(t0, t1, t2, t3))); };
    dot(smp(L, kLutW, 0, cx, fxa, ry, fya), gather0.w, gather0.x, gather2.w, gather2.x);
    dot(smp(L, kLutW, 9, cx, fxa, ry, fya), gather4.w, gather4.x, gather0.z, gather0.y);
    dot(smp(L, kLutW, 18, cx, fxa, ry, fya), gather2.z, gather2.y, gather4.z, gather4.y);
    dot(smp(L, kLutW, 27, cx, fxa, ry, fya), gather12.w, gather12.x, gather14.w, gather14.x);
    dot(smp(L, kLutW, 36, cx, fxa, ry, fya), gather16.w, gather16.x, 0.f, 0.f);
    dot(smp(L, kLutW, 0, cxi, fxi, ryi, fyi), gather28.y, gather28.z, gather26.y, gather26.z);
    dot(smp(L, kLutW, 9, cxi, fxi, ryi, fyi), gather24.y, gather24.z, gather28.x, gather28.w);
    dot(smp(L, kLutW, 18, cxi, fxi, ryi, fyi), gather26.x, gather26.w, gather24.x, gather24.w);
    dot(smp(L, kLutW, 27, cxi, fxi, ryi, fyi), gather16.y, gather16.z, gather14.y, gather14.z);
    dot(smp(L, kLutW, 36, cxi, fxi, ryi, fyi), gather12.y, gather12.z, 0.f, 0.f);
    __m128 hs = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
    hs = _mm_add_ss(hs, _mm_shuffle_ps(hs, hs, 1));
    const float res = _mm_cvtss_f32(hs);

    // anti-ringing: lanes (0.1 + p, 1.1 - p, 0.1 + q, 1.1 - q); ^32 and ^33 weighted by
    // (w0, w0, w1, w1) -> H = (hi, lo, hi, lo) partial sums.
    __m128 H = _mm_setzero_ps(), H2 = _mm_setzero_ps();
    auto ar = [&](float p, float q, __m128 ww) {
        const __m128 c1 = _mm_setr_ps(0.1f + p, 1.1f - p, 0.1f + q, 1.1f - q);
        __m128 c = _mm_mul_ps(c1, c1); c = _mm_mul_ps(c, c); c = _mm_mul_ps(c, c); c = _mm_mul_ps(c, c); c = _mm_mul_ps(c, c);
        H = _mm_add_ps(H, _mm_mul_ps(c, ww));
        H2 = _mm_add_ps(H2, _mm_mul_ps(_mm_mul_ps(c, c1), ww));
    };
    __m128 w = smp(A, kArW, 0, cx, fxa, ry, fya);
    ar(gather0.y, gather2.z, _mm_unpacklo_ps(w, w)); ar(gather2.y, gather4.z, _mm_unpackhi_ps(w, w));
    w = smp(A, kArW, 9, cx, fxa, ry, fya);
    ar(gather12.x, gather14.w, _mm_unpacklo_ps(w, w)); ar(gather14.x, gather16.w, _mm_unpackhi_ps(w, w));
    w = smp(A, kArW, 0, cxi, fxi, ryi, fyi);
    ar(gather28.w, gather26.x, _mm_unpacklo_ps(w, w)); ar(gather26.w, gather24.x, _mm_unpackhi_ps(w, w));
    w = smp(A, kArW, 9, cxi, fxi, ryi, fyi);
    ar(gather16.z, gather14.y, _mm_unpacklo_ps(w, w)); ar(gather14.z, gather12.y, _mm_unpackhi_ps(w, w));
    alignas(16) float h[4], h2[4];
    _mm_store_ps(h, H); _mm_store_ps(h2, H2);
    const float hi = (h2[0] + h2[2]) / (h[0] + h[2]) - 0.1f;
    const float lo = 1.1f - (h2[1] + h2[3]) / (h[1] + h[3]);
    const float cl = res < lo ? lo : (res > hi ? hi : res);
    return res + (cl - res) * 0.8f;   // mix(res, clamp(res, lo, hi), 0.8)
}

}  // namespace

RAVU_API int ravu_api_version(void) { return 1; }

RAVU_API int ravu_load(const wchar_t* hook_path) {
    g_loaded = false;
    if (!hook_path) return -1;
    HANDLE f = CreateFileW(hook_path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return -2;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz) || sz.QuadPart <= 0 || sz.QuadPart > (64ll << 20)) { CloseHandle(f); return -3; }
    std::string text((size_t)sz.QuadPart, '\0');
    DWORD rd = 0; const BOOL ok = ReadFile(f, &text[0], (DWORD)text.size(), &rd, nullptr); CloseHandle(f);
    if (!ok || rd != text.size()) return -4;
    if (text.find("//!DESC RAVU-Zoom-AR (luma, r3)") == std::string::npos) return -5;
    if (!parse_texture(text, "ravu_zoom_lut3", kLutW, kLutH, g_lut)) return -6;
    if (!parse_texture(text, "ravu_zoom_lut3_ar", kArW, kLutH, g_ar)) return -7;
    g_loaded = true;
    return 0;
}

RAVU_API int ravu_zoom_luma(const float* src, int iw, int ih, int src_stride,
                            float* dst, int ow, int oh, int dst_stride, int threads) {
    if (!g_loaded) return -1;
    if (!src || !dst || iw < 1 || ih < 1 || ow < iw || oh < ih || src_stride < iw || dst_stride < ow) return -2;
    if (iw > 16384 || ih > 16384 || ow > 32768 || oh > 32768) return -3;
    // pad by 3 with edge replication (taps reach -3 .. +3 around the gather origin)
    const int PW = iw + 6, PH = ih + 6;
    std::vector<float> P((size_t)PW * PH);
    for (int y = 0; y < PH; y++) {
        const int sy = y - 3 < 0 ? 0 : (y - 3 >= ih ? ih - 1 : y - 3);
        const float* s = src + (size_t)sy * src_stride; float* p = &P[(size_t)y * PW];
        for (int x = 0; x < PW; x++) { const int sx = x - 3 < 0 ? 0 : (x - 3 >= iw ? iw - 1 : x - 3); p[x] = s[sx]; }
    }
    const double scx = (double)iw / ow, scy = (double)ih / oh;
    if (threads <= 0) { SYSTEM_INFO si; GetSystemInfo(&si); threads = (int)si.dwNumberOfProcessors; }
    // per output column / row: source texel and subpixel LUT positions
    std::vector<int> cix(ow), riy(oh);
    std::vector<Pos> cpos(ow), cposi(ow), rpos(oh), rposi(oh);
    for (int ox = 0; ox < ow; ox++) {
        const double px = (ox + 0.5) * scx - 0.5; const int ix = (int)std::floor(px); const float sx = (float)(px - ix);
        cix[ox] = ix; cpos[ox] = lut_pos(sx, false);
        cposi[ox] = lut_pos(sx, true);
    }
    for (int oy = 0; oy < oh; oy++) {
        const double py = (oy + 0.5) * scy - 0.5; const int iy = (int)std::floor(py); const float sy = (float)(py - iy);
        riy[oy] = iy; rpos[oy] = lut_pos(sy, false); rposi[oy] = lut_pos(sy, true);
    }
    // class of every source texel used (ix, iy in [-1, iw-1] x [-1, ih-1])
    const int CW = iw + 1, CH = ih + 1;
    std::vector<int16_t> cls((size_t)CW * CH);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (int cy = 0; cy < CH; cy++)
        for (int cx = 0; cx < CW; cx++) cls[(size_t)cy * CW + cx] = (int16_t)ravu_class(P.data(), PW, cx - 1, cy - 1);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (int oy = 0; oy < oh; oy++) {
        const int iy = riy[oy];
        const int16_t* crow = &cls[(size_t)(iy + 1) * CW + 1];
        float* o = dst + (size_t)oy * dst_stride;
        for (int ox = 0; ox < ow; ox++) {
            const int ix = cix[ox];
            o[ox] = ravu_apply(P.data(), PW, ix, iy, crow[ix], cpos[ox], cposi[ox], rpos[oy], rposi[oy]);
        }
    }
    return 0;
}
