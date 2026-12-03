#include "quality.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace mango;
using namespace mango::image;

namespace bccompress
{

    QualityMetrics compareSurfaces(const Surface& reference, const Surface& candidate)
    {
        return compareSurfacesChannels(reference, candidate, 4);
    }

    QualityMetrics compareSurfacesChannels(const Surface& reference, const Surface& candidate,
                                           int channels)
    {
        QualityMetrics m;
        if (reference.width != candidate.width || reference.height != candidate.height)
            return m;
        const int ch = std::clamp(channels, 1, 4);

        TemporaryBitmap ref8(reference, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
        TemporaryBitmap cand8(candidate, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));

        const int w = ref8.width;
        const int h = ref8.height;
        double sum = 0.0;
        const double inv = 1.0 / 255.0;

        for (int y = 0; y < h; ++y)
        {
            const u8* a = ref8.address(0, y);
            const u8* b = cand8.address(0, y);
            for (int x = 0; x < w; ++x)
            {
                for (int c = 0; c < ch; ++c)
                {
                    const double d = (double(a[x * 4 + c]) - double(b[x * 4 + c])) * inv;
                    sum += d * d;
                }
            }
        }

        const double n = double(w) * double(h) * double(ch);
        m.mse = sum / n;
        m.psnr_db = (m.mse <= 0.0) ? std::numeric_limits<double>::infinity()
                                   : 10.0 * std::log10(1.0 / m.mse);
        m.valid = true;
        return m;
    }

    void expandChannelsToRgba8(const Surface& src, Surface& outRgba8, int channels)
    {
        TemporaryBitmap src8(src, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
        const int ch = std::clamp(channels, 1, 4);
        const int w = src8.width;
        const int h = src8.height;
        for (int y = 0; y < h; ++y)
        {
            const u8* s = src8.address(0, y);
            u8* d = outRgba8.address(0, y);
            for (int x = 0; x < w; ++x)
            {
                const u8 r = s[x * 4 + 0];
                const u8 g = (ch >= 2) ? s[x * 4 + 1] : r;
                const u8 b = (ch >= 3) ? s[x * 4 + 2] : r;
                d[x * 4 + 0] = r;
                d[x * 4 + 1] = g;
                d[x * 4 + 2] = b;
                d[x * 4 + 3] = 255;
            }
        }
    }

    QualityMetrics compareSurfacesMsle(const Surface& reference, const Surface& candidate)
    {
        QualityMetrics m;
        if (reference.width != candidate.width || reference.height != candidate.height)
            return m;

        // Stay in scene-linear floats (LinearFormat) — matches BC6H/ASTC HDR decode targets.
        const LinearFormat f32(128, Format::FLOAT32, Format::RGBA, 32, 32, 32, 32);
        TemporaryBitmap ref(reference, f32);
        TemporaryBitmap cand(candidate, f32);

        const int w = ref.width;
        const int h = ref.height;
        double sum = 0.0;
        const double wr = 0.299, wg = 0.587, wb = 0.114;

        for (int y = 0; y < h; ++y)
        {
            const float* a = reinterpret_cast<const float*>(ref.address(0, y));
            const float* b = reinterpret_cast<const float*>(cand.address(0, y));
            for (int x = 0; x < w; ++x)
            {
                // Narkowicz CalcMSLE: luminance-weighted ||log2((b+1)/(a+1))||^2
                for (int c = 0; c < 3; ++c)
                {
                    const double av = std::max(0.0, double(a[x * 4 + c]));
                    const double bv = std::max(0.0, double(b[x * 4 + c]));
                    if (!std::isfinite(av) || !std::isfinite(bv))
                        continue;
                    const double d = std::log2((bv + 1.0) / (av + 1.0));
                    const double wgt = (c == 0) ? wr : (c == 1) ? wg : wb;
                    sum += d * d * wgt;
                }
            }
        }

        const double n = double(w) * double(h);
        m.mse = sum / n; // MSLE
        m.psnr_db = (m.mse <= 0.0) ? std::numeric_limits<double>::infinity()
                                   : -10.0 * std::log10(m.mse);
        m.valid = true;
        return m;
    }

    void tonemapToRgba8(const Surface& hdr, Surface& outRgba8, float exposure)
    {
        const Format f32(128, Format::FLOAT32, Format::RGBA, 32, 32, 32, 32);
        TemporaryBitmap src(hdr, f32);
        const int w = std::min(src.width, outRgba8.width);
        const int h = std::min(src.height, outRgba8.height);
        const float e = std::max(exposure, 1e-4f);

        for (int y = 0; y < h; ++y)
        {
            const float* s = reinterpret_cast<const float*>(src.address(0, y));
            u8* d = outRgba8.address(0, y);
            for (int x = 0; x < w; ++x)
            {
                for (int c = 0; c < 3; ++c)
                {
                    float v = std::max(0.0f, s[x * 4 + c]) * e;
                    v = v / (1.0f + v); // Reinhard
                    d[x * 4 + c] = u8(std::min(255.0f, v * 255.0f + 0.5f));
                }
                d[x * 4 + 3] = 255;
            }
        }
    }

    QualityMetrics compareSurfacesTonemapPsnr(const Surface& reference, const Surface& candidate,
                                              float exposure)
    {
        if (reference.width != candidate.width || reference.height != candidate.height)
            return {};

        Bitmap ref8(reference.width, reference.height,
            Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
        Bitmap cand8(candidate.width, candidate.height,
            Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
        tonemapToRgba8(reference, ref8, exposure);
        tonemapToRgba8(candidate, cand8, exposure);
        return compareSurfaces(ref8, cand8);
    }

    void toDisplayRgba8(const Surface& src, Surface& outRgba8, float exposure)
    {
        if (src.format.isFloat())
            tonemapToRgba8(src, outRgba8, exposure);
        else
            outRgba8.blit(0, 0, src);
    }

    static float srgbChannelToLinear(float encoded)
    {
        return encoded <= 0.04045f
            ? encoded / 12.92f
            : std::pow((encoded + 0.055f) / 1.055f, 2.4f);
    }

    static float linearChannelToSrgb(float linear)
    {
        const float v = std::clamp(linear, 0.0f, 1.0f);
        return v <= 0.0031308f
            ? v * 12.92f
            : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    }

    void decodeSrgbToLinearFp16(const Surface& srgb, Surface& outFp16)
    {
        const Format f32(128, Format::FLOAT32, Format::RGBA, 32, 32, 32, 32);
        Bitmap linear(srgb.width, srgb.height, f32);
        TemporaryBitmap src8(srgb, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
        const int w = std::min(src8.width, linear.width);
        const int h = std::min(src8.height, linear.height);
        for (int y = 0; y < h; ++y)
        {
            const u8* s = src8.address(0, y);
            float* d = reinterpret_cast<float*>(linear.address(0, y));
            for (int x = 0; x < w; ++x)
            {
                d[x * 4 + 0] = srgbChannelToLinear(s[x * 4 + 0] / 255.0f);
                d[x * 4 + 1] = srgbChannelToLinear(s[x * 4 + 1] / 255.0f);
                d[x * 4 + 2] = srgbChannelToLinear(s[x * 4 + 2] / 255.0f);
                d[x * 4 + 3] = s[x * 4 + 3] / 255.0f;
            }
        }
        outFp16.blit(0, 0, linear);
    }

    void encodeLinearToSrgbUnorm(const Surface& linear, Surface& outUnorm)
    {
        const Format f32(128, Format::FLOAT32, Format::RGBA, 32, 32, 32, 32);
        TemporaryBitmap src(linear, f32);
        const int w = std::min(src.width, outUnorm.width);
        const int h = std::min(src.height, outUnorm.height);
        for (int y = 0; y < h; ++y)
        {
            const float* s = reinterpret_cast<const float*>(src.address(0, y));
            u8* d = outUnorm.address(0, y);
            for (int x = 0; x < w; ++x)
            {
                for (int c = 0; c < 3; ++c)
                {
                    const float code = linearChannelToSrgb(s[x * 4 + c]);
                    d[x * 4 + c] = u8(std::min(255.0f, code * 255.0f + 0.5f));
                }
                const float a = std::clamp(s[x * 4 + 3], 0.0f, 1.0f);
                d[x * 4 + 3] = u8(std::min(255.0f, a * 255.0f + 0.5f));
            }
        }
    }

    void markNoHwSampleBadge(Surface& rgba8)
    {
        if (rgba8.width <= 0 || rgba8.height <= 0 || rgba8.format.bytes() < 4)
            return;

        const int box = std::clamp(std::min(rgba8.width, rgba8.height) / 16, 16, 64);
        constexpr u8 R = 255, G = 140, B = 0, A = 255; // orange
        for (int y = 0; y < box; ++y)
        {
            u8* row = rgba8.address(0, y);
            for (int x = 0; x < box; ++x)
            {
                // 2px dark rim so it reads on bright HDR tonemaps
                const bool rim = (x < 2 || y < 2 || x >= box - 2 || y >= box - 2);
                row[x * 4 + 0] = rim ? 20 : R;
                row[x * 4 + 1] = rim ? 20 : G;
                row[x * 4 + 2] = rim ? 20 : B;
                row[x * 4 + 3] = A;
            }
        }
    }

    void makeAbsDiffRgba8(const Surface& reference, const Surface& candidate,
                          Surface& outDiff, float scale)
    {
        TemporaryBitmap ref8(reference, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
        TemporaryBitmap cand8(candidate, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));

        const int w = std::min(ref8.width, outDiff.width);
        const int h = std::min(ref8.height, outDiff.height);

        for (int y = 0; y < h; ++y)
        {
            const u8* a = ref8.address(0, y);
            const u8* b = cand8.address(0, y);
            u8* d = outDiff.address(0, y);
            for (int x = 0; x < w; ++x)
            {
                for (int c = 0; c < 3; ++c)
                {
                    const float e = std::abs(float(a[x * 4 + c]) - float(b[x * 4 + c])) * scale;
                    d[x * 4 + c] = u8(std::min(255.0f, e));
                }
                d[x * 4 + 3] = 255;
            }
        }
    }

    void makeAbsDiffHdrRgba8(const Surface& reference, const Surface& candidate,
                             Surface& outDiff, float scale)
    {
        const LinearFormat f32(128, Format::FLOAT32, Format::RGBA, 32, 32, 32, 32);
        TemporaryBitmap ref(reference, f32);
        TemporaryBitmap cand(candidate, f32);

        const int w = std::min(ref.width, outDiff.width);
        const int h = std::min(ref.height, outDiff.height);
        const float s = std::max(scale, 1e-3f);

        for (int y = 0; y < h; ++y)
        {
            const float* a = reinterpret_cast<const float*>(ref.address(0, y));
            const float* b = reinterpret_cast<const float*>(cand.address(0, y));
            u8* d = outDiff.address(0, y);
            for (int x = 0; x < w; ++x)
            {
                for (int c = 0; c < 3; ++c)
                {
                    const float av = std::max(0.0f, a[x * 4 + c]);
                    const float bv = std::max(0.0f, b[x * 4 + c]);
                    const float e = std::abs(std::log2((bv + 1.0f) / (av + 1.0f))) * s;
                    d[x * 4 + c] = u8(std::min(255.0f, e));
                }
                d[x * 4 + 3] = 255;
            }
        }
    }

} // namespace bccompress
