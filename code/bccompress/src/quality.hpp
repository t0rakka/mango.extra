#pragma once

#include <cmath>
#include <string>

#include <mango/image/image.hpp>

namespace bccompress
{

    struct QualityMetrics
    {
        double mse = 0.0;
        double psnr_db = 0.0;   // +inf when mse == 0
        bool valid = false;
    };

    // Compare two surfaces as RGBA8 UNORM (converts if needed). Alpha included in MSE.
    QualityMetrics compareSurfaces(const mango::image::Surface& reference,
                                   const mango::image::Surface& candidate);

    // HDR: luminance-weighted MSLE on RGB (Narkowicz-style). mse field holds MSLE;
    // psnr_db = -10*log10(MSLE) when MSLE > 0 (higher better, not classic PSNR).
    QualityMetrics compareSurfacesMsle(const mango::image::Surface& reference,
                                       const mango::image::Surface& candidate);

    // Abs-diff * scale, clamped to 255 — for visual error heat map (RGB; A=255).
    void makeAbsDiffRgba8(const mango::image::Surface& reference,
                          const mango::image::Surface& candidate,
                          mango::image::Surface& outDiff,
                          float scale = 8.0f);

    // Simple Reinhard-ish preview for HDR → RGBA8 display tiles.
    void tonemapToRgba8(const mango::image::Surface& hdr, mango::image::Surface& outRgba8,
                        float exposure = 1.0f);

    // RGBA8 for HUD/grid: tonemap if float, otherwise blit/convert.
    void toDisplayRgba8(const mango::image::Surface& src, mango::image::Surface& outRgba8,
                        float exposure = 1.0f);

    // Top-left orange square — visible cue that GPU cannot sample the BC format
    // and verification used CPU decompress + RGBA re-upload.
    void markNoHwSampleBadge(mango::image::Surface& rgba8);

} // namespace bccompress
