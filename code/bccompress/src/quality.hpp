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

    // Compare only the first `channels` components (1=R, 2=RG, 3=RGB, 4=RGBA)
    // after converting both sides to RGBA8. Used for EAC R11/RG11 vs full RGBA sources.
    QualityMetrics compareSurfacesChannels(const mango::image::Surface& reference,
                                           const mango::image::Surface& candidate,
                                           int channels);

    // Expand R or RG decode into grayscale/RG preview RGBA8 (A=255) for HUD tiles.
    void expandChannelsToRgba8(const mango::image::Surface& src, mango::image::Surface& outRgba8,
                               int channels);

    // HDR: luminance-weighted MSLE on linear RGB (Narkowicz). mse = MSLE;
    // psnr_db = -10*log10(MSLE). Highlight ratio errors dominate; often looks
    // worse than a Reinhard A/B. Prefer compareSurfacesTonemapPsnr for HUD scores.
    QualityMetrics compareSurfacesMsle(const mango::image::Surface& reference,
                                       const mango::image::Surface& candidate);

    // HDR visual score: Reinhard-tonemap both to RGBA8, then classic PSNR.
    // Matches A/B tiles / eyes much better than raw MSLE on bright EXR content.
    QualityMetrics compareSurfacesTonemapPsnr(const mango::image::Surface& reference,
                                              const mango::image::Surface& candidate,
                                              float exposure = 1.0f);

    // Abs-diff * scale, clamped to 255 — for visual error heat map (RGB; A=255).
    void makeAbsDiffRgba8(const mango::image::Surface& reference,
                          const mango::image::Surface& candidate,
                          mango::image::Surface& outDiff,
                          float scale = 8.0f);

    // HDR error heat map in log2(x+1) space (matches MSLE domain). scale~48
    // maps a solid encode to mostly dark with sparse hotspots.
    void makeAbsDiffHdrRgba8(const mango::image::Surface& reference,
                             const mango::image::Surface& candidate,
                             mango::image::Surface& outDiff,
                             float scale = 48.0f);

    // Simple Reinhard-ish preview for HDR → RGBA8 display tiles.
    void tonemapToRgba8(const mango::image::Surface& hdr, mango::image::Surface& outRgba8,
                        float exposure = 1.0f);

    // RGBA8 for HUD/grid: tonemap if float, otherwise blit/convert.
    void toDisplayRgba8(const mango::image::Surface& src, mango::image::Surface& outRgba8,
                        float exposure = 1.0f);

    // SDR bytes are sRGB codes. HDR codecs store linear light.
    // Decode codes into outFp16 so an SDR picture encoded as BC6H / ASTC HDR
    // displays at the same brightness as the SDR block.
    void decodeSrgbToLinearFp16(const mango::image::Surface& srgb,
                                mango::image::Surface& outFp16);

    // Encode linear light as sRGB codes. Values above 1 clip to white.
    // An HDR picture encoded with an SDR codec then decodes back to the same light.
    void encodeLinearToSrgbUnorm(const mango::image::Surface& linear,
                                 mango::image::Surface& outUnorm);

    // Top-left orange square — visible cue that GPU cannot sample the BC format
    // and verification used CPU decompress + RGBA re-upload.
    void markNoHwSampleBadge(mango::image::Surface& rgba8);

} // namespace bccompress
