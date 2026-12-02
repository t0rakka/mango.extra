/*
    BC1 compute backend — planned, not wired for milestone 1.

    Intended path:
      1. Sample / fetch RGBA from a STORAGE or SAMPLED source VkImage
         (e.g. TextureDecoder READY image).
      2. One workgroup (or subgroup) per 4x4 block → write 8-byte BC1
         blocks into a STORAGE buffer.
      3. vkCmdCopyBufferToImage into VK_FORMAT_BC1_RGB_UNORM_BLOCK
         (compute cannot imageStore into compressed formats portably).
      4. Barrier → SHADER_READ_ONLY_OPTIMAL for sampling.

    Effort presets will trade endpoint search / refinement vs speed.
    Until this lands, TextureEncoder reports encode_compute=false and
    uses the CPU DirectXTex path via TextureCompression::compress.
*/
#pragma once

#include <mango/vulkan/vulkan.hpp>

namespace bccompress
{

    struct Bc1ComputeAvailability
    {
        bool supported = false;     // milestone 1: always false
        const char* reason = "BC1 compute encoder not implemented yet";
    };

    Bc1ComputeAvailability queryBc1Compute(VkPhysicalDevice physicalDevice);

} // namespace bccompress
