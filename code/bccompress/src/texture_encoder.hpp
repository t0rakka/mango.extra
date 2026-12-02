/*
    Prototype of mango::vulkan::TextureEncoder — lives in mango.extra until the
    API and backends settle. Same façade regardless of CPU / compute backend.
*/
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <mango/image/image.hpp>
#include <mango/vulkan/vulkan.hpp>

namespace bccompress
{

    using mango::u32;
    using mango::u64;
    using mango::image::Surface;
    using mango::image::TextureCompression;

    enum class EncodeBackend
    {
        None,
        Cpu,
        Compute,   // planned — BC1 first
    };

    enum class DisplayPath
    {
        CompressedSample,   // GPU samples BC/ASTC VkImage directly
        CpuDecodeUpload,    // GPU cannot sample format → CPU decompress → RGBA upload
    };

    struct EncodeCapability
    {
        u32 compression = TextureCompression::NONE;
        const char* name = "";
        bool encode_cpu = false;
        bool encode_compute = false;    // false until BC1 compute lands
        bool sample_gpu = false;        // VkFormatFeature sampled on this device
        VkFormat vk_format = VK_FORMAT_UNDEFINED;
    };

    struct EncodeOptions
    {
        u32 compression = TextureCompression::BC1_UNORM;
        int effort = 1;                 // 0 = fast … higher = quality (CPU/compute)
        bool prefer_compute = true;     // fall back to CPU when compute unavailable
        bool allow_display_fallback = true;
    };

    struct EncodeReport
    {
        EncodeBackend backend = EncodeBackend::None;
        const char* backend_name = "none";
        DisplayPath display = DisplayPath::CompressedSample;
        double encode_ms = 0.0;
        u32 compression = TextureCompression::NONE;
        const char* format_name = "";
        VkFormat vk_format = VK_FORMAT_UNDEFINED;
        u64 block_bytes = 0;
        bool success = false;
        std::string warning;            // e.g. expensive CPU display round-trip
        std::string error;
    };

    // Owns a sampleable VkImage in SHADER_READ_ONLY_OPTIMAL.
    struct EncodedTexture
    {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        u32 width = 0;
        u32 height = 0;
        EncodeReport report;
    };

    // Sync encode for milestone 1. Async TextureDecoder-shaped API comes later.
    class TextureEncoder
    {
    public:
        TextureEncoder(VkPhysicalDevice physicalDevice, VkDevice device,
                       VkQueue queue, VkCommandPool commandPool);
        ~TextureEncoder();

        TextureEncoder(const TextureEncoder&) = delete;
        TextureEncoder& operator=(const TextureEncoder&) = delete;

        static std::vector<EncodeCapability> queryAll(VkPhysicalDevice physicalDevice);
        static EncodeCapability query(VkPhysicalDevice physicalDevice, u32 compression);

        EncodedTexture encode(const Surface& source, const EncodeOptions& options);
        void destroy(EncodedTexture& texture);

    private:
        VkPhysicalDevice m_physical = VK_NULL_HANDLE;
        VkDevice m_device = VK_NULL_HANDLE;
        VkQueue m_queue = VK_NULL_HANDLE;
        VkCommandPool m_pool = VK_NULL_HANDLE;

        u32 findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const;
        void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags props,
                          VkBuffer& buffer, VkDeviceMemory& memory) const;
        void submitOneTime(const std::function<void(VkCommandBuffer)>& record) const;

        bool uploadBlocks(EncodedTexture& out, mango::ConstMemory blocks, VkFormat format,
                          u32 width, u32 height);
        bool uploadRgba(EncodedTexture& out, const Surface& rgba);
    };

    const char* backendName(EncodeBackend backend);
    const char* formatName(u32 compression);
    u32 compressionFromName(std::string_view name);

} // namespace bccompress
