/*
    Prototype of mango::vulkan::TextureEncoder — lives in mango.extra until the
    API and backends settle. Same façade regardless of CPU / compute backend.
*/
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <mango/core/configure.hpp>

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
        Compute,
        Auto,      // prefer compute when available
    };

    // Distinguishes GPU codecs that share a TextureCompression format (ASTC).
    enum class EncodeCodec
    {
        Default = 0,
        AstcNiepp,
        AstcNiepp2,
        AstcArm,
        AstcHdr,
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
        EncodeBackend backend = EncodeBackend::Auto; // Auto | Compute | Cpu
        EncodeCodec codec = EncodeCodec::Default;
        bool allow_display_fallback = true;
    };

    struct EncodeReport
    {
        EncodeBackend backend = EncodeBackend::None;
        const char* backend_name = "none";
        DisplayPath display = DisplayPath::CompressedSample;
        int effort = 1;
        // CPU: host Surface → host BC blocks (mem→mem).
        // Compute: RGBA VkImage → BC VkImage (dispatch + SSBO→image copy).
        double encode_ms = 0.0;
        // CPU: host blocks → sampleable VkImage. Compute: host→RGBA src upload (setup).
        double upload_ms = 0.0;
        double quality_ms = 0.0;        // CPU decompress + PSNR (+ compute block readback)
        double mse = 0.0;
        double psnr_db = 0.0;
        bool quality_valid = false;
        u32 compression = TextureCompression::NONE;
        const char* format_name = "";
        VkFormat vk_format = VK_FORMAT_UNDEFINED;
        u64 block_bytes = 0;
        u32 width = 0;
        u32 height = 0;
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

        // CPU-decoded RGBA8 preview (same size as source) for metrics / A/B.
        std::vector<mango::u8> decoded_rgba;
        // Optional RGBA8 error heat map (HDR: log2-space; LDR: filled by caller).
        std::vector<mango::u8> decoded_diff_rgba;
    };

    std::string reportCsvHeader();
    std::string reportCsvLine(const EncodeReport& report);
    void printReport(const EncodeReport& report);

    // Sync encode for workbench. Async TextureDecoder-shaped API comes later.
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

        // Helper for workbench A/B: upload RGBA8 as a sampleable VkImage.
        bool uploadRgbaSurface(EncodedTexture& out, const Surface& rgba);

    private:
        VkPhysicalDevice m_physical = VK_NULL_HANDLE;
        VkDevice m_device = VK_NULL_HANDLE;
        VkQueue m_queue = VK_NULL_HANDLE;
        VkCommandPool m_pool = VK_NULL_HANDLE;

        class Bc1Compute* m_bc1 = nullptr;
        class Bc4Compute* m_bc4 = nullptr;
        class Bc6hCompute* m_bc6h = nullptr;
        class Bc7Compute* m_bc7 = nullptr;
        class Etc1Compute* m_etc1 = nullptr;
        class EacCompute* m_eac = nullptr;
        class Etc2Compute* m_etc2 = nullptr;
        class Etc2A1Compute* m_etc2_a1 = nullptr;
        class Etc2RgbaCompute* m_etc2_rgba = nullptr;
        class EacRgCompute* m_eac_rg = nullptr;
        class AstcNieppCompute* m_astc_niepp = nullptr;
        class AstcNiepp2Compute* m_astc_niepp2 = nullptr;
        class AstcArmCompute* m_astc_arm = nullptr;
        class AstcHdrCompute* m_astc_hdr = nullptr;
        bool m_bc1_tried = false;
        bool m_bc4_tried = false;
        bool m_bc6h_tried = false;
        bool m_bc7_tried = false;
        bool m_etc1_tried = false;
        bool m_eac_tried = false;
        bool m_etc2_tried = false;
        bool m_etc2_a1_tried = false;
        bool m_etc2_rgba_tried = false;
        bool m_eac_rg_tried = false;
        bool m_astc_niepp_tried = false;
        bool m_astc_niepp2_tried = false;
        bool m_astc_arm_tried = false;
        bool m_astc_hdr_tried = false;
        std::string m_bc1_error;
        std::string m_bc4_error;
        std::string m_bc6h_error;
        std::string m_bc7_error;
        std::string m_etc1_error;
        std::string m_eac_error;
        std::string m_etc2_error;
        std::string m_etc2_a1_error;
        std::string m_etc2_rgba_error;
        std::string m_eac_rg_error;
        std::string m_astc_niepp_error;
        std::string m_astc_niepp2_error;
        std::string m_astc_arm_error;
        std::string m_astc_hdr_error;

        bool ensureBc1Compute();
        bool ensureBc4Compute();
        bool ensureBc6hCompute();
        bool ensureBc7Compute();
        bool ensureEtc1Compute();
        bool ensureEacCompute();
        bool ensureEtc2Compute();
        bool ensureEtc2A1Compute();
        bool ensureEtc2RgbaCompute();
        bool ensureEacRgCompute();
        bool ensureAstcNieppCompute();
        bool ensureAstcNiepp2Compute();
        bool ensureAstcArmCompute();
        bool ensureAstcHdrCompute();

        u32 findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const;
        void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags props,
                          VkBuffer& buffer, VkDeviceMemory& memory) const;
        void submitOneTime(const std::function<void(VkCommandBuffer)>& record) const;

        bool uploadBlocks(EncodedTexture& out, mango::ConstMemory blocks, VkFormat format,
                          u32 width, u32 height);
        bool uploadRgba(EncodedTexture& out, const Surface& rgba);
        // FLOAT16 → R16G16B16A16_SFLOAT; FLOAT32 (and other float) → R32G32B32A32_SFLOAT.
        bool uploadFloatRgba(EncodedTexture& out, const Surface& rgba);
    };

    const char* backendName(EncodeBackend backend);
    const char* formatName(u32 compression);
    u32 compressionFromName(std::string_view name);
    EncodeCodec codecFromName(std::string_view name);
    const char* formatNameFromOptions(const EncodeOptions& options);

} // namespace bccompress
