/*
    ASTC HDR compute — Phase 5.3.

    Separate selectable HDR path (CEM 11 / LNS). Packaging from niepp (MIT);
    HDR endpoint ideas from ARM astc-encoder. See info/LICENSE-ASTC.md.

    encode_ms = VkImage (float RGBA) → VkImage (ASTC_SFLOAT).
*/
#pragma once

#include <functional>
#include <string>

#include <mango/core/configure.hpp>
#include <mango/vulkan/vulkan.hpp>

namespace bccompress
{

    using mango::u32;
    using mango::u64;
    using mango::u8;

    struct AstcHdrComputeAvailability
    {
        bool supported = false;
        const char* reason = "not queried";
    };

    AstcHdrComputeAvailability queryAstcHdrCompute(VkPhysicalDevice physicalDevice);

    struct AstcHdrComputeEncodeResult
    {
        bool success = false;
        std::string error;
        double encode_ms = 0.0;
    };

    class AstcHdrCompute
    {
    public:
        AstcHdrCompute() = default;
        ~AstcHdrCompute();

        AstcHdrCompute(const AstcHdrCompute&) = delete;
        AstcHdrCompute& operator=(const AstcHdrCompute&) = delete;

        bool create(VkPhysicalDevice physical, VkDevice device,
                    VkQueue queue, VkCommandPool pool, std::string& error);
        void destroy();
        bool ready() const { return m_pipeline != VK_NULL_HANDLE; }

        // src: sampleable float RGBA image in SHADER_READ_ONLY_OPTIMAL.
        AstcHdrComputeEncodeResult encodeFromImage(
            VkImage src_image, VkImageView src_view,
            u32 width, u32 height,
            VkFormat bc_format,
            VkImage* out_image, VkImageView* out_view, VkDeviceMemory* out_memory,
            u8* out_blocks, u64 out_bytes);

    private:
        VkPhysicalDevice m_physical = VK_NULL_HANDLE;
        VkDevice m_device = VK_NULL_HANDLE;
        VkQueue m_queue = VK_NULL_HANDLE;
        VkCommandPool m_pool = VK_NULL_HANDLE;

        VkShaderModule m_shader = VK_NULL_HANDLE;
        VkDescriptorSetLayout m_set_layout = VK_NULL_HANDLE;
        VkPipelineLayout m_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline m_pipeline = VK_NULL_HANDLE;
        VkDescriptorPool m_desc_pool = VK_NULL_HANDLE;
        VkSampler m_sampler = VK_NULL_HANDLE;

        u32 findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const;
        void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags props,
                          VkBuffer& buffer, VkDeviceMemory& memory) const;
        void submitOneTime(const std::function<void(VkCommandBuffer)>& record) const;
    };

} // namespace bccompress
