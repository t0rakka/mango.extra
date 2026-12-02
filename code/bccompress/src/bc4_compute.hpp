/*
    BC4 / BC5 / BC3 compute — Phase 2.

    Original kernels (not Betsy/stb ports):
      BC4: min/max (+ bias refine) → 8-byte alpha block
      BC5: BC4 on R and G → 16-byte block
      BC3: BC1-style RGB + BC4 A → 16-byte block

    encode_ms = VkImage → VkImage (dispatch + SSBO→compressed copy).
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

    enum class Bc4Mode
    {
        BC4, // 8-byte, selectable channel
        BC5, // 16-byte RG
        BC3, // 16-byte RGB+A
    };

    struct Bc4ComputeAvailability
    {
        bool supported = false;
        const char* reason = "not queried";
    };

    Bc4ComputeAvailability queryBc4Compute(VkPhysicalDevice physicalDevice);

    struct Bc4ComputeEncodeResult
    {
        bool success = false;
        std::string error;
        double encode_ms = 0.0; // VkImage → VkImage
    };

    class Bc4Compute
    {
    public:
        Bc4Compute() = default;
        ~Bc4Compute();

        Bc4Compute(const Bc4Compute&) = delete;
        Bc4Compute& operator=(const Bc4Compute&) = delete;

        bool create(VkPhysicalDevice physical, VkDevice device,
                    VkQueue queue, VkCommandPool pool, std::string& error);
        void destroy();
        bool ready() const { return m_pipeline_bc4 != VK_NULL_HANDLE; }

        // channel: 0=R 1=G 2=B 3=A (BC4 only). effort = bias-refine passes.
        Bc4ComputeEncodeResult encodeFromImage(
            Bc4Mode mode,
            VkImage src_image, VkImageView src_view,
            u32 width, u32 height,
            int channel, int effort,
            VkFormat bc_format,
            VkImage* out_image, VkImageView* out_view, VkDeviceMemory* out_memory,
            u8* out_blocks, u64 out_bytes);

    private:
        VkPhysicalDevice m_physical = VK_NULL_HANDLE;
        VkDevice m_device = VK_NULL_HANDLE;
        VkQueue m_queue = VK_NULL_HANDLE;
        VkCommandPool m_pool = VK_NULL_HANDLE;

        VkShaderModule m_shader_bc4 = VK_NULL_HANDLE;
        VkShaderModule m_shader_bc5 = VK_NULL_HANDLE;
        VkShaderModule m_shader_bc3 = VK_NULL_HANDLE;
        VkDescriptorSetLayout m_set_layout = VK_NULL_HANDLE;
        VkPipelineLayout m_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline m_pipeline_bc4 = VK_NULL_HANDLE;
        VkPipeline m_pipeline_bc5 = VK_NULL_HANDLE;
        VkPipeline m_pipeline_bc3 = VK_NULL_HANDLE;
        VkDescriptorPool m_desc_pool = VK_NULL_HANDLE;
        VkSampler m_sampler = VK_NULL_HANDLE;

        u32 findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const;
        void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags props,
                          VkBuffer& buffer, VkDeviceMemory& memory) const;
        void submitOneTime(const std::function<void(VkCommandBuffer)>& record) const;
    };

} // namespace bccompress
