/*
    BC1 compute encoder — Phase 1.

    Product path timed in encode_ms:
      sampleable RGBA VkImage → compute → SSBO → CopyBufferToImage → BC1 VkImage

    Host source upload and quality readback are outside encode_ms
    (workbench file path / PSNR only).

    Kernel is original (see info/LICENSE-BC1.md).
*/
#pragma once

#include <functional>
#include <string>

#include <mango/core/configure.hpp>
#include <mango/image/image.hpp>
#include <mango/vulkan/vulkan.hpp>

namespace bccompress
{

    using mango::u32;
    using mango::u64;
    using mango::u8;

    struct Bc1ComputeAvailability
    {
        bool supported = false;
        const char* reason = "not queried";
    };

    Bc1ComputeAvailability queryBc1Compute(VkPhysicalDevice physicalDevice);

    struct Bc1ComputeEncodeResult
    {
        bool success = false;
        std::string error;
        // Dispatch + SSBO→BC CopyBufferToImage + queue wait (VkImage → VkImage).
        double encode_ms = 0.0;
    };

    // Owns Vulkan compute pipeline; create once per device, reuse.
    class Bc1Compute
    {
    public:
        Bc1Compute() = default;
        ~Bc1Compute();

        Bc1Compute(const Bc1Compute&) = delete;
        Bc1Compute& operator=(const Bc1Compute&) = delete;

        bool create(VkPhysicalDevice physical, VkDevice device,
                    VkQueue queue, VkCommandPool pool, std::string& error);
        void destroy();
        bool ready() const { return m_pipeline != VK_NULL_HANDLE; }

        // src must be SHADER_READ_ONLY_OPTIMAL, sampled RGBA8 view.
        // Creates BC image/view/memory on *out_image / *out_view / *out_memory.
        // If out_blocks != nullptr, copies SSBO to host AFTER the timed GPU path (quality).
        Bc1ComputeEncodeResult encodeFromImage(
            VkImage src_image, VkImageView src_view,
            u32 width, u32 height,
            bool punch_alpha, int effort,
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
