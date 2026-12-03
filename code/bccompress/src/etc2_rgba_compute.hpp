/*
    ETC2 compute — Phase 5.

    Google etc2–style algorithm (Apache-2.0 lineage via mango). See info/LICENSE-ETC.md.
    encode_ms = VkImage (RGBA8) → VkImage (ETC2_RGB sampleable).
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

    struct Etc2RgbaComputeAvailability
    {
        bool supported = false;
        const char* reason = "not queried";
    };

    Etc2RgbaComputeAvailability queryEtc2RgbaCompute(VkPhysicalDevice physicalDevice);

    struct Etc2RgbaComputeEncodeResult
    {
        bool success = false;
        std::string error;
        double encode_ms = 0.0;
    };

    class Etc2RgbaCompute
    {
    public:
        Etc2RgbaCompute() = default;
        ~Etc2RgbaCompute();

        Etc2RgbaCompute(const Etc2RgbaCompute&) = delete;
        Etc2RgbaCompute& operator=(const Etc2RgbaCompute&) = delete;

        bool create(VkPhysicalDevice physical, VkDevice device,
                    VkQueue queue, VkCommandPool pool, std::string& error);
        void destroy();
        bool ready() const { return m_pipeline != VK_NULL_HANDLE; }

        Etc2RgbaComputeEncodeResult encodeFromImage(
            VkImage src_image, VkImageView src_view,
            u32 width, u32 height,
            VkFormat etc_format,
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
