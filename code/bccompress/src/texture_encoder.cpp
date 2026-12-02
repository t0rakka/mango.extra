#include "texture_encoder.hpp"
#include "bc1_compute.hpp"
#include "bc4_compute.hpp"
#include "bc6h_compute.hpp"
#include "bc7_compute.hpp"
#include "quality.hpp"

#include <cmath>
#include <cstring>
#include <functional>
#include <memory>

#include <mango/core/core.hpp>

using namespace mango;
using namespace mango::image;

namespace bccompress
{
namespace
{

    struct FormatEntry
    {
        u32 compression;
        const char* name;
    };

    // All BC modes we expose in the workbench (encode via mango CPU today).
    const FormatEntry g_formats[] =
    {
        { TextureCompression::BC1_UNORM,       "bc1" },
        { TextureCompression::BC1_UNORM_ALPHA, "bc1a" },
        { TextureCompression::BC2_UNORM,       "bc2" },
        { TextureCompression::BC3_UNORM,       "bc3" },
        { TextureCompression::BC4_UNORM,       "bc4" },
        { TextureCompression::BC5_UNORM,       "bc5" },
        { TextureCompression::BC6H_UF16,       "bc6h" },
        { TextureCompression::BC7_UNORM,       "bc7" },
    };

    bool formatIsSampleable(VkPhysicalDevice physical, VkFormat format)
    {
        if (format == VK_FORMAT_UNDEFINED)
            return false;

        VkFormatProperties props {};
        vkGetPhysicalDeviceFormatProperties(physical, format, &props);
        return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    }

} // namespace

    const char* backendName(EncodeBackend backend)
    {
        switch (backend)
        {
            case EncodeBackend::Cpu:     return "cpu";
            case EncodeBackend::Compute: return "compute";
            case EncodeBackend::Auto:    return "auto";
            default:                     return "none";
        }
    }

    const char* formatName(u32 compression)
    {
        for (const auto& e : g_formats)
        {
            if (e.compression == compression)
                return e.name;
        }
        return "unknown";
    }

    u32 compressionFromName(std::string_view name)
    {
        for (const auto& e : g_formats)
        {
            if (name == e.name)
                return e.compression;
        }
        return TextureCompression::NONE;
    }

    EncodeCapability TextureEncoder::query(VkPhysicalDevice physicalDevice, u32 compression)
    {
        EncodeCapability cap;
        cap.compression = compression;
        cap.name = formatName(compression);

        TextureCompression tc(compression);
        cap.vk_format = static_cast<VkFormat>(tc.vulkan);
        cap.encode_cpu = (tc.encodeBlock != nullptr) || (tc.encodeSurface != nullptr);
        cap.sample_gpu = formatIsSampleable(physicalDevice, cap.vk_format);

        if (compression == TextureCompression::BC1_UNORM ||
            compression == TextureCompression::BC1_UNORM_ALPHA)
        {
            cap.encode_compute = queryBc1Compute(physicalDevice).supported;
        }
        else if (compression == TextureCompression::BC3_UNORM ||
                 compression == TextureCompression::BC4_UNORM ||
                 compression == TextureCompression::BC5_UNORM)
        {
            cap.encode_compute = queryBc4Compute(physicalDevice).supported;
        }
        else if (compression == TextureCompression::BC6H_UF16)
        {
            cap.encode_compute = queryBc6hCompute(physicalDevice).supported;
        }
        else if (compression == TextureCompression::BC7_UNORM)
        {
            cap.encode_compute = queryBc7Compute(physicalDevice).supported;
        }

        return cap;
    }

    std::vector<EncodeCapability> TextureEncoder::queryAll(VkPhysicalDevice physicalDevice)
    {
        std::vector<EncodeCapability> out;
        out.reserve(std::size(g_formats));
        for (const auto& e : g_formats)
            out.push_back(query(physicalDevice, e.compression));
        return out;
    }

    TextureEncoder::TextureEncoder(VkPhysicalDevice physicalDevice, VkDevice device,
                                   VkQueue queue, VkCommandPool commandPool)
        : m_physical(physicalDevice)
        , m_device(device)
        , m_queue(queue)
        , m_pool(commandPool)
    {
    }

    TextureEncoder::~TextureEncoder()
    {
        delete m_bc1;
        m_bc1 = nullptr;
        delete m_bc4;
        m_bc4 = nullptr;
        delete m_bc6h;
        m_bc6h = nullptr;
        delete m_bc7;
        m_bc7 = nullptr;
    }

    bool TextureEncoder::ensureBc1Compute()
    {
        if (m_bc1_tried)
            return m_bc1 && m_bc1->ready();
        m_bc1_tried = true;
        m_bc1 = new Bc1Compute();
        if (!m_bc1->create(m_physical, m_device, m_queue, m_pool, m_bc1_error))
        {
            delete m_bc1;
            m_bc1 = nullptr;
            return false;
        }
        return true;
    }

    bool TextureEncoder::ensureBc4Compute()
    {
        if (m_bc4_tried)
            return m_bc4 && m_bc4->ready();
        m_bc4_tried = true;
        m_bc4 = new Bc4Compute();
        if (!m_bc4->create(m_physical, m_device, m_queue, m_pool, m_bc4_error))
        {
            delete m_bc4;
            m_bc4 = nullptr;
            return false;
        }
        return true;
    }

    bool TextureEncoder::ensureBc6hCompute()
    {
        if (m_bc6h_tried)
            return m_bc6h && m_bc6h->ready();
        m_bc6h_tried = true;
        m_bc6h = new Bc6hCompute();
        if (!m_bc6h->create(m_physical, m_device, m_queue, m_pool, m_bc6h_error))
        {
            delete m_bc6h;
            m_bc6h = nullptr;
            return false;
        }
        return true;
    }

    bool TextureEncoder::ensureBc7Compute()
    {
        if (m_bc7_tried)
            return m_bc7 && m_bc7->ready();
        m_bc7_tried = true;
        m_bc7 = new Bc7Compute();
        if (!m_bc7->create(m_physical, m_device, m_queue, m_pool, m_bc7_error))
        {
            delete m_bc7;
            m_bc7 = nullptr;
            return false;
        }
        return true;
    }

    u32 TextureEncoder::findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const
    {
        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceMemoryProperties(m_physical, &memProps);

        for (u32 i = 0; i < memProps.memoryTypeCount; ++i)
        {
            if ((typeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & props) == props)
            {
                return i;
            }
        }
        return 0;
    }

    void TextureEncoder::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                      VkMemoryPropertyFlags props,
                                      VkBuffer& buffer, VkDeviceMemory& memory) const
    {
        VkBufferCreateInfo bufferInfo
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        vkCreateBuffer(m_device, &bufferInfo, nullptr, &buffer);

        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(m_device, buffer, &req);

        VkMemoryAllocateInfo alloc
        {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = findMemoryType(req.memoryTypeBits, props),
        };
        vkAllocateMemory(m_device, &alloc, nullptr, &memory);
        vkBindBufferMemory(m_device, buffer, memory, 0);
    }

    void TextureEncoder::submitOneTime(const std::function<void(VkCommandBuffer)>& record) const
    {
        VkCommandBufferAllocateInfo alloc
        {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = m_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(m_device, &alloc, &cmd);

        VkCommandBufferBeginInfo begin
        {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkBeginCommandBuffer(cmd, &begin);
        record(cmd);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo submit
        {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
        };
        vkQueueSubmit(m_queue, 1, &submit, VK_NULL_HANDLE);
        vkQueueWaitIdle(m_queue);
        vkFreeCommandBuffers(m_device, m_pool, 1, &cmd);
    }

    bool TextureEncoder::uploadBlocks(EncodedTexture& out, mango::ConstMemory blocks, VkFormat format,
                                      u32 width, u32 height)
    {
        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMem = VK_NULL_HANDLE;
        createBuffer(blocks.size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            staging, stagingMem);

        void* mapped = nullptr;
        vkMapMemory(m_device, stagingMem, 0, blocks.size, 0, &mapped);
        std::memcpy(mapped, blocks.address, blocks.size);
        vkUnmapMemory(m_device, stagingMem);

        VkImageCreateInfo imageInfo
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = { width, height, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        vkCreateImage(m_device, &imageInfo, nullptr, &out.image);

        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(m_device, out.image, &req);

        VkMemoryAllocateInfo alloc
        {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
        };
        vkAllocateMemory(m_device, &alloc, nullptr, &out.memory);
        vkBindImageMemory(m_device, out.image, out.memory, 0);

        submitOneTime([&](VkCommandBuffer cmd)
        {
            VkImageMemoryBarrier toTransfer
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = out.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &toTransfer);

            VkBufferImageCopy region
            {
                .bufferOffset = 0,
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .imageExtent = { width, height, 1 },
            };
            vkCmdCopyBufferToImage(cmd, staging, out.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            VkImageMemoryBarrier toShader = toTransfer;
            toShader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &toShader);
        });

        vkDestroyBuffer(m_device, staging, nullptr);
        vkFreeMemory(m_device, stagingMem, nullptr);

        VkImageViewCreateInfo viewInfo
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = out.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        vkCreateImageView(m_device, &viewInfo, nullptr, &out.view);

        out.format = format;
        out.width = width;
        out.height = height;
        return true;
    }

    bool TextureEncoder::uploadRgba(EncodedTexture& out, const Surface& rgba)
    {
        const VkDeviceSize size = VkDeviceSize(rgba.width) * rgba.height * 4;
        TemporaryBitmap temp(rgba, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));

        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMem = VK_NULL_HANDLE;
        createBuffer(size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            staging, stagingMem);

        void* mapped = nullptr;
        vkMapMemory(m_device, stagingMem, 0, size, 0, &mapped);
        if (temp.stride == temp.width * 4)
        {
            std::memcpy(mapped, temp.image, size);
        }
        else
        {
            u8* dst = static_cast<u8*>(mapped);
            for (int y = 0; y < temp.height; ++y)
            {
                std::memcpy(dst + y * temp.width * 4, temp.address(0, y), temp.width * 4);
            }
        }
        vkUnmapMemory(m_device, stagingMem);

        const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        VkImageCreateInfo imageInfo
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = { u32(temp.width), u32(temp.height), 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        vkCreateImage(m_device, &imageInfo, nullptr, &out.image);

        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(m_device, out.image, &req);
        VkMemoryAllocateInfo alloc
        {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
        };
        vkAllocateMemory(m_device, &alloc, nullptr, &out.memory);
        vkBindImageMemory(m_device, out.image, out.memory, 0);

        submitOneTime([&](VkCommandBuffer cmd)
        {
            VkImageMemoryBarrier toTransfer
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = out.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &toTransfer);

            VkBufferImageCopy region
            {
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .imageExtent = { u32(temp.width), u32(temp.height), 1 },
            };
            vkCmdCopyBufferToImage(cmd, staging, out.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            VkImageMemoryBarrier toShader = toTransfer;
            toShader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &toShader);
        });

        vkDestroyBuffer(m_device, staging, nullptr);
        vkFreeMemory(m_device, stagingMem, nullptr);

        VkImageViewCreateInfo viewInfo
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = out.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        vkCreateImageView(m_device, &viewInfo, nullptr, &out.view);

        out.format = format;
        out.width = u32(temp.width);
        out.height = u32(temp.height);
        return true;
    }

    bool TextureEncoder::uploadRgbaSurface(EncodedTexture& out, const Surface& rgba)
    {
        return uploadRgba(out, rgba);
    }

    bool TextureEncoder::uploadFloatRgba(EncodedTexture& out, const Surface& rgba)
    {
        const bool use_fp16 = (rgba.format.type == Format::FLOAT16);
        const Format hostFmt = use_fp16
            ? Format(64, Format::FLOAT16, Format::RGBA, 16, 16, 16, 16)
            : Format(128, Format::FLOAT32, Format::RGBA, 32, 32, 32, 32);
        const VkFormat format = use_fp16
            ? VK_FORMAT_R16G16B16A16_SFLOAT
            : VK_FORMAT_R32G32B32A32_SFLOAT;
        const size_t bpp = use_fp16 ? 8u : 16u;

        TemporaryBitmap temp(rgba, hostFmt);
        const VkDeviceSize size = VkDeviceSize(temp.width) * VkDeviceSize(temp.height) * bpp;

        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMem = VK_NULL_HANDLE;
        createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            staging, stagingMem);

        void* mapped = nullptr;
        vkMapMemory(m_device, stagingMem, 0, size, 0, &mapped);
        if (temp.stride == size_t(temp.width) * bpp)
        {
            std::memcpy(mapped, temp.image, size_t(size));
        }
        else
        {
            u8* dst = static_cast<u8*>(mapped);
            for (int y = 0; y < temp.height; ++y)
                std::memcpy(dst + size_t(y) * size_t(temp.width) * bpp,
                    temp.address(0, y), size_t(temp.width) * bpp);
        }
        vkUnmapMemory(m_device, stagingMem);
        VkImageCreateInfo imageInfo
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = { u32(temp.width), u32(temp.height), 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        vkCreateImage(m_device, &imageInfo, nullptr, &out.image);

        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(m_device, out.image, &req);
        VkMemoryAllocateInfo alloc
        {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
        };
        vkAllocateMemory(m_device, &alloc, nullptr, &out.memory);
        vkBindImageMemory(m_device, out.image, out.memory, 0);

        submitOneTime([&](VkCommandBuffer cmd)
        {
            VkImageMemoryBarrier toTransfer
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = out.image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &toTransfer);

            VkBufferImageCopy region
            {
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .imageExtent = { u32(temp.width), u32(temp.height), 1 },
            };
            vkCmdCopyBufferToImage(cmd, staging, out.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            VkImageMemoryBarrier toShader = toTransfer;
            toShader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &toShader);
        });

        vkDestroyBuffer(m_device, staging, nullptr);
        vkFreeMemory(m_device, stagingMem, nullptr);

        VkImageViewCreateInfo viewInfo
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = out.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        vkCreateImageView(m_device, &viewInfo, nullptr, &out.view);

        out.format = format;
        out.width = u32(temp.width);
        out.height = u32(temp.height);
        return true;
    }

    EncodedTexture TextureEncoder::encode(const Surface& source, const EncodeOptions& options)
    {
        EncodedTexture out;
        EncodeReport& report = out.report;
        report.compression = options.compression;
        report.format_name = formatName(options.compression);
        report.effort = options.effort;
        report.width = u32(source.width);
        report.height = u32(source.height);

        EncodeCapability cap = query(m_physical, options.compression);
        report.vk_format = cap.vk_format;

        if (!cap.encode_cpu && !cap.encode_compute)
        {
            report.error = "No encoder available for this format.";
            return out;
        }

        TextureCompression tc(options.compression);
        if (tc.vulkan == 0 || cap.vk_format == VK_FORMAT_UNDEFINED)
        {
            report.error = "No Vulkan format mapping.";
            return out;
        }

        // --- encode blocks ---
        const u64 bytes = tc.getBlockBytes(source.width, source.height);
        report.block_bytes = bytes;
        Buffer blocks(bytes);

        const bool want_compute =
            (options.backend == EncodeBackend::Compute || options.backend == EncodeBackend::Auto) &&
            cap.encode_compute;
        const bool want_cpu =
            (options.backend == EncodeBackend::Cpu || options.backend == EncodeBackend::Auto) &&
            cap.encode_cpu;
        const bool force_compute = (options.backend == EncodeBackend::Compute);

        EncodeBackend backend = EncodeBackend::None;

        bool have_bc_image = false;
        std::unique_ptr<Bitmap> decoded;
        bool dec_ok = false;

        if (want_compute)
        {
            const bool is_bc1 =
                options.compression == TextureCompression::BC1_UNORM ||
                options.compression == TextureCompression::BC1_UNORM_ALPHA;
            const bool is_bc4_family =
                options.compression == TextureCompression::BC3_UNORM ||
                options.compression == TextureCompression::BC4_UNORM ||
                options.compression == TextureCompression::BC5_UNORM;
            const bool is_bc6h = options.compression == TextureCompression::BC6H_UF16;
            const bool is_bc7 = options.compression == TextureCompression::BC7_UNORM;

            const bool compute_ok = is_bc1 ? ensureBc1Compute()
                : is_bc4_family ? ensureBc4Compute()
                : is_bc6h ? ensureBc6hCompute()
                : is_bc7 ? ensureBc7Compute()
                : false;

            if (compute_ok)
            {
                EncodedTexture srcTex;
                const u64 tu0 = Time::us();
                const bool uploaded = is_bc6h ? uploadFloatRgba(srcTex, source)
                                              : uploadRgba(srcTex, source);
                if (!uploaded)
                {
                    if (force_compute)
                    {
                        report.error = "Failed to upload source for compute.";
                        return out;
                    }
                    report.warning = "Source upload for compute failed; using CPU.";
                }
                else
                {
                    report.upload_ms = double(Time::us() - tu0) / 1000.0;

                    bool gpu_ok = false;
                    double gpu_ms = 0.0;
                    std::string gpu_err;

                    if (is_bc1)
                    {
                        const bool punch = (options.compression == TextureCompression::BC1_UNORM_ALPHA);
                        auto gpu = m_bc1->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            punch, options.effort, cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_bc6h)
                    {
                        auto gpu = m_bc6h->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_bc7)
                    {
                        auto gpu = m_bc7->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else
                    {
                        Bc4Mode mode = Bc4Mode::BC4;
                        int channel = 0;
                        if (options.compression == TextureCompression::BC5_UNORM)
                            mode = Bc4Mode::BC5;
                        else if (options.compression == TextureCompression::BC3_UNORM)
                            mode = Bc4Mode::BC3;
                        auto gpu = m_bc4->encodeFromImage(
                            mode, srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            channel, options.effort, cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }

                    destroy(srcTex);

                    if (gpu_ok)
                    {
                        out.format = cap.vk_format;
                        out.width = u32(source.width);
                        out.height = u32(source.height);
                        have_bc_image = true;
                        backend = EncodeBackend::Compute;
                        report.encode_ms = gpu_ms;
                        report.display = DisplayPath::CompressedSample;
                    }
                    else if (force_compute)
                    {
                        report.error = gpu_err.empty() ? "Compute encode failed." : gpu_err;
                        return out;
                    }
                    else
                    {
                        report.warning = gpu_err.empty()
                            ? "compute encode failed; using CPU."
                            : (gpu_err + " — using CPU.");
                    }
                }
            }
            else if (force_compute)
            {
                if (is_bc1)
                    report.error = m_bc1_error.empty() ? "BC1 compute init failed." : m_bc1_error;
                else if (is_bc4_family)
                    report.error = m_bc4_error.empty() ? "BC4-family compute init failed." : m_bc4_error;
                else if (is_bc6h)
                    report.error = m_bc6h_error.empty() ? "BC6H compute init failed." : m_bc6h_error;
                else if (is_bc7)
                    report.error = m_bc7_error.empty() ? "BC7 compute init failed." : m_bc7_error;
                else
                    report.error = "Compute backend not implemented for this format.";
                return out;
            }
            else if (is_bc1 && !m_bc1_error.empty())
            {
                report.warning = m_bc1_error + " — using CPU.";
            }
            else if (is_bc4_family && !m_bc4_error.empty())
            {
                report.warning = m_bc4_error + " — using CPU.";
            }
            else if (is_bc6h && !m_bc6h_error.empty())
            {
                report.warning = m_bc6h_error + " — using CPU.";
            }
            else if (is_bc7 && !m_bc7_error.empty())
            {
                report.warning = m_bc7_error + " — using CPU.";
            }
        }

        if (backend == EncodeBackend::None && want_cpu)
        {
            const u64 t0 = Time::us();
            auto status = tc.compress(blocks, source);
            if (!status)
            {
                report.error = status.info.empty() ? "CPU compress failed." : status.info;
                return out;
            }
            report.encode_ms = double(Time::us() - t0) / 1000.0;
            backend = EncodeBackend::Cpu;
        }

        if (backend == EncodeBackend::None)
        {
            report.error = "No usable encode backend.";
            return out;
        }

        report.backend = backend;
        report.backend_name = backendName(backend);

        // --- quality: CPU-decompress for metrics + A/B preview ---
        const u64 tq0 = Time::us();
        decoded = std::make_unique<Bitmap>(source.width, source.height, tc.format);
        auto dec = tc.decompress(*decoded, blocks);
        dec_ok = bool(dec);
        if (dec_ok)
        {
            const bool hdr = (options.compression == TextureCompression::BC6H_UF16 ||
                              options.compression == TextureCompression::BC6H_SF16);

            Bitmap preview(source.width, source.height,
                Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
            if (hdr)
            {
                tonemapToRgba8(*decoded, preview, 1.0f);
                QualityMetrics qm = compareSurfacesMsle(source, *decoded);
                report.mse = qm.mse;       // MSLE
                report.psnr_db = qm.psnr_db; // -10*log10(MSLE)
                report.quality_valid = qm.valid;
            }
            else
            {
                TemporaryBitmap decoded8(*decoded, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                preview.blit(0, 0, decoded8);
                QualityMetrics qm = compareSurfaces(source, *decoded);
                report.mse = qm.mse;
                report.psnr_db = qm.psnr_db;
                report.quality_valid = qm.valid;
            }

            out.decoded_rgba.resize(size_t(preview.width) * size_t(preview.height) * 4);
            if (preview.stride == size_t(preview.width) * 4)
            {
                std::memcpy(out.decoded_rgba.data(), preview.image, out.decoded_rgba.size());
            }
            else
            {
                for (int y = 0; y < preview.height; ++y)
                {
                    std::memcpy(out.decoded_rgba.data() + size_t(y) * size_t(preview.width) * 4,
                        preview.address(0, y), size_t(preview.width) * 4);
                }
            }
        }
        report.quality_ms = double(Time::us() - tq0) / 1000.0;

        // Encoded BC image is useless for display if the device cannot sample it.
        if (have_bc_image && !cap.sample_gpu)
        {
            if (out.view)
                vkDestroyImageView(m_device, out.view, nullptr);
            if (out.image)
                vkDestroyImage(m_device, out.image, nullptr);
            if (out.memory)
                vkFreeMemory(m_device, out.memory, nullptr);
            out.view = VK_NULL_HANDLE;
            out.image = VK_NULL_HANDLE;
            out.memory = VK_NULL_HANDLE;
            out.format = VK_FORMAT_UNDEFINED;
            have_bc_image = false;
        }

        // --- Display upload (sampleable BC, or CPU-decode → RGBA + orange badge) ---
        if (!have_bc_image)
        {
            const u64 tu0 = Time::us();
            if (cap.sample_gpu)
            {
                if (!uploadBlocks(out, blocks, cap.vk_format, u32(source.width), u32(source.height)))
                {
                    report.error = "Failed to upload compressed blocks.";
                    destroy(out);
                    return out;
                }
                report.display = DisplayPath::CompressedSample;
            }
            else
            {
                if (!options.allow_display_fallback)
                {
                    report.error = "GPU cannot sample this format and display fallback is disabled.";
                    return out;
                }
                if (!dec_ok || out.decoded_rgba.empty())
                {
                    report.error = "GPU cannot sample format; CPU decompress also failed.";
                    return out;
                }

                Bitmap display8(source.width, source.height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                if (display8.stride == size_t(display8.width) * 4)
                {
                    std::memcpy(display8.image, out.decoded_rgba.data(), out.decoded_rgba.size());
                }
                else
                {
                    for (int y = 0; y < display8.height; ++y)
                    {
                        std::memcpy(display8.address(0, y),
                            out.decoded_rgba.data() + size_t(y) * size_t(display8.width) * 4,
                            size_t(display8.width) * 4);
                    }
                }
                markNoHwSampleBadge(display8);
                if (display8.stride == size_t(display8.width) * 4)
                {
                    std::memcpy(out.decoded_rgba.data(), display8.image, out.decoded_rgba.size());
                }
                else
                {
                    for (int y = 0; y < display8.height; ++y)
                    {
                        std::memcpy(out.decoded_rgba.data() + size_t(y) * size_t(display8.width) * 4,
                            display8.address(0, y), size_t(display8.width) * 4);
                    }
                }

                if (!uploadRgba(out, display8))
                {
                    report.error = "Fallback RGBA upload failed.";
                    destroy(out);
                    return out;
                }
                report.display = DisplayPath::CpuDecodeUpload;
                std::string warn = fmt::format(
                    "WARNING: GPU cannot sample {} ({}) — CPU decompress + RGBA re-upload (orange badge).",
                    report.format_name, mango::vulkan::getString(cap.vk_format));
                if (!report.warning.empty())
                    report.warning += " | ";
                report.warning += warn;
            }
            report.upload_ms = double(Time::us() - tu0) / 1000.0;
        }

        report.success = true;
        return out;
    }

    void TextureEncoder::destroy(EncodedTexture& texture)
    {
        if (m_device == VK_NULL_HANDLE)
            return;

        if (texture.view)
            vkDestroyImageView(m_device, texture.view, nullptr);
        if (texture.image)
            vkDestroyImage(m_device, texture.image, nullptr);
        if (texture.memory)
            vkFreeMemory(m_device, texture.memory, nullptr);

        texture.image = VK_NULL_HANDLE;
        texture.view = VK_NULL_HANDLE;
        texture.memory = VK_NULL_HANDLE;
        texture.format = VK_FORMAT_UNDEFINED;
        texture.width = 0;
        texture.height = 0;
        texture.decoded_rgba.clear();
        // keep report
    }

    std::string reportCsvHeader()
    {
        return "format,backend,effort,width,height,encode_ms,upload_ms,quality_ms,psnr_db,mse,block_kb,display";
    }

    std::string reportCsvLine(const EncodeReport& r)
    {
        const char* display = r.display == DisplayPath::CompressedSample ? "sample" : "fallback";
        return fmt::format("{},{},{},{},{},{:.3f},{:.3f},{:.3f},{:.3f},{:.6g},{},{}",
            r.format_name, r.backend_name, r.effort, r.width, r.height,
            r.encode_ms, r.upload_ms, r.quality_ms,
            r.quality_valid ? r.psnr_db : -1.0,
            r.quality_valid ? r.mse : -1.0,
            r.block_bytes / 1024,
            display);
    }

    void printReport(const EncodeReport& r)
    {
        if (r.backend == EncodeBackend::Compute)
            printLine("encode:   {:.2f} ms  (compute VkImage→VkImage)", r.encode_ms);
        else
            printLine("encode:   {:.2f} ms  (cpu mem→mem)", r.encode_ms);
        if (r.encode_ms > 0.0 && r.width && r.height)
        {
            const double mps = (double(r.width) * double(r.height) * 1e-3) / r.encode_ms;
            printLine("throughput: {:.1f} MP/s", mps);
        }
        printLine("upload:   {:.2f} ms  ({})", r.upload_ms,
            r.backend == EncodeBackend::Compute ? "host→src (setup)"
            : (r.display == DisplayPath::CompressedSample ? "blocks→VkImage" : "cpu-decode-upload"));
        printLine("quality:  {:.2f} ms", r.quality_ms);
        if (r.quality_valid)
        {
            const bool hdr = (r.compression == TextureCompression::BC6H_UF16 ||
                              r.compression == TextureCompression::BC6H_SF16);
            if (hdr)
            {
                if (std::isfinite(r.psnr_db))
                    printLine("MSLE:     {:.6g}  (score {:.2f} dB)", r.mse, r.psnr_db);
                else
                    printLine("MSLE:     0  (bit-exact)");
            }
            else if (std::isfinite(r.psnr_db))
                printLine("PSNR:     {:.2f} dB  (MSE {:.6g})", r.psnr_db, r.mse);
            else
                printLine("PSNR:     inf  (bit-exact)");
        }
        printLine("blocks:   {} KB", r.block_bytes / 1024);
        printLine("display:  {}",
            r.display == DisplayPath::CompressedSample ? "HW sample"
                                                       : "CPU decode→RGBA (no HW sample)");
        // CSV kept for chart dumps later — omit from console (distracts from result lines)
        // printLine("csv: {}", reportCsvHeader());
        // printLine("csv: {}", reportCsvLine(r));
        if (!r.warning.empty())
            printLine(Print::Warning, "{}", r.warning);
    }

} // namespace bccompress

