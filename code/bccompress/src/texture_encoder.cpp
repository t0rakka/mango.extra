#include "texture_encoder.hpp"
#include "bc1_compute.hpp"

#include <cstring>
#include <functional>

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
            auto bc1 = queryBc1Compute(physicalDevice);
            cap.encode_compute = bc1.supported;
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

    TextureEncoder::~TextureEncoder() = default;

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
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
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
            toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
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
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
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
            toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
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

        // --- encode blocks (compute preferred when available) ---
        const u64 bytes = tc.getBlockBytes(source.width, source.height);
        report.block_bytes = bytes;
        Buffer blocks(bytes);

        const u64 t0 = Time::us();

        EncodeBackend backend = EncodeBackend::None;
        if (options.prefer_compute && cap.encode_compute)
        {
            // Placeholder: compute path not implemented yet.
            report.warning = "compute requested but unavailable; using CPU.";
        }

        if (backend == EncodeBackend::None && cap.encode_cpu)
        {
            auto status = tc.compress(blocks, source);
            if (!status)
            {
                report.error = status.info.empty() ? "CPU compress failed." : status.info;
                return out;
            }
            backend = EncodeBackend::Cpu;
        }

        if (backend == EncodeBackend::None)
        {
            report.error = "No usable encode backend.";
            return out;
        }

        const u64 t1 = Time::us();
        report.encode_ms = double(t1 - t0) / 1000.0;
        report.backend = backend;
        report.backend_name = backendName(backend);

        // --- upload / display ---
        if (cap.sample_gpu)
        {
            if (!uploadBlocks(out, blocks, cap.vk_format, u32(source.width), u32(source.height)))
            {
                report.error = "Failed to upload compressed blocks.";
                destroy(out);
                return out;
            }
            report.display = DisplayPath::CompressedSample;
            report.success = true;
            return out;
        }

        if (!options.allow_display_fallback)
        {
            report.error = "GPU cannot sample this format and display fallback is disabled.";
            return out;
        }

        // Expensive verification path: CPU decompress → RGBA VkImage.
        Bitmap decoded(source.width, source.height, tc.format);
        auto dec = tc.decompress(decoded, blocks);
        if (!dec)
        {
            report.error = "GPU cannot sample format; CPU decompress also failed.";
            return out;
        }

        if (!uploadRgba(out, decoded))
        {
            report.error = "Fallback RGBA upload failed.";
            destroy(out);
            return out;
        }

        report.display = DisplayPath::CpuDecodeUpload;
        report.warning = fmt::format(
            "WARNING: GPU cannot sample {} ({}) — used CPU decompress + RGBA re-upload (expensive round-trip for visual verify).",
            report.format_name, mango::vulkan::getString(cap.vk_format));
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

        texture = {};
    }

} // namespace bccompress
