#include "texture_encoder.hpp"
#include "bc1_compute.hpp"
#include "bc4_compute.hpp"
#include "bc6h_compute.hpp"
#include "bc7_compute.hpp"
#include "etc1_compute.hpp"
#include "eac_compute.hpp"
#include "etc2_compute.hpp"
#include "etc2_a1_compute.hpp"
#include "etc2_rgba_compute.hpp"
#include "eac_rg_compute.hpp"
#include "astc_niepp_compute.hpp"
#include "astc_niepp2_compute.hpp"
#include "astc_arm_compute.hpp"
#include "astc_hdr_compute.hpp"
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
        { TextureCompression::ETC1_RGB,        "etc1" },
        { TextureCompression::ETC2_RGB,        "etc2" },
        { TextureCompression::ETC2_SRGB,       "etc2_srgb" },
        { TextureCompression::ETC2_RGB_ALPHA1, "etc2_a1" },
        { TextureCompression::ETC2_SRGB_ALPHA1,"etc2_a1_srgb" },
        { TextureCompression::ETC2_RGBA,       "etc2_rgba" },
        { TextureCompression::ETC2_SRGB_ALPHA8,"etc2_rgba_srgb" },
        { TextureCompression::EAC_R11,         "eac" },
        { TextureCompression::EAC_SIGNED_R11,  "eac_signed" },
        { TextureCompression::EAC_RG11,        "eac_rg" },
        { TextureCompression::EAC_SIGNED_RG11, "eac_rg_signed" },
        { TextureCompression::ASTC_UNORM_4x4,  "astc_niepp" },
        { TextureCompression::ASTC_UNORM_4x4,  "astc_niepp2" },
        { TextureCompression::ASTC_UNORM_4x4,  "astc" }, // alias → niepp
        { TextureCompression::ASTC_FLOAT_4x4,  "astc_hdr" },
        { TextureCompression::ASTC_FLOAT_4x4,  "astc_hdr_4x4" },
        // astc_arm footprints (codec selected by name / --block)
        { TextureCompression::ASTC_UNORM_4x4,   "astc_arm" },
        { TextureCompression::ASTC_UNORM_4x4,   "astc_arm_4x4" },
        { TextureCompression::ASTC_UNORM_5x4,   "astc_arm_5x4" },
        { TextureCompression::ASTC_UNORM_5x5,   "astc_arm_5x5" },
        { TextureCompression::ASTC_UNORM_6x5,   "astc_arm_6x5" },
        { TextureCompression::ASTC_UNORM_6x6,   "astc_arm_6x6" },
        { TextureCompression::ASTC_UNORM_8x5,   "astc_arm_8x5" },
        { TextureCompression::ASTC_UNORM_8x6,   "astc_arm_8x6" },
        { TextureCompression::ASTC_UNORM_8x8,   "astc_arm_8x8" },
        { TextureCompression::ASTC_UNORM_10x5,  "astc_arm_10x5" },
        { TextureCompression::ASTC_UNORM_10x6,  "astc_arm_10x6" },
        { TextureCompression::ASTC_UNORM_10x8,  "astc_arm_10x8" },
        { TextureCompression::ASTC_UNORM_10x10, "astc_arm_10x10" },
        { TextureCompression::ASTC_UNORM_12x10, "astc_arm_12x10" },
        { TextureCompression::ASTC_UNORM_12x12, "astc_arm_12x12" },
    };

    EncodeCodec codecForFormatName(std::string_view name)
    {
        if (name.rfind("astc_arm", 0) == 0)
            return EncodeCodec::AstcArm;
        if (name == "astc_niepp2")
            return EncodeCodec::AstcNiepp2;
        if (name == "astc_niepp" || name == "astc")
            return EncodeCodec::AstcNiepp;
        if (name == "astc_hdr" || name == "astc_hdr_4x4")
            return EncodeCodec::AstcHdr;
        return EncodeCodec::Default;
    }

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

    EncodeCodec codecFromName(std::string_view name)
    {
        return codecForFormatName(name);
    }

    const char* formatNameFromOptions(const EncodeOptions& options)
    {
        if (options.codec == EncodeCodec::AstcNiepp)
            return "astc_niepp";
        if (options.codec == EncodeCodec::AstcNiepp2)
            return "astc_niepp2";
        if (options.codec == EncodeCodec::AstcHdr)
            return "astc_hdr";
        if (options.codec == EncodeCodec::AstcArm)
        {
            TextureCompression tc(options.compression);
            // Prefer exact table name when present
            for (const auto& e : g_formats)
            {
                if (e.compression == options.compression &&
                    std::string_view(e.name).rfind("astc_arm", 0) == 0 &&
                    std::string_view(e.name) != "astc_arm")
                    return e.name;
            }
            return "astc_arm";
        }
        return formatName(options.compression);
    }

    EncodeCapability TextureEncoder::query(VkPhysicalDevice physicalDevice, u32 compression)
    {
        EncodeCapability cap;
        cap.compression = compression;
        cap.name = formatName(compression);

        TextureCompression tc(compression);
        cap.vk_format = static_cast<VkFormat>(tc.vulkan);
        // ETC1 has no dedicated VkFormat — sample as ETC2 RGB (bitstream-compatible).
        if (compression == TextureCompression::ETC1_RGB)
            cap.vk_format = VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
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
        else if (compression == TextureCompression::ETC1_RGB)
        {
            cap.encode_compute = queryEtc1Compute(physicalDevice).supported;
        }
        else if (compression == TextureCompression::ETC2_RGB ||
                 compression == TextureCompression::ETC2_SRGB)
        {
            cap.encode_compute = queryEtc2Compute(physicalDevice).supported;
        }
        else if (compression == TextureCompression::ETC2_RGB_ALPHA1 ||
                 compression == TextureCompression::ETC2_SRGB_ALPHA1)
        {
            cap.encode_compute = queryEtc2A1Compute(physicalDevice).supported;
        }
        else if (compression == TextureCompression::ETC2_RGBA ||
                 compression == TextureCompression::ETC2_SRGB_ALPHA8)
        {
            cap.encode_compute = queryEtc2RgbaCompute(physicalDevice).supported;
        }
        else if (compression == TextureCompression::EAC_R11 ||
                 compression == TextureCompression::EAC_SIGNED_R11)
        {
            cap.encode_compute = queryEacCompute(physicalDevice).supported;
        }
        else if (compression == TextureCompression::EAC_RG11 ||
                 compression == TextureCompression::EAC_SIGNED_RG11)
        {
            cap.encode_compute = queryEacRgCompute(physicalDevice).supported;
        }
        // ASTC HDR 4x4
        if (compression == TextureCompression::ASTC_FLOAT_4x4)
        {
            cap.encode_compute = queryAstcHdrCompute(physicalDevice).supported;
        }

        // ASTC footprints
        if (compression == TextureCompression::ASTC_UNORM_4x4 ||
            compression == TextureCompression::ASTC_UNORM_5x4 ||
            compression == TextureCompression::ASTC_UNORM_5x5 ||
            compression == TextureCompression::ASTC_UNORM_6x5 ||
            compression == TextureCompression::ASTC_UNORM_6x6 ||
            compression == TextureCompression::ASTC_UNORM_8x5 ||
            compression == TextureCompression::ASTC_UNORM_8x6 ||
            compression == TextureCompression::ASTC_UNORM_8x8 ||
            compression == TextureCompression::ASTC_UNORM_10x5 ||
            compression == TextureCompression::ASTC_UNORM_10x6 ||
            compression == TextureCompression::ASTC_UNORM_10x8 ||
            compression == TextureCompression::ASTC_UNORM_10x10 ||
            compression == TextureCompression::ASTC_UNORM_12x10 ||
            compression == TextureCompression::ASTC_UNORM_12x12)
        {
            // niepp is 4x4-only; arm covers all footprints
            if (compression == TextureCompression::ASTC_UNORM_4x4)
                cap.encode_compute =
                    queryAstcNieppCompute(physicalDevice).supported ||
                    queryAstcNiepp2Compute(physicalDevice).supported ||
                    queryAstcArmCompute(physicalDevice).supported;
            else
                cap.encode_compute = queryAstcArmCompute(physicalDevice).supported;
        }

        return cap;
    }

    std::vector<EncodeCapability> TextureEncoder::queryAll(VkPhysicalDevice physicalDevice)
    {
        std::vector<EncodeCapability> out;
        out.reserve(std::size(g_formats));
        for (const auto& e : g_formats)
        {
            if (std::string_view(e.name) == "astc" ||
                std::string_view(e.name) == "astc_hdr_4x4")
                continue; // alias only
            EncodeCapability cap = query(physicalDevice, e.compression);
            cap.name = e.name;
            if (std::string_view(e.name).rfind("astc_arm", 0) == 0)
                cap.encode_compute = queryAstcArmCompute(physicalDevice).supported;
            else if (std::string_view(e.name) == "astc_niepp")
                cap.encode_compute = queryAstcNieppCompute(physicalDevice).supported;
            else if (std::string_view(e.name) == "astc_niepp2")
                cap.encode_compute = queryAstcNiepp2Compute(physicalDevice).supported;
            else if (std::string_view(e.name) == "astc_hdr" ||
                     std::string_view(e.name) == "astc_hdr_4x4")
                cap.encode_compute = queryAstcHdrCompute(physicalDevice).supported;
            out.push_back(cap);
        }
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
        delete m_etc1;
        m_etc1 = nullptr;
        delete m_eac;
        m_eac = nullptr;
        delete m_etc2;
        m_etc2 = nullptr;
        delete m_etc2_a1;
        m_etc2_a1 = nullptr;
        delete m_etc2_rgba;
        m_etc2_rgba = nullptr;
        delete m_eac_rg;
        m_eac_rg = nullptr;
        delete m_astc_niepp;
        m_astc_niepp = nullptr;
        delete m_astc_niepp2;
        m_astc_niepp2 = nullptr;
        delete m_astc_arm;
        m_astc_arm = nullptr;
        delete m_astc_hdr;
        m_astc_hdr = nullptr;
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

    bool TextureEncoder::ensureEtc1Compute()
    {
        if (m_etc1_tried)
            return m_etc1 && m_etc1->ready();
        m_etc1_tried = true;
        m_etc1 = new Etc1Compute();
        if (!m_etc1->create(m_physical, m_device, m_queue, m_pool, m_etc1_error))
        {
            delete m_etc1;
            m_etc1 = nullptr;
            return false;
        }
        return true;
    }

    
    
    bool TextureEncoder::ensureEtc2A1Compute()
    {
        if (m_etc2_a1_tried) return m_etc2_a1 && m_etc2_a1->ready();
        m_etc2_a1_tried = true;
        m_etc2_a1 = new Etc2A1Compute();
        if (!m_etc2_a1->create(m_physical, m_device, m_queue, m_pool, m_etc2_a1_error))
        { delete m_etc2_a1; m_etc2_a1 = nullptr; return false; }
        return true;
    }
    bool TextureEncoder::ensureEtc2RgbaCompute()
    {
        if (m_etc2_rgba_tried) return m_etc2_rgba && m_etc2_rgba->ready();
        m_etc2_rgba_tried = true;
        m_etc2_rgba = new Etc2RgbaCompute();
        if (!m_etc2_rgba->create(m_physical, m_device, m_queue, m_pool, m_etc2_rgba_error))
        { delete m_etc2_rgba; m_etc2_rgba = nullptr; return false; }
        return true;
    }
    bool TextureEncoder::ensureEacRgCompute()
    {
        if (m_eac_rg_tried) return m_eac_rg && m_eac_rg->ready();
        m_eac_rg_tried = true;
        m_eac_rg = new EacRgCompute();
        if (!m_eac_rg->create(m_physical, m_device, m_queue, m_pool, m_eac_rg_error))
        { delete m_eac_rg; m_eac_rg = nullptr; return false; }
        return true;
    }

    bool TextureEncoder::ensureEtc2Compute()
    {
        if (m_etc2_tried)
            return m_etc2 && m_etc2->ready();
        m_etc2_tried = true;
        m_etc2 = new Etc2Compute();
        if (!m_etc2->create(m_physical, m_device, m_queue, m_pool, m_etc2_error))
        {
            delete m_etc2;
            m_etc2 = nullptr;
            return false;
        }
        return true;
    }

    bool TextureEncoder::ensureEacCompute()
    {
        if (m_eac_tried)
            return m_eac && m_eac->ready();
        m_eac_tried = true;
        m_eac = new EacCompute();
        if (!m_eac->create(m_physical, m_device, m_queue, m_pool, m_eac_error))
        {
            delete m_eac;
            m_eac = nullptr;
            return false;
        }
        return true;
    }

    bool TextureEncoder::ensureAstcNieppCompute()
    {
        if (m_astc_niepp_tried)
            return m_astc_niepp && m_astc_niepp->ready();
        m_astc_niepp_tried = true;
        m_astc_niepp = new AstcNieppCompute();
        if (!m_astc_niepp->create(m_physical, m_device, m_queue, m_pool, m_astc_niepp_error))
        {
            delete m_astc_niepp;
            m_astc_niepp = nullptr;
            return false;
        }
        return true;
    }

    bool TextureEncoder::ensureAstcNiepp2Compute()
    {
        if (m_astc_niepp2_tried)
            return m_astc_niepp2 && m_astc_niepp2->ready();
        m_astc_niepp2_tried = true;
        m_astc_niepp2 = new AstcNiepp2Compute();
        if (!m_astc_niepp2->create(m_physical, m_device, m_queue, m_pool, m_astc_niepp2_error))
        {
            delete m_astc_niepp2;
            m_astc_niepp2 = nullptr;
            return false;
        }
        return true;
    }

    bool TextureEncoder::ensureAstcArmCompute()
    {
        if (m_astc_arm_tried)
            return m_astc_arm && m_astc_arm->ready();
        m_astc_arm_tried = true;
        m_astc_arm = new AstcArmCompute();
        if (!m_astc_arm->create(m_physical, m_device, m_queue, m_pool, m_astc_arm_error))
        {
            delete m_astc_arm;
            m_astc_arm = nullptr;
            return false;
        }
        return true;
    }

    bool TextureEncoder::ensureAstcHdrCompute()
    {
        if (m_astc_hdr_tried)
            return m_astc_hdr && m_astc_hdr->ready();
        m_astc_hdr_tried = true;
        m_astc_hdr = new AstcHdrCompute();
        if (!m_astc_hdr->create(m_physical, m_device, m_queue, m_pool, m_astc_hdr_error))
        {
            delete m_astc_hdr;
            m_astc_hdr = nullptr;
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
        report.format_name = formatNameFromOptions(options);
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
        if (cap.vk_format == VK_FORMAT_UNDEFINED)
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
            const bool is_etc1 = options.compression == TextureCompression::ETC1_RGB;
            const bool is_etc2 = options.compression == TextureCompression::ETC2_RGB ||
                options.compression == TextureCompression::ETC2_SRGB;
            const bool is_etc2_a1 = options.compression == TextureCompression::ETC2_RGB_ALPHA1 ||
                options.compression == TextureCompression::ETC2_SRGB_ALPHA1;
            const bool is_etc2_rgba = options.compression == TextureCompression::ETC2_RGBA ||
                options.compression == TextureCompression::ETC2_SRGB_ALPHA8;
            const bool is_eac = options.compression == TextureCompression::EAC_R11 ||
                options.compression == TextureCompression::EAC_SIGNED_R11;
            const bool is_eac_rg = options.compression == TextureCompression::EAC_RG11 ||
                options.compression == TextureCompression::EAC_SIGNED_RG11;
            const bool is_astc_arm = options.codec == EncodeCodec::AstcArm;
            const bool is_astc_niepp = options.codec == EncodeCodec::AstcNiepp &&
                options.compression == TextureCompression::ASTC_UNORM_4x4;
            const bool is_astc_niepp2 = options.codec == EncodeCodec::AstcNiepp2 &&
                options.compression == TextureCompression::ASTC_UNORM_4x4;
            const bool is_astc_hdr = options.codec == EncodeCodec::AstcHdr &&
                options.compression == TextureCompression::ASTC_FLOAT_4x4;
            const bool is_astc = is_astc_arm || is_astc_niepp || is_astc_niepp2 || is_astc_hdr;

            const bool compute_ok = is_bc1 ? ensureBc1Compute()
                : is_bc4_family ? ensureBc4Compute()
                : is_bc6h ? ensureBc6hCompute()
                : is_bc7 ? ensureBc7Compute()
                : is_etc1 ? ensureEtc1Compute()
                : is_etc2 ? ensureEtc2Compute()
                : is_etc2_a1 ? ensureEtc2A1Compute()
                : is_etc2_rgba ? ensureEtc2RgbaCompute()
                : is_eac ? ensureEacCompute()
                : is_eac_rg ? ensureEacRgCompute()
                : is_astc_arm ? ensureAstcArmCompute()
                : is_astc_niepp ? ensureAstcNieppCompute()
                : is_astc_niepp2 ? ensureAstcNiepp2Compute()
                : is_astc_hdr ? ensureAstcHdrCompute()
                : false;

            if (compute_ok)
            {
                EncodedTexture srcTex;
                const u64 tu0 = Time::us();
                const bool uploaded = (is_bc6h || is_astc_hdr)
                    ? uploadFloatRgba(srcTex, source)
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
                    else if (is_etc1)
                    {
                        auto gpu = m_etc1->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_etc2)
                    {
                        auto gpu = m_etc2->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_etc2_a1)
                    {
                        auto gpu = m_etc2_a1->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_etc2_rgba)
                    {
                        auto gpu = m_etc2_rgba->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_eac)
                    {
                        const u32 signed_mode =
                            (options.compression == TextureCompression::EAC_SIGNED_R11) ? 1u : 0u;
                        auto gpu = m_eac->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            0u, signed_mode,
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_eac_rg)
                    {
                        const u32 signed_mode =
                            (options.compression == TextureCompression::EAC_SIGNED_RG11) ? 1u : 0u;
                        auto gpu = m_eac_rg->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            signed_mode,
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_astc_arm)
                    {
                        TextureCompression tc_astc(options.compression);
                        auto gpu = m_astc_arm->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            tc_astc.width, tc_astc.height,
                            options.effort,
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_astc_niepp)
                    {
                        auto gpu = m_astc_niepp->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_astc_niepp2)
                    {
                        auto gpu = m_astc_niepp2->encodeFromImage(
                            srcTex.image, srcTex.view,
                            u32(source.width), u32(source.height),
                            cap.vk_format,
                            &out.image, &out.view, &out.memory,
                            blocks.data(), bytes);
                        gpu_ok = gpu.success;
                        gpu_ms = gpu.encode_ms;
                        gpu_err = gpu.error;
                    }
                    else if (is_astc_hdr)
                    {
                        auto gpu = m_astc_hdr->encodeFromImage(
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
                else if (is_etc1)
                    report.error = m_etc1_error.empty() ? "ETC1 compute init failed." : m_etc1_error;
                else if (is_etc2)
                    report.error = m_etc2_error.empty() ? "ETC2 compute init failed." : m_etc2_error;
                else if (is_etc2_a1)
                    report.error = m_etc2_a1_error.empty() ? "ETC2 A1 compute init failed." : m_etc2_a1_error;
                else if (is_etc2_rgba)
                    report.error = m_etc2_rgba_error.empty() ? "ETC2 RGBA compute init failed." : m_etc2_rgba_error;
                else if (is_eac)
                    report.error = m_eac_error.empty() ? "EAC compute init failed." : m_eac_error;
                else if (is_eac_rg)
                    report.error = m_eac_rg_error.empty() ? "EAC RG compute init failed." : m_eac_rg_error;
                else if (is_astc_arm)
                    report.error = m_astc_arm_error.empty() ? "ASTC arm init failed." : m_astc_arm_error;
                else if (is_astc_niepp)
                    report.error = m_astc_niepp_error.empty() ? "ASTC niepp init failed." : m_astc_niepp_error;
                else if (is_astc_niepp2)
                    report.error = m_astc_niepp2_error.empty() ? "ASTC niepp2 init failed." : m_astc_niepp2_error;
                else if (is_astc_hdr)
                    report.error = m_astc_hdr_error.empty() ? "ASTC HDR init failed." : m_astc_hdr_error;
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
            else if (is_etc1 && !m_etc1_error.empty())
            {
                report.warning = m_etc1_error + " — using CPU.";
            }
            else if (is_etc2 && !m_etc2_error.empty())
            {
                report.warning = m_etc2_error + " — using CPU.";
            }
            else if (is_etc2_a1 && !m_etc2_a1_error.empty())
            {
                report.warning = m_etc2_a1_error + " — using CPU.";
            }
            else if (is_etc2_rgba && !m_etc2_rgba_error.empty())
            {
                report.warning = m_etc2_rgba_error + " — using CPU.";
            }
            else if (is_eac && !m_eac_error.empty())
            {
                report.warning = m_eac_error + " — using CPU.";
            }
            else if (is_eac_rg && !m_eac_rg_error.empty())
            {
                report.warning = m_eac_rg_error + " — using CPU.";
            }
            else if (is_astc_arm && !m_astc_arm_error.empty())
            {
                report.warning = m_astc_arm_error + " — using CPU.";
            }
            else if (is_astc_niepp && !m_astc_niepp_error.empty())
            {
                report.warning = m_astc_niepp_error + " — using CPU.";
            }
            else if (is_astc_niepp2 && !m_astc_niepp2_error.empty())
            {
                report.warning = m_astc_niepp2_error + " — using CPU.";
            }
            else if (is_astc_hdr && !m_astc_hdr_error.empty())
            {
                report.warning = m_astc_hdr_error + " — using CPU.";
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
                              options.compression == TextureCompression::BC6H_SF16 ||
                              options.compression == TextureCompression::ASTC_FLOAT_4x4);

            Bitmap preview(source.width, source.height,
                Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
            if (hdr)
            {
                tonemapToRgba8(*decoded, preview, 1.0f);
                // HUD / table: Reinhard tonemap PSNR (matches A/B eyes).
                // mse keeps Narkowicz MSLE for codec-side log-space error.
                QualityMetrics qm_msle = compareSurfacesMsle(source, *decoded);
                QualityMetrics qm_eye = compareSurfacesTonemapPsnr(source, *decoded, 1.0f);
                report.mse = qm_msle.mse;       // MSLE (linear HDR)
                report.psnr_db = qm_eye.psnr_db; // tonemap-space PSNR
                report.quality_valid = qm_msle.valid && qm_eye.valid;

                Bitmap diffBmp(source.width, source.height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                makeAbsDiffHdrRgba8(source, *decoded, diffBmp, 48.0f);
                out.decoded_diff_rgba.resize(size_t(diffBmp.width) * size_t(diffBmp.height) * 4);
                if (diffBmp.stride == size_t(diffBmp.width) * 4)
                    std::memcpy(out.decoded_diff_rgba.data(), diffBmp.image, out.decoded_diff_rgba.size());
                else
                {
                    for (int y = 0; y < diffBmp.height; ++y)
                        std::memcpy(out.decoded_diff_rgba.data() + size_t(y) * size_t(diffBmp.width) * 4,
                            diffBmp.address(0, y), size_t(diffBmp.width) * 4);
                }
            }
            else
            {
                const bool eac_r =
                    options.compression == TextureCompression::EAC_R11 ||
                    options.compression == TextureCompression::EAC_SIGNED_R11;
                const bool eac_rg =
                    options.compression == TextureCompression::EAC_RG11 ||
                    options.compression == TextureCompression::EAC_SIGNED_RG11;
                if (eac_r || eac_rg)
                {
                    // EAC is 1 or 2 channels — don't score missing GBA against full RGBA sources.
                    const int ch = eac_rg ? 2 : 1;
                    expandChannelsToRgba8(*decoded, preview, ch);
                    QualityMetrics qm = compareSurfacesChannels(source, *decoded, ch);
                    report.mse = qm.mse;
                    report.psnr_db = qm.psnr_db;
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
        texture.decoded_diff_rgba.clear();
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
                              r.compression == TextureCompression::BC6H_SF16 ||
                              r.compression == TextureCompression::ASTC_FLOAT_4x4);
            if (hdr)
            {
                // psnr_db = Reinhard tonemap PSNR; mse = MSLE
                const double msle_score = (r.mse <= 0.0)
                    ? std::numeric_limits<double>::infinity()
                    : -10.0 * std::log10(r.mse);
                if (std::isfinite(r.psnr_db))
                    printLine("PSNR:     {:.2f} dB  (tonemap)  MSLE {:.6g} (log-score {:.2f} dB)",
                        r.psnr_db, r.mse, msle_score);
                else
                    printLine("PSNR:     inf  (tonemap bit-exact)");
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

