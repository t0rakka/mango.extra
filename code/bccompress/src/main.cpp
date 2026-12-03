/*
    bccompress workbench — compare BC encode variants in a gpujpeg-style grid.

    Default: encode original + CPU + compute efforts, blit grid, print PSNR table.
    --bench: single encode metrics/CSV then quit.
    --single: old one-tile A/B view (1/2/3).
*/
#define MANGO_IMPLEMENT_MAIN
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <mango/mango.hpp>
#include <mango/vulkan/vulkan.hpp>
#include <mango/vulkan/compiler.hpp>

#include "texture_encoder.hpp"
#include "astc_arm_compute.hpp"
#include "quality.hpp"

using namespace mango;
using namespace mango::image;
using namespace mango::math;
using namespace mango::vulkan;
using namespace bccompress;

namespace
{

    struct Args
    {
        std::string filename;
        std::string format = "bc1";
        std::string block; // optional WxH for astc_arm
        std::string backend = "auto"; // for --bench / --single
        int effort = 1;
        bool list = false;
        bool bench = false;
        bool single = false;
        bool validate = false;
        bool sdr = false; // force SDR swapchain (default: prefer HDR)
    };

    void gridDims(int count, int& cols, int& rows)
    {
        count = std::max(1, count);
        cols = int(std::ceil(std::sqrt(double(count))));
        rows = (count + cols - 1) / cols;
    }

    // Megapixels/sec from encode wall time (encode_ms only).
    double encodeMPixPerSec(u32 width, u32 height, double encode_ms)
    {
        if (encode_ms <= 0.0)
            return 0.0;
        return (double(width) * double(height) * 1e-3) / encode_ms;
    }

    std::pair<int, int> windowSizeForGrid(int imageW, int imageH, int cols, int rows, int maxExtent = 1600)
    {
        cols = std::max(1, cols);
        rows = std::max(1, rows);
        const float aspect = float(imageW * cols) / float(imageH * rows);
        int outW;
        int outH;
        if (aspect >= 1.0f)
        {
            outW = maxExtent;
            outH = int(std::lround(float(outW) / aspect));
        }
        else
        {
            outH = maxExtent;
            outW = int(std::lround(float(outH) * aspect));
        }
        return { std::max(outW, 320), std::max(outH, 240) };
    }

    void imageBarrier(VkCommandBuffer cmd, VkImage image,
                      VkImageLayout oldLayout, VkImageLayout newLayout,
                      VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                      VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
    {
        VkImageMemoryBarrier barrier
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = srcAccess,
            .dstAccessMask = dstAccess,
            .oldLayout = oldLayout,
            .newLayout = newLayout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

    void aspectFitRect(int cellX0, int cellY0, int cellX1, int cellY1,
                       int imageW, int imageH, VkOffset3D& dstOff, VkExtent3D& dstExt)
    {
        const int cellW = std::max(1, cellX1 - cellX0);
        const int cellH = std::max(1, cellY1 - cellY0);
        const float imageAspect = float(imageW) / float(imageH);
        const float cellAspect = float(cellW) / float(cellH);
        int w = cellW;
        int h = cellH;
        int x = cellX0;
        int y = cellY0;
        if (cellAspect > imageAspect)
        {
            w = int(std::lround(float(cellH) * imageAspect));
            x = cellX0 + (cellW - w) / 2;
        }
        else if (cellAspect < imageAspect)
        {
            h = int(std::lround(float(cellW) / imageAspect));
            y = cellY0 + (cellH - h) / 2;
        }
        dstOff = { x, y, 0 };
        dstExt = { u32(std::max(w, 1)), u32(std::max(h, 1)), 1 };
    }

    // Tiny 5×7 glyphs for HUD labels burned into RGBA tiles (gpujpeg-style eyes + PSNR).
    // Bits are rows of 5 pixels, MSB left. Covers digits, letters used in labels, punctuation.
    u8 glyphRow(char c, int row)
    {
        // Compact subset: space 0-9 A-Z a-z . : + - _ /
        static const u8 digits[10][7] = {
            {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},
            {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
            {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},
            {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},
            {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},
            {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
            {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E},
            {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
            {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},
            {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
        };
        static const u8 upper[26][7] = {
            {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, // A
            {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},
            {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},
            {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E},
            {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F},
            {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
            {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},
            {0x11,0x11,0x11,0x1F,0x11,0x11,0x11},
            {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E},
            {0x01,0x01,0x01,0x01,0x11,0x11,0x0E},
            {0x11,0x12,0x14,0x18,0x14,0x12,0x11},
            {0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
            {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},
            {0x11,0x19,0x15,0x13,0x11,0x11,0x11},
            {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E},
            {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},
            {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D},
            {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
            {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},
            {0x1F,0x04,0x04,0x04,0x04,0x04,0x04},
            {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},
            {0x11,0x11,0x11,0x11,0x11,0x0A,0x04},
            {0x11,0x11,0x11,0x15,0x15,0x1B,0x11},
            {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
            {0x11,0x11,0x0A,0x04,0x04,0x04,0x04},
            {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}, // Z
        };
        if (row < 0 || row > 6)
            return 0;
        if (c >= '0' && c <= '9')
            return digits[c - '0'][row];
        if (c >= 'A' && c <= 'Z')
            return upper[c - 'A'][row];
        if (c >= 'a' && c <= 'z')
            return upper[c - 'a'][row];
        if (c == '.')
            return row == 6 ? 0x04 : 0;
        if (c == ':')
            return (row == 2 || row == 4) ? 0x04 : 0;
        if (c == '+')
            return (row == 2 || row == 3 || row == 4) ? ((row == 3) ? 0x1F : 0x04) : 0;
        if (c == '-')
            return row == 3 ? 0x0E : 0;
        if (c == '_')
            return row == 6 ? 0x1F : 0;
        if (c == '/')
            return u8(1 << (6 - row));
        if (c == ' ')
            return 0;
        return (row == 0 || row == 6) ? 0x1F : 0x11; // unknown box
    }

    void drawLabelStrip(Surface& rgba, const std::string& text)
    {
        const int scale = 2;
        const int glyphW = 5 * scale + 2;
        const int stripH = 7 * scale + 8;
        const int w = rgba.width;
        const int h = std::min(stripH, rgba.height);
        for (int y = 0; y < h; ++y)
        {
            u8* row = rgba.address(0, y);
            for (int x = 0; x < w; ++x)
            {
                row[x * 4 + 0] = 12;
                row[x * 4 + 1] = 14;
                row[x * 4 + 2] = 20;
                row[x * 4 + 3] = 255;
            }
        }

        int pen = 4;
        for (char ch : text)
        {
            if (pen + glyphW >= w)
                break;
            for (int gy = 0; gy < 7; ++gy)
            {
                const u8 bits = glyphRow(ch, gy);
                for (int gx = 0; gx < 5; ++gx)
                {
                    if (((bits >> (4 - gx)) & 1) == 0)
                        continue;
                    for (int sy = 0; sy < scale; ++sy)
                    {
                        for (int sx = 0; sx < scale; ++sx)
                        {
                            const int x = pen + gx * scale + sx;
                            const int y = 4 + gy * scale + sy;
                            if (x < 0 || y < 0 || x >= w || y >= rgba.height)
                                continue;
                            u8* p = rgba.address(x, y);
                            p[0] = 230; p[1] = 240; p[2] = 255; p[3] = 255;
                        }
                    }
                }
            }
            pen += glyphW;
        }
    }

    struct VariantSpec
    {
        std::string label;          // short tile label
        EncodeBackend backend = EncodeBackend::None;
        int effort = 0;
        bool is_original = false;
    };

    struct VariantSlot
    {
        std::string label;
        EncodeReport report;
        EncodedTexture display;     // RGBA for blit (decoded or source)
        EncodedTexture diff;        // abs-diff x8 vs original
        bool ready = false;
        bool is_original = false;
    };

    std::string slotCaption(const VariantSlot& slot)
    {
        if (slot.is_original)
            return slot.label;
        if (!slot.report.quality_valid)
            return fmt::format("{}  FAIL", slot.label);
        const char* nohw = (slot.report.display == DisplayPath::CpuDecodeUpload) ? "  NOHW" : "";
        if (std::isfinite(slot.report.psnr_db))
            return fmt::format("{}  {:.2f}dB  {:.1}ms{}",
                slot.label, slot.report.psnr_db, slot.report.encode_ms, nohw);
        return fmt::format("{}  inf dB  {:.1}ms{}", slot.label, slot.report.encode_ms, nohw);
    }

    class GridWindow : public VulkanWindow
    {
        std::unique_ptr<Bitmap> m_source;
        u32 m_compression = TextureCompression::BC1_UNORM;
        std::string m_title_extra;
        bool m_bench = false;
        bool m_single = false;
        EncodeOptions m_single_options;

        TextureEncoder* m_encoder = nullptr;
        std::vector<VariantSlot> m_slots;
        int m_grid_cols = 1;
        int m_grid_rows = 1;
        int m_focus = -1;           // -1 = grid, else fullscreen slot
        bool m_show_diff = false;
        bool m_ready = false;

        // --single path resources
        EncodedTexture m_encoded;
        EncodedTexture m_original;
        EncodedTexture m_diff;
        VkShaderModule m_vs = VK_NULL_HANDLE;
        VkShaderModule m_fs = VK_NULL_HANDLE;
        VkPipelineLayout m_pipe_layout = VK_NULL_HANDLE;
        VkPipeline m_pipeline = VK_NULL_HANDLE;
        VkDescriptorSetLayout m_set_layout = VK_NULL_HANDLE;
        VkDescriptorPool m_desc_pool = VK_NULL_HANDLE;
        VkDescriptorSet m_desc_set = VK_NULL_HANDLE;
        VkBuffer m_vbo = VK_NULL_HANDLE;
        VkDeviceMemory m_vbo_mem = VK_NULL_HANDLE;
        VkBuffer m_ibo = VK_NULL_HANDLE;
        VkDeviceMemory m_ibo_mem = VK_NULL_HANDLE;
        VkBuffer m_ubo = VK_NULL_HANDLE;
        VkDeviceMemory m_ubo_mem = VK_NULL_HANDLE;
        VkSampler m_sampler = VK_NULL_HANDLE;
        float m_exposure = 0.0f;
        int m_single_view = 1; // 1=compressed 2=original 3=diff
        bool m_scene_linear = false; // HDR BC6H / ASTC float content
        SurfaceFormatIntent m_requested_format = SurfaceFormatIntent::HDR;

        std::unique_ptr<Allocator> m_allocator;
        std::unique_ptr<RenderTarget> m_render_target;

        u32 findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const
        {
            VkPhysicalDeviceMemoryProperties memProps;
            vkGetPhysicalDeviceMemoryProperties(physicalDevice(), &memProps);
            for (u32 i = 0; i < memProps.memoryTypeCount; ++i)
            {
                if ((typeBits & (1u << i)) &&
                    (memProps.memoryTypes[i].propertyFlags & props) == props)
                    return i;
            }
            return 0;
        }

        void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags props,
                          VkBuffer& buffer, VkDeviceMemory& memory)
        {
            VkBufferCreateInfo info
            {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            vkCreateBuffer(device(), &info, nullptr, &buffer);
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(device(), buffer, &req);
            VkMemoryAllocateInfo alloc
            {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = req.size,
                .memoryTypeIndex = findMemoryType(req.memoryTypeBits, props),
            };
            vkAllocateMemory(device(), &alloc, nullptr, &memory);
            vkBindBufferMemory(device(), buffer, memory, 0);
        }

        std::vector<VariantSpec> buildSpecs() const
        {
            std::vector<VariantSpec> specs;
            specs.push_back({ "ORIG", EncodeBackend::None, 0, true });

            const bool is_bc6h =
                m_compression == TextureCompression::BC6H_UF16 ||
                m_compression == TextureCompression::BC6H_SF16;
            const bool is_bc7 = m_compression == TextureCompression::BC7_UNORM;
            const bool is_etc1 = m_compression == TextureCompression::ETC1_RGB;
            const bool is_etc2 =
                m_compression == TextureCompression::ETC2_RGB ||
                m_compression == TextureCompression::ETC2_SRGB ||
                m_compression == TextureCompression::ETC2_RGB_ALPHA1 ||
                m_compression == TextureCompression::ETC2_SRGB_ALPHA1 ||
                m_compression == TextureCompression::ETC2_RGBA ||
                m_compression == TextureCompression::ETC2_SRGB_ALPHA8;
            const bool is_eac =
                m_compression == TextureCompression::EAC_R11 ||
                m_compression == TextureCompression::EAC_SIGNED_R11 ||
                m_compression == TextureCompression::EAC_RG11 ||
                m_compression == TextureCompression::EAC_SIGNED_RG11;
            const bool is_astc =
                m_single_options.codec == EncodeCodec::AstcArm ||
                m_single_options.codec == EncodeCodec::AstcNiepp ||
                m_single_options.codec == EncodeCodec::AstcNiepp2 ||
                m_single_options.codec == EncodeCodec::AstcHdr ||
                m_compression == TextureCompression::ASTC_UNORM_4x4 ||
                m_compression == TextureCompression::ASTC_FLOAT_4x4;
            // Skip slow/absent CPU in grid (EAC has no mango CPU encode).
            // ASTC HDR CPU (astcenc) is slow on large HDR — skip like BC6H.
            // ASTC LDR CPU is fast enough to keep for A/B.
            const bool skip_cpu_grid = is_bc6h || is_bc7 || is_eac || is_etc2 ||
                m_single_options.codec == EncodeCodec::AstcHdr;
            const bool has_compute =
                m_compression == TextureCompression::BC1_UNORM ||
                m_compression == TextureCompression::BC1_UNORM_ALPHA ||
                m_compression == TextureCompression::BC3_UNORM ||
                m_compression == TextureCompression::BC4_UNORM ||
                m_compression == TextureCompression::BC5_UNORM ||
                is_bc6h || is_bc7 || is_etc1 || is_etc2 || is_eac || is_astc;

            // BC6H/BC7 CPU (DirectXTex) is minutes on large images — skip in grid.
            if (!skip_cpu_grid)
                specs.push_back({ "CPU", EncodeBackend::Cpu, 1, false });
            if (has_compute)
            {
                specs.push_back({ "GPU e0", EncodeBackend::Compute, 0, false });
                specs.push_back({ "GPU e1", EncodeBackend::Compute, 1, false });
                specs.push_back({ "GPU e2", EncodeBackend::Compute, 2, false });
                specs.push_back({ "GPU e3", EncodeBackend::Compute, 3, false });
            }
            return specs;
        }

        bool uploadPreview(VariantSlot& slot, const Surface& rgba, const std::string& caption)
        {
            Bitmap labeled(rgba.width, rgba.height,
                Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
            toDisplayRgba8(rgba, labeled);
            drawLabelStrip(labeled, caption);
            return m_encoder->uploadRgbaSurface(slot.display, labeled);
        }

        void encodeGrid()
        {
            const auto specs = buildSpecs();
            m_slots.clear();
            m_slots.resize(specs.size());

            printLine("");
            printLine("encode_ms: CPU = mem→mem compress; GPU = VkImage→VkImage (no host R/W)");
            printLine("{:<8} {:<8} {:>8} {:>10} {:>10} {:>10}",
                "variant", "backend", "effort", "encode_ms", "PSNR_dB", "MP/s");
            printLine("{:-<8} {:-<8} {:->8} {:->10} {:->10} {:->10}", "", "", "", "", "", "");

            for (size_t i = 0; i < specs.size(); ++i)
            {
                auto& slot = m_slots[i];
                slot.label = specs[i].label;
                slot.is_original = specs[i].is_original;

                if (specs[i].is_original)
                {
                    slot.ready = uploadPreview(slot, *m_source, "ORIG  source");
                    printLine("{:<8} {:<8} {:>8} {:>10} {:>10} {:>10}",
                        slot.label, "-", "-", "-", "ref", "-");
                    continue;
                }

                EncodeOptions opt;
                opt.compression = m_compression;
                opt.codec = m_single_options.codec;
                opt.backend = specs[i].backend;
                opt.effort = specs[i].effort;

                EncodedTexture encoded = m_encoder->encode(*m_source, opt);
                slot.report = encoded.report;

                if (!encoded.report.success || encoded.decoded_rgba.empty())
                {
                    printLine("{:<8} {:<8} {:>8} {:>10} {:>10} {:>10}  {}",
                        slot.label, backendName(opt.backend), opt.effort, "-", "-", "-",
                        encoded.report.error.empty() ? "failed" : encoded.report.error);
                    m_encoder->destroy(encoded);
                    continue;
                }

                Bitmap decoded(m_source->width, m_source->height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                std::memcpy(decoded.image, encoded.decoded_rgba.data(), encoded.decoded_rgba.size());

                Bitmap refPreview(m_source->width, m_source->height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                toDisplayRgba8(*m_source, refPreview);

                Bitmap diffBmp(m_source->width, m_source->height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                if (!encoded.decoded_diff_rgba.empty() &&
                    encoded.decoded_diff_rgba.size() == size_t(diffBmp.width) * size_t(diffBmp.height) * 4)
                {
                    std::memcpy(diffBmp.image, encoded.decoded_diff_rgba.data(),
                        encoded.decoded_diff_rgba.size());
                }
                else
                    makeAbsDiffRgba8(refPreview, decoded, diffBmp, 8.0f);

                const std::string cap = slotCaption(slot);
                slot.ready = uploadPreview(slot, decoded, cap);

                EncodedTexture diffTex;
                Bitmap diffLabeled(diffBmp.width, diffBmp.height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                diffLabeled.blit(0, 0, diffBmp);
                drawLabelStrip(diffLabeled, fmt::format("DIFF  {}", slot.label));
                if (m_encoder->uploadRgbaSurface(diffTex, diffLabeled))
                    slot.diff = std::move(diffTex);

                printLine("{:<8} {:<8} {:>8} {:>10.2f} {:>10.2f} {:>10.1f}",
                    slot.label, slot.report.backend_name, slot.report.effort,
                    slot.report.encode_ms, slot.report.psnr_db,
                    encodeMPixPerSec(slot.report.width, slot.report.height, slot.report.encode_ms));

                // CSV kept for chart dumps later — omit from console (distracts from result table)
                // printLine("csv: {}", reportCsvLine(slot.report));
                m_encoder->destroy(encoded);
            }

            gridDims(int(m_slots.size()), m_grid_cols, m_grid_rows);
            printLine("");
            printLine("Grid {}x{} — keys: 0=grid  1-{}=focus tile  D=diff  F=fullscreen  ESC=quit",
                m_grid_cols, m_grid_rows, m_slots.size());
        }

        void updateTitle()
        {
            if (m_focus >= 0 && m_focus < int(m_slots.size()))
            {
                setTitle(fmt::format("bccompress — {} | {}{}",
                    m_title_extra, slotCaption(m_slots[size_t(m_focus)]),
                    m_show_diff ? " [DIFF]" : ""));
            }
            else
            {
                setTitle(fmt::format("bccompress — {} | {}x{} grid{}",
                    m_title_extra, m_grid_cols, m_grid_rows,
                    m_show_diff ? " [DIFF]" : ""));
            }
        }

        OutputTransformOptions currentOutputOptions() const
        {
            const VkSurfaceFormatKHR sf = swapchain().getSurfaceFormat();
            // Scene-linear HDR sample (single view of BC6H / ASTC float). Grid tiles and
            // LDR / preview RGBA are display-referred after toDisplayRgba8.
            if (m_single && m_scene_linear && m_single_view == 1)
                return defaultOutputOptions(sf);
            return defaultDisplayOutputOptions(sf);
        }

        void recreateRenderTarget(VkExtent2D extent)
        {
            if (!m_allocator || extent.width == 0 || extent.height == 0)
                return;
            m_render_target = std::make_unique<RenderTarget>(RenderTarget::CreateInfo {
                .device = device(),
                .allocator = m_allocator.get(),
                .queue = graphicsQueue(),
                .queueFamily = graphicsQueueFamilyIndex(),
                .format = RenderTargetFormat::Float16,
                .extent = extent,
            });
        }

        // Blit a display tile into the Float16 working buffer (GENERAL after clear).
        void blitTile(VkCommandBuffer cmd, EncodedTexture& tex, VkImage dst,
                      int x0, int y0, int x1, int y1)
        {
            if (!tex.image)
                return;

            imageBarrier(cmd, tex.image,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

            VkOffset3D dstOff {};
            VkExtent3D dstExt {};
            aspectFitRect(x0, y0, x1, y1, int(tex.width), int(tex.height), dstOff, dstExt);

            VkImageBlit region
            {
                .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .srcOffsets = { { 0, 0, 0 }, { int32_t(tex.width), int32_t(tex.height), 1 } },
                .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .dstOffsets = { dstOff, { dstOff.x + int32_t(dstExt.width), dstOff.y + int32_t(dstExt.height), 1 } },
            };
            vkCmdBlitImage(cmd, tex.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst, VK_IMAGE_LAYOUT_GENERAL, 1, &region, VK_FILTER_LINEAR);

            imageBarrier(cmd, tex.image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
        }

        bool presentGrid()
        {
            auto frame = beginDraw();
            if (!frame || !m_render_target || !(*m_render_target))
                return false;

            VkCommandBuffer cmd = commandBuffer(frame.imageIndex());
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo begin
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            vkBeginCommandBuffer(cmd, &begin);

            const VkExtent2D extent = m_render_target->extent();
            m_render_target->clear(cmd, float32x4(0.05f, 0.05f, 0.07f, 1.0f));

            // clear() ends ready for compute; sync for transfer blits into GENERAL.
            imageBarrier(cmd, m_render_target->image(),
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT);

            if (m_focus >= 0 && m_focus < int(m_slots.size()) && m_slots[size_t(m_focus)].ready)
            {
                auto& slot = m_slots[size_t(m_focus)];
                EncodedTexture& tex = (m_show_diff && slot.diff.image) ? slot.diff : slot.display;
                blitTile(cmd, tex, m_render_target->image(), 0, 0, int(extent.width), int(extent.height));
            }
            else
            {
                const int cell_w = std::max(1, int(extent.width) / std::max(1, m_grid_cols));
                const int cell_h = std::max(1, int(extent.height) / std::max(1, m_grid_rows));
                for (size_t i = 0; i < m_slots.size(); ++i)
                {
                    if (!m_slots[i].ready)
                        continue;
                    const int col = int(i) % m_grid_cols;
                    const int row = int(i) / m_grid_cols;
                    const int x0 = col * cell_w;
                    const int y0 = row * cell_h;
                    const int x1 = (col + 1 == m_grid_cols) ? int(extent.width) : x0 + cell_w;
                    const int y1 = (row + 1 == m_grid_rows) ? int(extent.height) : y0 + cell_h;
                    EncodedTexture& tex = (m_show_diff && m_slots[i].diff.image)
                        ? m_slots[i].diff : m_slots[i].display;
                    blitTile(cmd, tex, m_render_target->image(), x0, y0, x1, y1);
                }
            }

            // Hand off transfer writes to resolve()'s GENERAL→SHADER_READ barrier.
            imageBarrier(cmd, m_render_target->image(),
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

            const OutputTransformOptions out = currentOutputOptions();
            m_render_target->resolve(cmd, swapchain(), frame.imageIndex(), &out);
            vkEndCommandBuffer(cmd);
            frame.submitAndPresent(graphicsQueue(), cmd);
            return true;
        }

        // -------- --single (legacy A/B) --------
        static const char* g_vs_src;
        static const char* g_fs_src;

        void setupSingle()
        {
            m_encoded = m_encoder->encode(*m_source, m_single_options);
            if (!m_encoded.report.success)
            {
                printLine(Print::Error, "Encode failed: {}", m_encoded.report.error);
                requestQuit();
                return;
            }
            printReport(m_encoded.report);
            if (m_bench)
            {
                requestQuit();
                return;
            }

            {
                Bitmap origPreview(m_source->width, m_source->height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                toDisplayRgba8(*m_source, origPreview);
                m_encoder->uploadRgbaSurface(m_original, origPreview);
            }
            if (!m_encoded.decoded_rgba.empty())
            {
                Bitmap decoded(m_source->width, m_source->height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                std::memcpy(decoded.image, m_encoded.decoded_rgba.data(), m_encoded.decoded_rgba.size());
                Bitmap diffBmp(m_source->width, m_source->height,
                    Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                if (!m_encoded.decoded_diff_rgba.empty() &&
                    m_encoded.decoded_diff_rgba.size() == size_t(diffBmp.width) * size_t(diffBmp.height) * 4)
                {
                    std::memcpy(diffBmp.image, m_encoded.decoded_diff_rgba.data(),
                        m_encoded.decoded_diff_rgba.size());
                }
                else
                {
                    Bitmap refPreview(m_source->width, m_source->height,
                        Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
                    toDisplayRgba8(*m_source, refPreview);
                    makeAbsDiffRgba8(refPreview, decoded, diffBmp, 8.0f);
                }
                m_encoder->uploadRgbaSurface(m_diff, diffBmp);
            }

            Compiler compiler;
            Shader vs = compiler.compile(g_vs_src, ShaderStage::Vertex);
            Shader fs = compiler.compile(g_fs_src, ShaderStage::Fragment);
            if (!vs || !fs)
            {
                printLine(Print::Error, "Shader compile failed");
                requestQuit();
                return;
            }
            m_vs = Compiler::createShaderModule(device(), vs);
            m_fs = Compiler::createShaderModule(device(), fs);

            struct Vertex { float p[2]; float uv[2]; };
            const Vertex verts[] = {
                {{-1,-1},{0,1}}, {{1,-1},{1,1}}, {{1,1},{1,0}}, {{-1,1},{0,0}},
            };
            const u16 idx[] = { 0,1,2, 2,3,0 };
            createBuffer(sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_vbo, m_vbo_mem);
            createBuffer(sizeof(idx), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_ibo, m_ibo_mem);
            createBuffer(sizeof(float), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_ubo, m_ubo_mem);
            void* mapped = nullptr;
            vkMapMemory(device(), m_vbo_mem, 0, sizeof(verts), 0, &mapped); std::memcpy(mapped, verts, sizeof(verts)); vkUnmapMemory(device(), m_vbo_mem);
            vkMapMemory(device(), m_ibo_mem, 0, sizeof(idx), 0, &mapped); std::memcpy(mapped, idx, sizeof(idx)); vkUnmapMemory(device(), m_ibo_mem);
            vkMapMemory(device(), m_ubo_mem, 0, sizeof(float), 0, &mapped); std::memcpy(mapped, &m_exposure, sizeof(float)); vkUnmapMemory(device(), m_ubo_mem);

            VkDescriptorSetLayoutBinding bindings[2] = {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo lay { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings };
            vkCreateDescriptorSetLayout(device(), &lay, nullptr, &m_set_layout);
            VkDescriptorPoolSize sizes[2] = {
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
            };
            VkDescriptorPoolCreateInfo pool { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = sizes };
            vkCreateDescriptorPool(device(), &pool, nullptr, &m_desc_pool);
            VkDescriptorSetAllocateInfo ds { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = m_desc_pool, .descriptorSetCount = 1, .pSetLayouts = &m_set_layout };
            vkAllocateDescriptorSets(device(), &ds, &m_desc_set);

            VkSamplerCreateInfo samp {
                .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                .maxLod = 1.0f,
            };
            vkCreateSampler(device(), &samp, nullptr, &m_sampler);

            VkDescriptorImageInfo ii { .sampler = m_sampler, .imageView = m_encoded.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorBufferInfo bi { .buffer = m_ubo, .range = sizeof(float) };
            VkWriteDescriptorSet writes[2] = {
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = m_desc_set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = m_desc_set, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi},
            };
            vkUpdateDescriptorSets(device(), 2, writes, 0, nullptr);

            VkPipelineLayoutCreateInfo pl { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &m_set_layout };
            vkCreatePipelineLayout(device(), &pl, nullptr, &m_pipe_layout);

            VkPipelineShaderStageCreateInfo stages[2] = {
                {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = m_vs, .pName = "main"},
                {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = m_fs, .pName = "main"},
            };
            VkVertexInputBindingDescription vb { 0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
            VkVertexInputAttributeDescription va[2] = {
                {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
                {1, 0, VK_FORMAT_R32G32_SFLOAT, 8},
            };
            VkPipelineVertexInputStateCreateInfo vi { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb, .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = va };
            VkPipelineInputAssemblyStateCreateInfo ia { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
            VkPipelineViewportStateCreateInfo vp { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1 };
            VkPipelineRasterizationStateCreateInfo rs { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
            VkPipelineMultisampleStateCreateInfo ms { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
            VkPipelineColorBlendAttachmentState ba { .colorWriteMask = 0xF };
            VkPipelineColorBlendStateCreateInfo cb { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &ba };
            VkDynamicState dynStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
            VkPipelineDynamicStateCreateInfo dyn { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dynStates };
            // Draw into Float16 working buffer; resolve encodes to swapchain (HDR/SDR).
            VkFormat colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
            VkPipelineRenderingCreateInfo rendering { .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &colorFormat };
            VkGraphicsPipelineCreateInfo gp {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rendering,
                .stageCount = 2, .pStages = stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
                .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms,
                .pColorBlendState = &cb, .pDynamicState = &dyn, .layout = m_pipe_layout,
            };
            vkCreateGraphicsPipelines(device(), VK_NULL_HANDLE, 1, &gp, nullptr, &m_pipeline);
            m_ready = true;
            setTitle(fmt::format("bccompress — {} [{}] {}",
                m_encoded.report.format_name, m_encoded.report.backend_name, m_title_extra));
            printLine("Keys: 1=compressed  2=original  3=diff  F=fullscreen  ESC=quit");
        }

        void presentSingle()
        {
            auto frame = beginDraw();
            if (!frame || !m_ready || !m_render_target || !(*m_render_target))
                return;
            VkCommandBuffer cmd = commandBuffer(frame.imageIndex());
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo begin { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            vkBeginCommandBuffer(cmd, &begin);

            const VkExtent2D extent = m_render_target->extent();
            {
                auto colorScope = m_render_target->beginColorAttachmentScope(cmd);
                VkRenderingAttachmentInfo color {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView = m_render_target->view(),
                    .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .clearValue = { .color = {{ 0.05f, 0.05f, 0.08f, 1.0f }} },
                };
                VkRenderingInfo ri {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                    .renderArea = { .extent = extent },
                    .layerCount = 1,
                    .colorAttachmentCount = 1,
                    .pColorAttachments = &color,
                };
                vkCmdBeginRendering(cmd, &ri);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline);

                const float ia = float(m_encoded.width) / float(m_encoded.height);
                const float wa = float(extent.width) / float(extent.height);
                float vpW = float(extent.width), vpH = float(extent.height), vpX = 0, vpY = 0;
                if (wa > ia) { vpW = float(extent.height) * ia; vpX = (float(extent.width) - vpW) * 0.5f; }
                else if (wa < ia) { vpH = float(extent.width) / ia; vpY = (float(extent.height) - vpH) * 0.5f; }
                VkViewport viewport { vpX, vpY, vpW, vpH, 0, 1 };
                VkRect2D scissor { { int32_t(vpX), int32_t(vpY) }, { u32(std::ceil(vpW)), u32(std::ceil(vpH)) } };
                vkCmdSetViewport(cmd, 0, 1, &viewport);
                vkCmdSetScissor(cmd, 0, 1, &scissor);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipe_layout, 0, 1, &m_desc_set, 0, nullptr);
                VkDeviceSize off = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &m_vbo, &off);
                vkCmdBindIndexBuffer(cmd, m_ibo, 0, VK_INDEX_TYPE_UINT16);
                vkCmdDrawIndexed(cmd, 6, 1, 0, 0, 0);
                vkCmdEndRendering(cmd);
            }

            const OutputTransformOptions out = currentOutputOptions();
            m_render_target->resolve(cmd, swapchain(), frame.imageIndex(), &out);
            vkEndCommandBuffer(cmd);
            frame.submitAndPresent(graphicsQueue(), cmd);
        }

        void bindSingleView(int mode)
        {
            m_single_view = mode;
            VkImageView view = m_encoded.view;
            if (mode == 2 && m_original.view) view = m_original.view;
            if (mode == 3 && m_diff.view) view = m_diff.view;
            VkDescriptorImageInfo ii { .sampler = m_sampler, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkWriteDescriptorSet w {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = m_desc_set, .dstBinding = 0, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii,
            };
            vkUpdateDescriptorSets(device(), 1, &w, 0, nullptr);
        }

    public:
        GridWindow(VulkanContext& context, int w, int h,
                   std::unique_ptr<Bitmap> source, u32 compression,
                   std::string titleExtra, bool bench, bool single,
                   EncodeOptions singleOptions, const VulkanDeviceConfig& deviceConfig,
                   bool sceneLinear)
            : VulkanWindow(context, w, h, 0, &deviceConfig)
            , m_source(std::move(source))
            , m_compression(compression)
            , m_title_extra(std::move(titleExtra))
            , m_bench(bench)
            , m_single(single || bench)
            , m_single_options(singleOptions)
            , m_scene_linear(sceneLinear)
            , m_requested_format(deviceConfig.surfaceFormatIntent)
        {
        }

        void onDeviceReady() override
        {
            logSurfaceFormats(*this, m_requested_format);
            const VkSurfaceFormatKHR sf = swapchain().getSurfaceFormat();
            printLine("swapchain: {} | {} ({})",
                getString(sf.format), getString(sf.colorSpace),
                isHDR(sf) ? "HDR" : "SDR");

            m_allocator = std::make_unique<Allocator>(
                instance(), physicalDevice(), device(), VK_API_VERSION_1_3);
            recreateRenderTarget(swapchainExtent());

            m_encoder = new TextureEncoder(physicalDevice(), device(), graphicsQueue(), commandPool());

            if (m_single)
            {
                setupSingle();
                return;
            }

            encodeGrid();
            m_ready = true;
            updateTitle();
        }

        void onSwapchainResize(VkExtent2D extent) override
        {
            recreateRenderTarget(extent);
        }

        ~GridWindow()
        {
            if (device() != VK_NULL_HANDLE)
                vkDeviceWaitIdle(device());

            m_render_target.reset();
            m_allocator.reset();

            if (m_encoder)
            {
                for (auto& slot : m_slots)
                {
                    m_encoder->destroy(slot.diff);
                    m_encoder->destroy(slot.display);
                }
                m_encoder->destroy(m_diff);
                m_encoder->destroy(m_original);
                m_encoder->destroy(m_encoded);
                delete m_encoder;
                m_encoder = nullptr;
            }

            if (m_pipeline) vkDestroyPipeline(device(), m_pipeline, nullptr);
            if (m_pipe_layout) vkDestroyPipelineLayout(device(), m_pipe_layout, nullptr);
            if (m_desc_pool) vkDestroyDescriptorPool(device(), m_desc_pool, nullptr);
            if (m_set_layout) vkDestroyDescriptorSetLayout(device(), m_set_layout, nullptr);
            if (m_sampler) vkDestroySampler(device(), m_sampler, nullptr);
            if (m_vs) vkDestroyShaderModule(device(), m_vs, nullptr);
            if (m_fs) vkDestroyShaderModule(device(), m_fs, nullptr);
            if (m_vbo) vkDestroyBuffer(device(), m_vbo, nullptr);
            if (m_vbo_mem) vkFreeMemory(device(), m_vbo_mem, nullptr);
            if (m_ibo) vkDestroyBuffer(device(), m_ibo, nullptr);
            if (m_ibo_mem) vkFreeMemory(device(), m_ibo_mem, nullptr);
            if (m_ubo) vkDestroyBuffer(device(), m_ubo, nullptr);
            if (m_ubo_mem) vkFreeMemory(device(), m_ubo_mem, nullptr);
        }

        void onFrame(const FrameInfo& info) override
        {
            MANGO_UNREFERENCED(info);
            if (!m_ready)
                return;
            if (m_single)
                presentSingle();
            else
                presentGrid();
        }

        void onKeyPress(Keycode code, u32 mask) override
        {
            MANGO_UNREFERENCED(mask);
            if (code == KEYCODE_ESC)
            {
                requestQuit();
                return;
            }
            if (code == KEYCODE_F)
            {
                toggleFullscreen();
                return;
            }

            if (m_single)
            {
                if (code == KEYCODE_1) bindSingleView(1);
                else if (code == KEYCODE_2) bindSingleView(2);
                else if (code == KEYCODE_3) bindSingleView(3);
                return;
            }

            if (code == KEYCODE_D)
            {
                m_show_diff = !m_show_diff;
                updateTitle();
                return;
            }
            if (code == KEYCODE_0)
            {
                m_focus = -1;
                updateTitle();
                return;
            }
            if (code >= KEYCODE_1 && code <= KEYCODE_9)
            {
                const int idx = int(code - KEYCODE_1);
                if (idx < int(m_slots.size()))
                {
                    m_focus = idx;
                    updateTitle();
                }
            }
        }
    };

    const char* GridWindow::g_vs_src = R"(#version 450
    layout(location = 0) in vec2 inPosition;
    layout(location = 1) in vec2 inUV;
    layout(location = 0) out vec2 fragUV;
    void main() {
        gl_Position = vec4(inPosition, 0.0, 1.0);
        fragUV = inUV;
    }
)";

    const char* GridWindow::g_fs_src = R"(#version 450
    layout(location = 0) in vec2 fragUV;
    layout(location = 0) out vec4 outColor;
    layout(binding = 0) uniform sampler2D uTexture;
    layout(binding = 1) uniform ExposureBlock { float exposure; } uExposure;
    void main() {
        vec2 uv = vec2(fragUV.x, 1.0 - fragUV.y);
        vec3 color = texture(uTexture, uv).rgb;
        float e = uExposure.exposure;
        if (e > 0.0)
            color = vec3(1.0) - exp(-color * e);
        outColor = vec4(color, 1.0);
    }
)";

    void printCaps(VkPhysicalDevice physical)
    {
        printLine("format       cpu  compute  sample  vkFormat");
        printLine("-----------  ---  -------  ------  --------");
        for (const auto& cap : TextureEncoder::queryAll(physical))
        {
            printLine("{:11}  {:3}  {:7}  {:6}  {}",
                cap.name,
                cap.encode_cpu ? "Y" : "n",
                cap.encode_compute ? "Y" : "n",
                cap.sample_gpu ? "Y" : "n",
                getString(cap.vk_format));
        }
    }

} // namespace

int mangoMain(const CommandLine& commands)
{
    Args args;

    commands.usage("[options] <image>");
    commands.option("--format", "bc1|…|astc_niepp|astc_niepp2|astc_hdr[_4x4]|astc_arm[_WxH]|astc (default: bc1)",
        [&](std::string_view value) { args.format = std::string(value); });
    commands.option("--block", "ASTC footprint WxH for astc_arm (e.g. 8x8)",
        [&](std::string_view value) { args.block = std::string(value); });
    commands.option("--backend", "auto|compute|cpu (bench/single only)",
        [&](std::string_view value) { args.backend = std::string(value); });
    commands.option("--effort", "encode effort (bench/single; grid uses e0..e3)",
        [&](std::string_view value) { args.effort = int(std::strtol(std::string(value).c_str(), nullptr, 10)); });
    commands.flag("--list", "list BC format availability and exit",
        [&]() { args.list = true; });
    commands.flag("--bench", "encode one variant, print CSV, quit",
        [&]() { args.bench = true; });
    commands.flag("--single", "single-tile A/B view instead of comparison grid",
        [&]() { args.single = true; });
    commands.flag("--validate", "enable Vulkan validation",
        [&]() { args.validate = true; });
    commands.flag("--sdr", "force SDR swapchain (sRGB / Rec.709); default prefers HDR",
        [&]() { args.sdr = true; });
    commands.positional([&](std::string_view token) { args.filename = std::string(token); });

    if (!commands.parse())
        return 1;

    if (!args.list && args.filename.empty())
    {
        commands.printHelp();
        printLine("");
        printLine("Default: comparison GRID (ORIG + CPU + GPU e0..e3 for bc1).");
        printLine("Example:  bccompress photo.png");
        printLine("Bench:    bccompress --bench --backend compute --effort 1 photo.png");
        printLine("Single:   bccompress --single --backend cpu photo.png");
        printLine("Grid keys: 0=overview  1-N=focus  D=abs-diff  F=fullscreen  ESC=quit");
        return 1;
    }

    if (!args.block.empty())
    {
        int bw = 0, bh = 0;
        if (std::sscanf(args.block.c_str(), "%dx%d", &bw, &bh) != 2 ||
            AstcArmCompute::sizeIndex(bw, bh) < 0)
        {
            printLine(Print::Error, "Invalid --block '{}' (use e.g. 4x4, 6x6, 8x8).", args.block);
            return 1;
        }
        char name[64];
        std::snprintf(name, sizeof(name), "astc_arm_%dx%d", bw, bh);
        args.format = name;
    }

    const u32 compression = compressionFromName(args.format);
    if (!args.list && compression == TextureCompression::NONE)
    {
        printLine(Print::Error, "Unknown --format '{}'.", args.format);
        return 1;
    }

    try
    {
        std::vector<const char*> enabledLayers;
        if (args.validate)
            enabledLayers.push_back("VK_LAYER_KHRONOS_validation");

        std::vector<const char*> enabledExtensions = requiredSurfaceExtensions();
        InstanceExtensionProperties instanceExtensionProperties;
        if (instanceExtensionProperties.contains(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME))
            enabledExtensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);

        VkApplicationInfo applicationInfo
        {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "bccompress",
            .applicationVersion = 1,
            .pEngineName = "mango",
            .engineVersion = 1,
            .apiVersion = VK_MAKE_VERSION(1, 3, 0),
        };

        Instance instance(applicationInfo, enabledLayers, enabledExtensions);

        if (args.list)
        {
            u32 count = 0;
            vkEnumeratePhysicalDevices(instance, &count, nullptr);
            if (!count)
            {
                printLine(Print::Error, "No Vulkan physical devices.");
                return 1;
            }
            std::vector<VkPhysicalDevice> devices(count);
            vkEnumeratePhysicalDevices(instance, &count, devices.data());
            printCaps(devices[0]);
            return 0;
        }

        VulkanDeviceConfig deviceConfig;
        applyRecommendedSurfaceFormats(deviceConfig,
            args.sdr ? SurfaceFormatIntent::SDR : SurfaceFormatIntent::HDR);

        VulkanContext context(instance);

        EncodeOptions options;
        options.compression = compression;
        options.codec = codecFromName(args.format);
        options.effort = args.effort;
        if (args.backend == "compute")
            options.backend = EncodeBackend::Compute;
        else if (args.backend == "cpu")
            options.backend = EncodeBackend::Cpu;
        else if (args.backend == "auto")
            options.backend = EncodeBackend::Auto;
        else
        {
            printLine(Print::Error, "Unknown --backend '{}' (use auto|compute|cpu).", args.backend);
            return 1;
        }

        // Native decode first — EXR/UltraHDR land as float; LDR as integer.
        auto native = std::make_unique<Bitmap>(args.filename);
        if (!native->image)
        {
            printLine(Print::Error, "Failed to load '{}'.", args.filename);
            return 1;
        }

        const Format rgba8(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8);
        const Format rgba16f(64, Format::FLOAT16, Format::RGBA, 16, 16, 16, 16);
        const Format rgba32f(128, Format::FLOAT32, Format::RGBA, 32, 32, 32, 32);
        const bool bc6h = (compression == TextureCompression::BC6H_UF16 ||
                           compression == TextureCompression::BC6H_SF16);
        const bool astc_hdr = (compression == TextureCompression::ASTC_FLOAT_4x4);
        const bool hdr_source = bc6h || astc_hdr;

        std::unique_ptr<Bitmap> encodeSource;
        if (hdr_source)
        {
            // Keep FP16/FP32 as-is; promote LDR → FP16; demote FP64 → FP32.
            if (native->format.type == Format::FLOAT16)
            {
                if (native->format == rgba16f)
                    encodeSource = std::move(native);
                else
                {
                    encodeSource = std::make_unique<Bitmap>(native->width, native->height, rgba16f);
                    encodeSource->blit(0, 0, *native);
                }
            }
            else if (native->format.type == Format::FLOAT32)
            {
                if (native->format == rgba32f)
                    encodeSource = std::move(native);
                else
                {
                    encodeSource = std::make_unique<Bitmap>(native->width, native->height, rgba32f);
                    encodeSource->blit(0, 0, *native);
                }
            }
            else if (native->format.type == Format::FLOAT64)
            {
                encodeSource = std::make_unique<Bitmap>(native->width, native->height, rgba32f);
                encodeSource->blit(0, 0, *native);
            }
            else
            {
                encodeSource = std::make_unique<Bitmap>(native->width, native->height, rgba16f);
                encodeSource->blit(0, 0, *native);
            }
        }
        else
        {
            if (native->format == rgba8)
                encodeSource = std::move(native);
            else
            {
                encodeSource = std::make_unique<Bitmap>(native->width, native->height, rgba8);
                encodeSource->blit(0, 0, *native);
            }
        }

        const char* typeName =
            encodeSource->format.type == Format::FLOAT16 ? "FP16" :
            encodeSource->format.type == Format::FLOAT32 ? "FP32" :
            encodeSource->format.type == Format::FLOAT64 ? "FP64" :
            encodeSource->format.isFloat() ? "float" : "UNORM";
        printLine("source:  {}x{}  {}  {}-bit  ({} bytes/px)",
            encodeSource->width, encodeSource->height, typeName,
            encodeSource->format.bits, encodeSource->format.bytes());

        std::string title = args.filename;
        if (auto slash = title.find_last_of("/\\"); slash != std::string::npos)
            title = title.substr(slash + 1);

        const bool useSingle = args.bench || args.single;
        int cols = 1, rows = 1;
        if (!useSingle)
        {
            const bool is_bc6h =
                compression == TextureCompression::BC6H_UF16 ||
                compression == TextureCompression::BC6H_SF16;
            const bool is_bc7 = compression == TextureCompression::BC7_UNORM;
            const bool is_etc1 = compression == TextureCompression::ETC1_RGB;
            const bool is_etc2 =
                compression == TextureCompression::ETC2_RGB ||
                compression == TextureCompression::ETC2_SRGB ||
                compression == TextureCompression::ETC2_RGB_ALPHA1 ||
                compression == TextureCompression::ETC2_SRGB_ALPHA1 ||
                compression == TextureCompression::ETC2_RGBA ||
                compression == TextureCompression::ETC2_SRGB_ALPHA8;
            const bool is_eac =
                compression == TextureCompression::EAC_R11 ||
                compression == TextureCompression::EAC_SIGNED_R11 ||
                compression == TextureCompression::EAC_RG11 ||
                compression == TextureCompression::EAC_SIGNED_RG11;
            const bool is_astc = options.codec == EncodeCodec::AstcArm ||
                options.codec == EncodeCodec::AstcNiepp ||
                options.codec == EncodeCodec::AstcNiepp2 ||
                options.codec == EncodeCodec::AstcHdr ||
                compression == TextureCompression::ASTC_UNORM_4x4 ||
                compression == TextureCompression::ASTC_FLOAT_4x4;
            const bool has_compute =
                compression == TextureCompression::BC1_UNORM ||
                compression == TextureCompression::BC1_UNORM_ALPHA ||
                compression == TextureCompression::BC3_UNORM ||
                compression == TextureCompression::BC4_UNORM ||
                compression == TextureCompression::BC5_UNORM ||
                is_bc6h || is_bc7 || is_etc1 || is_etc2 || is_eac || is_astc;
            const bool skip_cpu = is_bc6h || is_bc7 || is_eac || is_etc2 ||
                options.codec == EncodeCodec::AstcHdr;
            const int tiles = skip_cpu ? 5 : (has_compute ? 6 : 2);
            gridDims(tiles, cols, rows);
        }
        auto [ww, wh] = useSingle
            ? std::pair<int,int>{ std::min(encodeSource->width, 1280),
                                  int(std::lround(1280.0 * encodeSource->height / std::max(encodeSource->width, 1))) }
            : windowSizeForGrid(encodeSource->width, encodeSource->height, cols, rows);

        GridWindow window(context, ww, wh, std::move(encodeSource), options.compression,
                          title, args.bench, args.single, options, deviceConfig, hdr_source);
        if (!window.isDeviceReady())
        {
            printLine(Print::Error, "Vulkan device/swapchain setup failed.");
            return 1;
        }

        EventLoopConfig config;
        config.mode = FrameMode::Continuous;
        config.trackDisplayRefreshRate = !args.bench;
        config.waitForFrame = true;

        EventLoop loop;
        loop.attach(window, config);
        loop.run();
    }
    catch (Exception& e)
    {
        printLine(Print::Error, "{}", e.what());
        return 1;
    }

    return 0;
}
