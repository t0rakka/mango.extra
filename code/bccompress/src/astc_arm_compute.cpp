#include "astc_arm_compute.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#include <mango/core/core.hpp>
#include <mango/image/compression.hpp>
#include <mango/vulkan/compiler.hpp>

using namespace mango;
using namespace mango::image;
using namespace mango::vulkan;

namespace bccompress
{
namespace
{

    static const char* kAstcArmSource =
#include "astc_arm_shader.inc"
    ;

    struct PushConstants
    {
        u32 width;
        u32 height;
        u32 blocksX;
        u32 effort;
        u32 ntop;
        u32 blockBase;
        u32 blockCount;
        u32 groups;
        u32 slots;
    };

    // Ranked candidates refined per block, by effort (pass 1 runs one invocation per rank).
    // e0: ntop=1 is ~2× faster than 3 at ~−0.1 dB on mango1; raise via ASTC_ARM_NTOP.
    static const u32 kTopCount[4] = { 1, 4, 6, 10 };

    // Candidate slots per block by effort: 1 partition, 2-partition seeds, dual plane.
    // Slots: 1p + KPART 2p seeds + dual planes. e0 keeps one dual (best channel).
    static const u32 kSlotCount[4] = { 1 + 0 + 1, 1 + 2 + 1, 1 + 4 + 3, 1 + 8 + 3 };

    // Sweep assigns one group per grid width (segW = group + 2), covering widths 2..min(bw,12).

    // Scratch memory budget per chunk of blocks.
    constexpr u64 kChunkBytes = 256ull << 20;

    static const int kSizes[AstcArmCompute::kSizeCount][2] = {
        {4,4},{5,4},{5,5},{6,5},{6,6},{8,5},{8,6},{8,8},
        {10,5},{10,6},{10,8},{10,10},{12,10},{12,12}
    };

#include "astc_arm_tables.inc"

    // Must match astc_arm.glsl Tables layout.
    constexpr u32 kModesPerSize = 1024;
    constexpr u32 kPartStride = 8;

    constexpr u32 kOffModeCount = 0;
    constexpr u32 kOffModes = kOffModeCount + 16;
    constexpr u32 kOffParts = kOffModes + AstcArmCompute::kSizeCount * kModesPerSize * 4;
    constexpr u32 kOffWUnq = kOffParts + AstcArmCompute::kSizeCount * 1024 * kPartStride;
    constexpr u32 kOffWScr = kOffWUnq + 12 * 32;
    constexpr u32 kOffCUnq = kOffWScr + 12 * 32;
    constexpr u32 kOffCScr = kOffCUnq + 17 * 512;
    constexpr u32 kOffTrits = kOffCScr + 17 * 256;
    constexpr u32 kOffQuints = kOffTrits + 243;
    constexpr u32 kOffPinv = kOffQuints + 125;
    constexpr u32 kMaxGrids = 128;
    constexpr u32 kOffGridCount = kOffPinv + 6 * 13 * 144;
    constexpr u32 kOffGrids = (kOffGridCount + 32 + 1) & ~1u;
    constexpr u32 kOffGinv = kOffGrids + AstcArmCompute::kSizeCount * 2 * kMaxGrids * 2;
    constexpr u32 kTableWords = kOffGinv + 6 * 13 * 144;
    static_assert(kOffGridCount + 32 == kOffGrids, "grids must follow grid_count without padding (std430 uvec2 alignment)");

    // Block dimensions with pseudo-inverse tables: 4, 5, 6, 8, 10, 12.
    static const int kDims[6] = { 4, 5, 6, 8, 10, 12 };

    // Least-squares inverse of the 1D ASTC weight infill (d texels <- m grid points), m x d, row-major,
    // and the inverse of its Gram matrix A^T A, m x m.
    void buildInfillPinv(int d, int m, float* out, float* gram_inv)
    {
        double A[12][12] = {};
        const int D = (1024 + d / 2) / (d - 1);
        for (int s = 0; s < d; ++s)
        {
            int gs = (D * s * (m - 1) + 32) >> 6;
            int js = gs >> 4;
            int fs = gs & 15;
            A[s][js] += (16 - fs) / 16.0;
            if (fs > 0)
                A[s][js + 1] += fs / 16.0;
        }

        // M = A^T A, then invert with Gauss-Jordan.
        double M[12][24] = {};
        for (int i = 0; i < m; ++i)
        {
            for (int j = 0; j < m; ++j)
                for (int s = 0; s < d; ++s)
                    M[i][j] += A[s][i] * A[s][j];
            M[i][m + i] = 1.0;
        }
        for (int c = 0; c < m; ++c)
        {
            int piv = c;
            for (int r = c + 1; r < m; ++r)
                if (std::abs(M[r][c]) > std::abs(M[piv][c])) piv = r;
            for (int k = 0; k < 2 * m; ++k)
                std::swap(M[c][k], M[piv][k]);
            double inv = 1.0 / M[c][c];
            for (int k = 0; k < 2 * m; ++k)
                M[c][k] *= inv;
            for (int r = 0; r < m; ++r)
            {
                if (r == c) continue;
                double f = M[r][c];
                for (int k = 0; k < 2 * m; ++k)
                    M[r][k] -= f * M[c][k];
            }
        }

        for (int j = 0; j < m; ++j)
            for (int k = 0; k < m; ++k)
                gram_inv[j * m + k] = float(M[j][m + k]);

        for (int j = 0; j < m; ++j)
            for (int s = 0; s < d; ++s)
            {
                double v = 0.0;
                for (int k = 0; k < m; ++k)
                    v += M[j][m + k] * A[s][k];
                out[j * d + s] = float(v);
            }
    }

    // (scale, divisor) for ISE bit count, indexed by quant method QUANT_2 .. QUANT_256.
    static const u8 kIseSizes[21][2] = {
        {1,0},{8,2},{2,0},{7,1},{13,2},{3,0},{10,1},{18,2},{4,0},{13,1},{23,2},
        {5,0},{16,1},{28,2},{6,0},{19,1},{33,2},{7,0},{22,1},{38,2},{8,0}
    };

    u32 iseBitCount(u32 count, u32 quant)
    {
        u32 scale = kIseSizes[quant][0];
        u32 div = (kIseSizes[quant][1] << 1) + 1;
        return (scale * count + div - 1) / div;
    }

    bool decodeBlockMode2D(u32 mode, u32& wx, u32& wy, bool& dual, u32& quant, u32& wbits)
    {
        u32 base_quant = (mode >> 4) & 1;
        u32 H = (mode >> 9) & 1;
        u32 D = (mode >> 10) & 1;
        u32 A = (mode >> 5) & 3;
        wx = 0;
        wy = 0;

        if ((mode & 3) != 0)
        {
            base_quant |= (mode & 3) << 1;
            u32 B = (mode >> 7) & 3;
            switch ((mode >> 2) & 3)
            {
                case 0: wx = B + 4; wy = A + 2; break;
                case 1: wx = B + 8; wy = A + 2; break;
                case 2: wx = A + 2; wy = B + 8; break;
                case 3:
                    B &= 1;
                    if (mode & 0x100) { wx = B + 2; wy = A + 2; }
                    else { wx = A + 2; wy = B + 6; }
                    break;
            }
        }
        else
        {
            base_quant |= ((mode >> 2) & 3) << 1;
            if (((mode >> 2) & 3) == 0)
                return false;
            u32 B = (mode >> 9) & 3;
            switch ((mode >> 7) & 3)
            {
                case 0: wx = 12; wy = A + 2; break;
                case 1: wx = A + 2; wy = 12; break;
                case 2: wx = A + 6; wy = B + 6; D = 0; H = 0; break;
                case 3:
                    switch ((mode >> 5) & 3)
                    {
                        case 0: wx = 6; wy = 10; break;
                        case 1: wx = 10; wy = 6; break;
                        default: return false;
                    }
                    break;
            }
        }

        u32 count = wx * wy * (D + 1);
        quant = (base_quant - 2) + 6 * H;
        dual = D != 0;
        wbits = iseBitCount(count, quant);
        return count <= 64 && wbits >= 24 && wbits <= 96;
    }

    // Highest color quant (QUANT_6 = 4 .. QUANT_256 = 20) that fits, or 255.
    u32 colorQuantFor(u32 values, int avail_bits)
    {
        for (int q = 20; q >= 4; --q)
            if (int(iseBitCount(values, u32(q))) <= avail_bits)
                return u32(q);
        return 255;
    }

    u32 hash52(u32 inp)
    {
        inp ^= inp >> 15;
        inp *= 0xEEDE0891u;
        inp ^= inp >> 5;
        inp += inp << 16;
        inp ^= inp >> 7;
        inp ^= inp >> 3;
        inp ^= inp << 6;
        inp ^= inp >> 17;
        return inp;
    }

    int selectPartition(int seed, int x, int y, int partition_count, bool small_block)
    {
        if (small_block)
        {
            x <<= 1;
            y <<= 1;
        }
        seed += (partition_count - 1) * 1024;
        u32 rnum = hash52(u32(seed));

        u8 s[13];
        s[1] = rnum & 0xF;
        s[2] = (rnum >> 4) & 0xF;
        s[3] = (rnum >> 8) & 0xF;
        s[4] = (rnum >> 12) & 0xF;
        s[5] = (rnum >> 16) & 0xF;
        s[6] = (rnum >> 20) & 0xF;
        s[7] = (rnum >> 24) & 0xF;
        s[8] = (rnum >> 28) & 0xF;
        s[9] = (rnum >> 18) & 0xF;
        s[10] = (rnum >> 22) & 0xF;
        s[11] = (rnum >> 26) & 0xF;
        s[12] = ((rnum >> 30) | (rnum << 2)) & 0xF;
        for (int i = 1; i <= 12; ++i)
            s[i] = u8(s[i] * s[i]);

        int sh1, sh2;
        if (seed & 1)
        {
            sh1 = (seed & 2) ? 4 : 5;
            sh2 = (partition_count == 3) ? 6 : 5;
        }
        else
        {
            sh1 = (partition_count == 3) ? 6 : 5;
            sh2 = (seed & 2) ? 4 : 5;
        }
        int sh3 = (seed & 0x10) ? sh1 : sh2;

        s[1] >>= sh1; s[2] >>= sh2; s[3] >>= sh1; s[4] >>= sh2;
        s[5] >>= sh1; s[6] >>= sh2; s[7] >>= sh1; s[8] >>= sh2;
        s[9] >>= sh3; s[10] >>= sh3; s[11] >>= sh3; s[12] >>= sh3;

        int a = int((s[1] * x + s[2] * y + (rnum >> 14)) & 0x3F);
        int b = int((s[3] * x + s[4] * y + (rnum >> 10)) & 0x3F);
        int c = int((s[5] * x + s[6] * y + (rnum >> 6)) & 0x3F);
        int d = int((s[7] * x + s[8] * y + (rnum >> 2)) & 0x3F);

        if (partition_count <= 3) d = 0;
        if (partition_count <= 2) c = 0;
        if (partition_count <= 1) b = 0;

        if (a >= b && a >= c && a >= d) return 0;
        if (b >= c && b >= d) return 1;
        if (c >= d) return 2;
        return 3;
    }

    std::vector<u32> buildTables(std::string& error)
    {
        std::vector<u32> data(kTableWords, 0);

        for (int si = 0; si < AstcArmCompute::kSizeCount; ++si)
        {
            const u32 bw = u32(kSizes[si][0]);
            const u32 bh = u32(kSizes[si][1]);

            struct Mode { u32 bits, wx, wy, quant, dual, cq1, cq2; };
            std::vector<Mode> list;
            for (u32 m = 0; m < 2048; ++m)
            {
                u32 wx, wy, quant, wbits;
                bool dual;
                if (!decodeBlockMode2D(m, wx, wy, dual, quant, wbits))
                    continue;
                if (wx > bw || wy > bh)
                    continue;
                bool dup = false;
                for (const Mode& e : list)
                    dup |= (e.wx == wx && e.wy == wy && e.quant == quant && e.dual == u32(dual));
                if (dup)
                    continue;
                // Dual plane: 1 partition only; the 2-bit plane-2 component selector sits below the weights.
                u32 cq1 = colorQuantFor(6, 128 - 17 - int(wbits) - (dual ? 2 : 0));
                u32 cq2 = dual ? 255 : colorQuantFor(12, 128 - 29 - int(wbits));
                if (cq1 == 255 && cq2 == 255)
                    continue;
                list.push_back({ m, wx, wy, quant, u32(dual), cq1, cq2 });
            }
            std::sort(list.begin(), list.end(), [](const Mode& a, const Mode& b)
            {
                if (a.dual != b.dual) return a.dual < b.dual;
                if (a.wx != b.wx) return a.wx < b.wx;
                if (a.wy != b.wy) return a.wy < b.wy;
                return a.quant < b.quant;
            });
            if (list.size() > kModesPerSize)
            {
                error = "ASTC arm: block mode table overflow";
                return {};
            }
            data[kOffModeCount + si] = u32(list.size());
            for (size_t i = 0; i < list.size(); ++i)
            {
                // Grid lists: modes are sorted by (dual, wx, wy), so each grid is a contiguous range.
                const u32 list_index = si * 2 + list[i].dual;
                u32& count = data[kOffGridCount + list_index];
                u32* grids = &data[kOffGrids + list_index * kMaxGrids * 2];
                const u32 shape = list[i].wx | (list[i].wy << 8);
                const u32 percentile = kModePercentile[si * 2048 + list[i].bits];
                if (count == 0 || (grids[(count - 1) * 2 + 1] & 0xFFFF) != shape)
                {
                    if (count == kMaxGrids)
                    {
                        error = "ASTC arm: grid table overflow";
                        return {};
                    }
                    grids[count * 2 + 0] = u32(i);
                    grids[count * 2 + 1] = shape | (0xFFFFu << 16);
                    ++count;
                }
                u32& g = grids[(count - 1) * 2 + 1];
                g = (g & 0xFFFF) | (std::min(g >> 16, percentile) << 16);
                grids[(count - 1) * 2 + 0] += 1u << 16;

                u32* dst = &data[kOffModes + (si * kModesPerSize + u32(i)) * 4];
                dst[0] = list[i].bits;
                dst[1] = list[i].wx | (list[i].wy << 8);
                dst[2] = list[i].quant | (list[i].dual << 8);
                dst[3] = list[i].cq1 | (list[i].cq2 << 8) | (u32(kModePercentile[si * 2048 + list[i].bits]) << 16);
            }

            const u32 ntex = bw * bh;
            const bool small_block = ntex < 32;
            std::vector<std::array<u32, 5>> seen;
            for (int seed = 0; seed < 1024; ++seed)
            {
                std::array<u32, 5> mask {};
                u32 ones = 0;
                for (u32 y = 0; y < bh; ++y)
                for (u32 x = 0; x < bw; ++x)
                {
                    u32 t = y * bw + x;
                    if (selectPartition(seed, int(x), int(y), 2, small_block) == 1)
                    {
                        mask[t >> 5] |= 1u << (t & 31);
                        ++ones;
                    }
                }
                u32* dst = &data[kOffParts + (si * 1024 + u32(seed)) * kPartStride];
                for (int k = 0; k < 5; ++k)
                    dst[k] = mask[k];

                bool valid = ones > 0 && ones < ntex;
                if (valid)
                {
                    std::array<u32, 5> canon = mask;
                    if (canon[0] & 1)
                    {
                        for (u32 t = 0; t < ntex; ++t)
                            canon[t >> 5] ^= 1u << (t & 31);
                    }
                    valid = std::find(seen.begin(), seen.end(), canon) == seen.end();
                    if (valid)
                        seen.push_back(canon);
                }
                dst[7] = valid ? 1u : 0u;
            }
        }

        for (u32 i = 0; i < 12 * 32; ++i)
        {
            data[kOffWUnq + i] = kWeightUnquant[i];
            data[kOffWScr + i] = kWeightScramble[i];
        }
        for (u32 i = 0; i < 17 * 512; ++i)
            data[kOffCUnq + i] = kColorUnquantToUquant[i];
        for (u32 i = 0; i < 17 * 256; ++i)
            data[kOffCScr + i] = kColorUquantToScrambled[i];
        for (u32 i = 0; i < 243; ++i)
            data[kOffTrits + i] = kIntegerOfTrits[i];
        for (u32 i = 0; i < 125; ++i)
            data[kOffQuints + i] = kIntegerOfQuints[i];

        for (int di = 0; di < 6; ++di)
        {
            const int d = kDims[di];
            for (int m = 2; m <= std::min(d, 12); ++m)
            {
                float pinv[144];
                float ginv[144];
                buildInfillPinv(d, m, pinv, ginv);
                std::memcpy(&data[kOffPinv + (di * 13 + m) * 144], pinv, size_t(m * d) * sizeof(float));
                std::memcpy(&data[kOffGinv + (di * 13 + m) * 144], ginv, size_t(m * m) * sizeof(float));
            }
        }

        return data;
    }

} // namespace

    int AstcArmCompute::sizeIndex(int block_w, int block_h)
    {
        for (int i = 0; i < kSizeCount; ++i)
            if (kSizes[i][0] == block_w && kSizes[i][1] == block_h)
                return i;
        return -1;
    }

    void AstcArmCompute::sizeDims(int index, int& block_w, int& block_h)
    {
        index = std::clamp(index, 0, kSizeCount - 1);
        block_w = kSizes[index][0];
        block_h = kSizes[index][1];
    }

    AstcArmComputeAvailability queryAstcArmCompute(VkPhysicalDevice)
    {
        return { true, "ASTC arm compute available (all 2D LDR footprints)" };
    }

    bool AstcArmCompute::buildSize(int si, u32 ntop, std::string& error)
    {
        SizePipe& pipe = m_sizes[si];
        const char* envDefines = std::getenv("ASTC_ARM_DEFINES");
        const std::string defineKey = envDefines ? envDefines : "";
        if (pipe.pipeline[0] && pipe.maxTop == ntop && pipe.defineKey == defineKey)
            return true;
        // Effort / ntop / defines changed: drop the previous specialization for this footprint.
        if (pipe.pipeline[0])
        {
            for (int p = 0; p < kPassCount; ++p)
            {
                if (pipe.pipeline[p]) vkDestroyPipeline(m_device, pipe.pipeline[p], nullptr);
                if (pipe.shader[p]) vkDestroyShaderModule(m_device, pipe.shader[p], nullptr);
                pipe.pipeline[p] = VK_NULL_HANDLE;
                pipe.shader[p] = VK_NULL_HANDLE;
            }
            pipe.maxTop = 0;
            pipe.defineKey.clear();
        }

        std::string defines;
        if (envDefines)
        {
            // "A=1;B" -> "#define A 1\n#define B\n"
            std::string list = envDefines;
            size_t start = 0;
            while (start < list.size())
            {
                size_t end = list.find(';', start);
                std::string item = list.substr(start, end == std::string::npos ? std::string::npos : end - start);
                size_t eq = item.find('=');
                if (!item.empty())
                    defines += "#define " + (eq == std::string::npos ? item : item.substr(0, eq) + " " + item.substr(eq + 1)) + "\n";
                if (end == std::string::npos) break;
                start = end + 1;
            }
        }
        // Keep private top-N arrays tight: register pressure in sweep scales with MAX_TOP.
        if (defines.find("MAX_TOP") == std::string::npos)
            defines += "#define MAX_TOP " + std::to_string(ntop) + "\n";
        // ntop==1: skip shape counting-sort; refine candidates in buffer order.
        if (ntop == 1 && defines.find("TUNE_DIRECT_REFINE") == std::string::npos
            && defines.find("TUNE_SORT_REFINE") == std::string::npos)
            defines += "#define TUNE_DIRECT_REFINE\n";

        Compiler compiler;
        const std::string name = std::to_string(kSizes[si][0]) + "x" + std::to_string(kSizes[si][1]);
        for (int pass = 0; pass < kPassCount; ++pass)
        {
            char buffer[128];
            std::snprintf(buffer, sizeof(buffer), "#define DIM_X %d\n#define DIM_Y %d\n#define SIZE_INDEX %d\n#define PASS %d\n",
                kSizes[si][0], kSizes[si][1], si, pass);
            std::string preamble = buffer + defines;
            Shader shader = compiler.compile(kAstcArmSource, ShaderStage::Compute, preamble.c_str());
            if (!shader)
            {
                error = "ASTC arm shader compile failed for " + name + ":\n" + shader.log;
                return false;
            }
            pipe.shader[pass] = Compiler::createShaderModule(m_device, shader);

            VkComputePipelineCreateInfo pipeInfo {
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = pipe.shader[pass], .pName = "main" },
                .layout = m_pipeline_layout,
            };
            if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pipe.pipeline[pass]) != VK_SUCCESS)
            {
                error = "ASTC arm: pipeline failed for " + name;
                return false;
            }
        }
        pipe.maxTop = ntop;
        pipe.defineKey = defineKey;
        return true;
    }

    AstcArmCompute::~AstcArmCompute()
    {
        destroy();
    }

    void AstcArmCompute::destroy()
    {
        if (m_device == VK_NULL_HANDLE)
            return;
        if (m_desc_pool) vkDestroyDescriptorPool(m_device, m_desc_pool, nullptr);
        if (m_tables) vkDestroyBuffer(m_device, m_tables, nullptr);
        if (m_tables_memory) vkFreeMemory(m_device, m_tables_memory, nullptr);
        m_tables = VK_NULL_HANDLE;
        m_tables_memory = VK_NULL_HANDLE;
        if (m_sampler) vkDestroySampler(m_device, m_sampler, nullptr);
        for (auto& s : m_sizes)
        {
            for (int p = 0; p < kPassCount; ++p)
            {
                if (s.pipeline[p]) vkDestroyPipeline(m_device, s.pipeline[p], nullptr);
                if (s.shader[p]) vkDestroyShaderModule(m_device, s.shader[p], nullptr);
            }
            s = {};
        }
        if (m_pipeline_layout) vkDestroyPipelineLayout(m_device, m_pipeline_layout, nullptr);
        if (m_set_layout) vkDestroyDescriptorSetLayout(m_device, m_set_layout, nullptr);
        m_desc_pool = VK_NULL_HANDLE;
        m_sampler = VK_NULL_HANDLE;
        m_pipeline_layout = VK_NULL_HANDLE;
        m_set_layout = VK_NULL_HANDLE;
        m_device = VK_NULL_HANDLE;
        m_physical = VK_NULL_HANDLE;
        m_queue = VK_NULL_HANDLE;
        m_pool = VK_NULL_HANDLE;
        m_ready = false;
    }

    u32 AstcArmCompute::findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const
    {
        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceMemoryProperties(m_physical, &memProps);
        for (u32 i = 0; i < memProps.memoryTypeCount; ++i)
            if ((typeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props)
                return i;
        return 0;
    }

    void AstcArmCompute::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                   VkMemoryPropertyFlags props,
                                   VkBuffer& buffer, VkDeviceMemory& memory) const
    {
        VkBufferCreateInfo info { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
        vkCreateBuffer(m_device, &info, nullptr, &buffer);
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(m_device, buffer, &req);
        VkMemoryAllocateInfo alloc { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = findMemoryType(req.memoryTypeBits, props) };
        vkAllocateMemory(m_device, &alloc, nullptr, &memory);
        vkBindBufferMemory(m_device, buffer, memory, 0);
    }

    void AstcArmCompute::submitOneTime(const std::function<void(VkCommandBuffer)>& record) const
    {
        VkCommandBufferAllocateInfo alloc { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = m_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(m_device, &alloc, &cmd);
        VkCommandBufferBeginInfo begin { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        vkBeginCommandBuffer(cmd, &begin);
        record(cmd);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo submit { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
        vkQueueSubmit(m_queue, 1, &submit, VK_NULL_HANDLE);
        vkQueueWaitIdle(m_queue);
        vkFreeCommandBuffers(m_device, m_pool, 1, &cmd);
    }

    bool AstcArmCompute::create(VkPhysicalDevice physical, VkDevice device,
                             VkQueue queue, VkCommandPool pool, std::string& error)
    {
        destroy();
        m_physical = physical;
        m_device = device;
        m_queue = queue;
        m_pool = pool;

        std::vector<u32> tables = buildTables(error);
        if (tables.empty())
        {
            destroy();
            return false;
        }
        const VkDeviceSize tableBytes = tables.size() * sizeof(u32);
        createBuffer(tableBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            m_tables, m_tables_memory);
        {
            void* mapped = nullptr;
            vkMapMemory(m_device, m_tables_memory, 0, tableBytes, 0, &mapped);
            std::memcpy(mapped, tables.data(), size_t(tableBytes));
            vkUnmapMemory(m_device, m_tables_memory);
        }
        m_tables_bytes = tableBytes;

        VkDescriptorSetLayoutBinding bindings[10] = {
            { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        };
        VkDescriptorSetLayoutCreateInfo setInfo { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 10, .pBindings = bindings };
        if (vkCreateDescriptorSetLayout(m_device, &setInfo, nullptr, &m_set_layout) != VK_SUCCESS)
        {
            error = "ASTC arm: set layout failed";
            destroy();
            return false;
        }

        VkPushConstantRange push { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConstants) };
        VkPipelineLayoutCreateInfo plInfo { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &m_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push };
        if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipeline_layout) != VK_SUCCESS)
        {
            error = "ASTC arm: pipeline layout failed";
            destroy();
            return false;
        }

        VkDescriptorPoolSize poolSizes[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9 },
        };
        VkDescriptorPoolCreateInfo poolInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = poolSizes,
        };
        if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_desc_pool) != VK_SUCCESS)
        {
            error = "ASTC arm: descriptor pool failed";
            destroy();
            return false;
        }

        VkSamplerCreateInfo samplerInfo {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .maxLod = 1.0f,
        };
        if (vkCreateSampler(m_device, &samplerInfo, nullptr, &m_sampler) != VK_SUCCESS)
        {
            error = "ASTC arm: sampler failed";
            destroy();
            return false;
        }
        m_ready = true;
        return true;
    }

    AstcArmComputeEncodeResult AstcArmCompute::encodeFromImage(
        VkImage /*src_image*/, VkImageView src_view,
        u32 width, u32 height,
        int block_w, int block_h,
        int effort,
        VkFormat bc_format,
        VkImage* out_image, VkImageView* out_view, VkDeviceMemory* out_memory,
        u8* out_blocks, u64 out_bytes)
    {
        AstcArmComputeEncodeResult result;
        if (!ready())
        {
            result.error = "ASTC arm not initialized";
            return result;
        }

        const int si = sizeIndex(block_w, block_h);
        if (si < 0)
        {
            result.error = "ASTC arm: unsupported block size";
            return result;
        }
        u32 ntop = kTopCount[std::clamp(effort, 0, 3)];
        if (const char* env = std::getenv("ASTC_ARM_NTOP"))
            ntop = u32(std::clamp(std::atoi(env), 1, 16));
        if (!buildSize(si, ntop, result.error))
            return result;
        const SizePipe& pipe = m_sizes[si];

        // Match mango TextureCompression for this footprint (any UNORM size works for byte count).
        u32 tc_id = TextureCompression::ASTC_UNORM_4x4;
        static const u32 kTc[kSizeCount] = {
            TextureCompression::ASTC_UNORM_4x4,
            TextureCompression::ASTC_UNORM_5x4,
            TextureCompression::ASTC_UNORM_5x5,
            TextureCompression::ASTC_UNORM_6x5,
            TextureCompression::ASTC_UNORM_6x6,
            TextureCompression::ASTC_UNORM_8x5,
            TextureCompression::ASTC_UNORM_8x6,
            TextureCompression::ASTC_UNORM_8x8,
            TextureCompression::ASTC_UNORM_10x5,
            TextureCompression::ASTC_UNORM_10x6,
            TextureCompression::ASTC_UNORM_10x8,
            TextureCompression::ASTC_UNORM_10x10,
            TextureCompression::ASTC_UNORM_12x10,
            TextureCompression::ASTC_UNORM_12x12,
        };
        TextureCompression tc(kTc[si]);
        const u64 need = tc.getBlockBytes(int(width), int(height));
        if (out_blocks && out_bytes < need)
        {
            result.error = "ASTC arm: output buffer too small";
            return result;
        }

        const u32 blocksX = (width + u32(block_w) - 1u) / u32(block_w);
        const u32 blocksY = (height + u32(block_h) - 1u) / u32(block_h);
        const VkDeviceSize blockSize = need;

        VkBuffer blockBuf = VK_NULL_HANDLE;
        VkDeviceMemory blockMem = VK_NULL_HANDLE;
        createBuffer(blockSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, blockBuf, blockMem);

        VkImage bcImage = VK_NULL_HANDLE;
        VkDeviceMemory bcMem = VK_NULL_HANDLE;
        VkImageView bcView = VK_NULL_HANDLE;
        {
            VkImageCreateInfo imageInfo {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = bc_format,
                .extent = { width, height, 1 },
                .mipLevels = 1, .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            vkCreateImage(m_device, &imageInfo, nullptr, &bcImage);
            VkMemoryRequirements req;
            vkGetImageMemoryRequirements(m_device, bcImage, &req);
            VkMemoryAllocateInfo alloc { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) };
            vkAllocateMemory(m_device, &alloc, nullptr, &bcMem);
            vkBindImageMemory(m_device, bcImage, bcMem, 0);
            VkImageViewCreateInfo viewInfo {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = bcImage, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = bc_format,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            vkCreateImageView(m_device, &viewInfo, nullptr, &bcView);
        }

        VkDescriptorSet descSet = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsAlloc { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = m_desc_pool, .descriptorSetCount = 1, .pSetLayouts = &m_set_layout };
        vkAllocateDescriptorSets(m_device, &dsAlloc, &descSet);

        VkDescriptorImageInfo imageInfo { .sampler = m_sampler, .imageView = src_view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorBufferInfo bufferInfo { .buffer = blockBuf, .offset = 0, .range = blockSize };
        const bool debug = std::getenv("ASTC_ARM_DEBUG") != nullptr;
        const VkDeviceSize debugBytes = VkDeviceSize(blocksX) * blocksY * sizeof(float);
        VkBuffer debugBuf = VK_NULL_HANDLE;
        VkDeviceMemory debugMem = VK_NULL_HANDLE;
        createBuffer(debug ? debugBytes : 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, debugBuf, debugMem);

        // Scratch per block: candidate records, sweep partials, ranked candidate words, refined results.
        const u32 ntex = u32(block_w * block_h);
        const u32 recWords = 25 + (ntex + 31) / 32 + ntex;
        u32 nslots = kSlotCount[std::clamp(effort, 0, 3)];
        // TUNE_DUAL_ONLY: e0 keeps the winning dual plane and skips the 1-plane slot.
        if (effort <= 0)
        {
            if (const char* d = std::getenv("ASTC_ARM_DEFINES"); d && std::strstr(d, "TUNE_DUAL_ONLY"))
                nslots = 1;
        }
        // TUNE_NODUAL drops the e0 dual slot for speed A/B tests.
        if (effort <= 0)
        {
            if (const char* d = std::getenv("ASTC_ARM_DEFINES"); d && std::strstr(d, "TUNE_NODUAL"))
                nslots = 1 + 0 + 0;
        }
        // Widths 2..min(bw,12). One group per width keeps row-decimation shared and
        // the sweep uniform. ASTC_ARM_GROUPS=1 walks every width in one thread.
        const u32 widthGroups = u32(std::min(block_w, 12) - 1);
        const u32 groups = std::getenv("ASTC_ARM_GROUPS")
            ? u32(std::atoi(std::getenv("ASTC_ARM_GROUPS"))) : widthGroups;
        const u64 recBytes = u64(nslots) * recWords * 4;
        const u64 partialBytes = u64(nslots) * groups * ntop * 8;
        const u64 perBlock = recBytes + partialBytes + ntop * 4 + ntop * 32;
        const u32 totalBlocks = blocksX * blocksY;
        // Refine dispatches ntop invocations per block in one dimension (65535 workgroups max).
        const u64 maxChunk = std::min<u64>(kChunkBytes / perBlock, 65535ull * 64 / ntop) / 64 * 64;
        const u32 chunk = u32(std::clamp<u64>(maxChunk, 64, (totalBlocks + 63) / 64 * 64));

        VkBuffer candBuf = VK_NULL_HANDLE;
        VkDeviceMemory candMem = VK_NULL_HANDLE;
        VkBuffer resultBuf = VK_NULL_HANDLE;
        VkDeviceMemory resultMem = VK_NULL_HANDLE;
        VkBuffer recBuf = VK_NULL_HANDLE;
        VkDeviceMemory recMem = VK_NULL_HANDLE;
        VkBuffer partialBuf = VK_NULL_HANDLE;
        VkDeviceMemory partialMem = VK_NULL_HANDLE;
        createBuffer(u64(chunk) * ntop * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, candBuf, candMem);
        createBuffer(u64(chunk) * ntop * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, resultBuf, resultMem);
        createBuffer(u64(chunk) * recBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, recBuf, recMem);
        createBuffer(u64(chunk) * partialBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, partialBuf, partialMem);
        constexpr u32 kKeys = 384;     // astc_arm.glsl NKEYS
        VkBuffer binBuf = VK_NULL_HANDLE;
        VkDeviceMemory binMem = VK_NULL_HANDLE;
        VkBuffer orderBuf = VK_NULL_HANDLE;
        VkDeviceMemory orderMem = VK_NULL_HANDLE;
        createBuffer((2 * kKeys + 1) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, binBuf, binMem);
        createBuffer(u64(chunk) * ntop * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, orderBuf, orderMem);

        VkDescriptorBufferInfo tablesInfo { .buffer = m_tables, .offset = 0, .range = m_tables_bytes };
        VkDescriptorBufferInfo debugInfo { .buffer = debugBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo candInfo { .buffer = candBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo resultInfo { .buffer = resultBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo recInfo { .buffer = recBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo partialInfo { .buffer = partialBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo binInfo { .buffer = binBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo orderInfo { .buffer = orderBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkWriteDescriptorSet writes[10] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &imageInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bufferInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &tablesInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &debugInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &candInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &resultInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &recInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &partialInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &binInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &orderInfo },
        };
        vkUpdateDescriptorSets(m_device, 10, writes, 0, nullptr);

        PushConstants push { .width = width, .height = height, .blocksX = blocksX, .effort = u32(effort < 0 ? 0 : effort) | (debug ? 16u : 0u), .ntop = ntop, .groups = groups, .slots = nslots };

        const u32 nchunks = (totalBlocks + chunk - 1) / chunk;
        const VkMemoryBarrier passBarrier {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        auto recordPass = [&](VkCommandBuffer cmd, u32 base, int pass)
        {
            push.blockBase = base;
            push.blockCount = std::min(chunk, totalBlocks - base);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline_layout, 0, 1, &descSet, 0, nullptr);
            vkCmdPushConstants(cmd, m_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            // x: blocks, ranked candidates (scatter, refine) or one workgroup (scan);
            // y: grid group (sweep); z: candidate slot (sweep).
            const u32 items = push.blockCount * ntop;
            const u32 dispatchX[kPassCount] = { push.blockCount, push.blockCount, push.blockCount, 1, items, items, push.blockCount };
            const u32 dispatchY[kPassCount] = { 1, groups, 1, 1, 1, 1, 1 };
            const u32 dispatchZ[kPassCount] = { 1, nslots, 1, 1, 1, 1, 1 };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline[pass]);
            vkCmdDispatch(cmd, (dispatchX[pass] + 63) / 64, dispatchY[pass], dispatchZ[pass]);
        };

        // ASTC_ARM_PROFILE: run every pass as its own submit first and print wall time per pass.
        if (std::getenv("ASTC_ARM_PROFILE"))
        {
            static const char* kPassNames[kPassCount] = { "setup", "sweep", "rank", "scan", "scatter", "refine", "select" };
            submitOneTime([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, binBuf, 0, VK_WHOLE_SIZE, 0); });
            double ms[kPassCount] = {};
            const bool directRefine = (ntop == 1);
            for (int run = 0; run < 2; ++run)       // first run warms up clocks and caches
                for (u32 base = 0; base < totalBlocks; base += chunk)
                    for (int pass = 0; pass < kPassCount; ++pass)
                    {
                        if (directRefine && (pass == 3 || pass == 4))
                            continue;
                        const u64 p0 = Time::us();
                        submitOneTime([&](VkCommandBuffer cmd) { recordPass(cmd, base, pass); });
                        ms[pass] = (run == 0 || base == 0 ? 0.0 : ms[pass]) + double(Time::us() - p0) / 1000.0;
                    }
            std::printf("astc_arm passes (%u chunk%s of %u blocks):", nchunks, nchunks > 1 ? "s" : "", chunk);
            for (int pass = 0; pass < kPassCount; ++pass)
                std::printf("  %s %.2f", kPassNames[pass], ms[pass]);
            std::printf(" ms\n");
        }

        const u64 t0 = Time::us();
        submitOneTime([&](VkCommandBuffer cmd)
        {
            // ntop==1 uses TUNE_DIRECT_REFINE and never reads the sort bins.
            const bool directRefine = (ntop == 1);
            if (!directRefine)
            {
                vkCmdFillBuffer(cmd, binBuf, 0, VK_WHOLE_SIZE, 0);
                VkMemoryBarrier fillBarrier {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &fillBarrier, 0, nullptr, 0, nullptr);
            }
            // Passes: 0 setup, 1 sweep, 2 rank, 3 scan, 4 scatter, 5 refine, 6 select.
            for (u32 base = 0; base < totalBlocks; base += chunk)
                for (int pass = 0; pass < kPassCount; ++pass)
                {
                    if (directRefine && (pass == 3 || pass == 4))
                        continue;
                    if (base > 0 || pass > 0)
                        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &passBarrier, 0, nullptr, 0, nullptr);
                    recordPass(cmd, base, pass);
                }

            VkBufferMemoryBarrier blockBarrier {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = blockBuf, .offset = 0, .size = blockSize,
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 1, &blockBarrier, 0, nullptr);

            VkImageMemoryBarrier bcToDst {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = bcImage,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &bcToDst);

            VkBufferImageCopy region { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { width, height, 1 } };
            vkCmdCopyBufferToImage(cmd, blockBuf, bcImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            VkImageMemoryBarrier bcToSample = bcToDst;
            bcToSample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bcToSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            bcToSample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bcToSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &bcToSample);
        });
        result.encode_ms = double(Time::us() - t0) / 1000.0;

        if (debug)
        {
            void* mapped = nullptr;
            vkMapMemory(m_device, debugMem, 0, debugBytes, 0, &mapped);
            const float* e = static_cast<const float*>(mapped);
            double sum = 0.0;
            for (u64 i = 0; i < u64(blocksX) * blocksY; ++i)
                sum += e[i];
            vkUnmapMemory(m_device, debugMem);
            double mse = sum / (double(blocksX) * blocksY * block_w * block_h * 3.0) / (255.0 * 255.0);
            std::printf("astc_arm predicted: MSE %g  PSNR %.2f dB (block-padded)\n", mse, 10.0 * std::log10(1.0 / mse));
        }
        vkDestroyBuffer(m_device, debugBuf, nullptr);
        vkFreeMemory(m_device, debugMem, nullptr);

        if (out_blocks)
        {
            VkBuffer blockRead = VK_NULL_HANDLE;
            VkDeviceMemory blockReadMem = VK_NULL_HANDLE;
            createBuffer(blockSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                blockRead, blockReadMem);
            submitOneTime([&](VkCommandBuffer cmd)
            {
                VkBufferCopy bc { .size = blockSize };
                vkCmdCopyBuffer(cmd, blockBuf, blockRead, 1, &bc);
                VkBufferMemoryBarrier hostBarrier {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = blockRead, .offset = 0, .size = blockSize,
                };
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                    0, 0, nullptr, 1, &hostBarrier, 0, nullptr);
            });
            void* mapped = nullptr;
            vkMapMemory(m_device, blockReadMem, 0, blockSize, 0, &mapped);
            std::memcpy(out_blocks, mapped, size_t(blockSize));
            vkUnmapMemory(m_device, blockReadMem);
            vkDestroyBuffer(m_device, blockRead, nullptr);
            vkFreeMemory(m_device, blockReadMem, nullptr);
        }

        vkFreeDescriptorSets(m_device, m_desc_pool, 1, &descSet);
        vkDestroyBuffer(m_device, candBuf, nullptr);
        vkFreeMemory(m_device, candMem, nullptr);
        vkDestroyBuffer(m_device, resultBuf, nullptr);
        vkFreeMemory(m_device, resultMem, nullptr);
        vkDestroyBuffer(m_device, recBuf, nullptr);
        vkFreeMemory(m_device, recMem, nullptr);
        vkDestroyBuffer(m_device, partialBuf, nullptr);
        vkFreeMemory(m_device, partialMem, nullptr);
        vkDestroyBuffer(m_device, binBuf, nullptr);
        vkFreeMemory(m_device, binMem, nullptr);
        vkDestroyBuffer(m_device, orderBuf, nullptr);
        vkFreeMemory(m_device, orderMem, nullptr);
        vkDestroyBuffer(m_device, blockBuf, nullptr);
        vkFreeMemory(m_device, blockMem, nullptr);

        *out_image = bcImage;
        *out_view = bcView;
        *out_memory = bcMem;
        result.success = true;
        return result;
    }

} // namespace bccompress
