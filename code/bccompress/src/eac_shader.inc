R"GLSL(
#version 450
/*
    EAC R11 unsigned/signed compute encoder — Phase 5.

    Fast seeded search (Basis/Skia-style): per-table base/mult from block
    min/max, small windows, local refine. Packing: Betsy MIT lineage.
    One thread per 4x4 block. See info/LICENSE-ETC.md.
*/
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(binding = 0) uniform sampler2D uSrc;
layout(std430, binding = 1) writeonly buffer Blocks {
    uvec2 blocks[];
};

layout(push_constant) uniform Push {
    uint width;
    uint height;
    uint blocksX;
    uint channel; // 0=R, 1=G
    uint signedMode;
} u;

const int kMod[16][8] = {
    { -3, -6, -9, -15, 2, 5, 8, 14 },
    { -3, -7, -10, -13, 2, 6, 9, 12 },
    { -2, -5, -8, -13, 1, 4, 7, 12 },
    { -2, -4, -6, -13, 1, 3, 5, 12 },
    { -3, -6, -8, -12, 2, 5, 7, 11 },
    { -3, -7, -9, -11, 2, 6, 8, 10 },
    { -4, -7, -8, -11, 3, 6, 7, 10 },
    { -3, -5, -8, -11, 2, 4, 7, 10 },
    { -2, -6, -8, -10, 1, 5, 7, 9 },
    { -2, -5, -8, -10, 1, 4, 7, 9 },
    { -2, -4, -8, -10, 1, 3, 7, 9 },
    { -2, -5, -7, -10, 1, 4, 6, 9 },
    { -3, -4, -7, -10, 2, 3, 6, 9 },
    { -1, -2, -3, -10, 0, 1, 2, 9 },
    { -4, -6, -8, -9, 3, 5, 7, 8 },
    { -3, -5, -7, -9, 2, 4, 6, 8 }
};
const int kTabMin[16] = int[](-15,-13,-13,-13,-12,-11,-11,-11,-10,-10,-10,-10,-10,-10,-9,-9);
const int kTabMax[16] = int[](14,12,12,12,11,10,10,10,9,9,9,9,9,9,8,8);

int clampi(int v, int lo, int hi) { return clamp(v, lo, hi); }

int loadPixel(ivec2 base, int i)
{
    int x = i >> 2;
    int y = i & 3;
    ivec2 p = clamp(base + ivec2(x, y), ivec2(0),
                    ivec2(int(u.width) - 1, int(u.height) - 1));
    float v = (u.channel != 0u) ? texelFetch(uSrc, p, 0).g : texelFetch(uSrc, p, 0).r;
    if (u.signedMode != 0u)
        return int(round((v * 2.0 - 1.0) * 1023.0));
    return int(round(v * 2047.0));
}

uint evalError(int pixels[16], int baseCw, int mult, int table, uint bestSoFar)
{
    int base = (u.signedMode != 0u) ? (baseCw * 8) : (baseCw * 8 + 4);
    int m = mult > 0 ? mult * 8 : 1;
    int lo = (u.signedMode != 0u) ? -1023 : 0;
    int hi = (u.signedMode != 0u) ? 1023 : 2047;
    uint err = 0u;
    for (int i = 0; i < 16; ++i)
    {
        int best = 0x7fffffff;
        int px = pixels[i];
        // Unrolled-ish tight loop; early-out on bound.
        for (int j = 0; j < 8; ++j)
            best = min(best, abs(px - clampi(base + kMod[table][j] * m, lo, hi)));
        err += uint(best * best);
        if (err >= bestSoFar)
            return err;
    }
    return err;
}

uvec2 packEac(int pixels[16], int baseCw, int mult, uint table)
{
    int base = (u.signedMode != 0u) ? (baseCw * 8) : (baseCw * 8 + 4);
    int m = mult > 0 ? mult * 8 : 1;
    int lo = (u.signedMode != 0u) ? -1023 : 0;
    int hi = (u.signedMode != 0u) ? 1023 : 2047;
    uint idx[16];
    for (int i = 0; i < 16; ++i)
    {
        int best = 0x7fffffff;
        uint bestJ = 0u;
        int px = pixels[i];
        for (uint j = 0u; j < 8u; ++j)
        {
            int e = abs(px - clampi(base + kMod[table][int(j)] * m, lo, hi));
            if (e < best) { best = e; bestJ = j; }
        }
        idx[i] = bestJ;
    }
    uint iBase = (u.signedMode != 0u) ? uint(baseCw & 255) : uint(baseCw);
    uvec2 outb;
    outb.x = iBase | (table << 8u) | (uint(mult) << 12u);
    outb.x |= (idx[0] << 21u) | (idx[1] << 18u) | ((idx[2] & 6u) << 15u);
    outb.x |= ((idx[2] & 1u) << 31u) | (idx[3] << 28u) | (idx[4] << 25u) | ((idx[5] & 4u) << 22u);
    outb.y = ((idx[5] & 3u) << 6u) | (idx[6] << 3u) | idx[7];
    outb.y |= (idx[8] << 13u) | (idx[9] << 10u) | ((idx[10] & 6u) << 7u);
    outb.y |= ((idx[10] & 1u) << 23u) | (idx[11] << 20u) | (idx[12] << 17u) | ((idx[13] & 4u) << 14u);
    outb.y |= ((idx[13] & 3u) << 30u) | (idx[14] << 27u) | (idx[15] << 24u);
    return outb;
}

void consider(int pixels[16], int baseCw, int mult, int table,
              inout uint bestErr, inout int bestBase, inout int bestMult, inout int bestTable)
{
    uint err = evalError(pixels, baseCw, mult, table, bestErr);
    if (err < bestErr)
    {
        bestErr = err;
        bestBase = baseCw;
        bestMult = mult;
        bestTable = table;
    }
}

void main()
{
    uint bx = gl_GlobalInvocationID.x;
    uint by = gl_GlobalInvocationID.y;
    if (bx >= u.blocksX)
        return;
    uint blocksY = (u.height + 3u) / 4u;
    if (by >= blocksY)
        return;

    ivec2 base = ivec2(int(bx) * 4, int(by) * 4);
    int pixels[16];
    for (int i = 0; i < 16; ++i)
        pixels[i] = loadPixel(base, i);

    int baseLo = (u.signedMode != 0u) ? -128 : 0;
    int baseHi = (u.signedMode != 0u) ? 127 : 255;

    int vmin = pixels[0];
    int vmax = pixels[0];
    for (int i = 1; i < 16; ++i)
    {
        vmin = min(vmin, pixels[i]);
        vmax = max(vmax, pixels[i]);
    }

    int bestBase;
    int bestMult;
    int bestTable;

    if (vmin == vmax)
    {
        bestBase = (u.signedMode != 0u)
            ? clampi((vmin + (vmin < 0 ? -4 : 4)) / 8, baseLo, baseHi)
            : clampi((vmin - 4) / 8, baseLo, baseHi);
        blocks[by * u.blocksX + bx] = packEac(pixels, bestBase, 1, 13u);
        return;
    }

    int range = vmax - vmin;
    uint bestErr = 0xffffffffu;
    bestBase = 0;
    bestMult = 1;
    bestTable = 0;

    // Seed: one (base,mult) per table, then small neighborhood.
    const int kBaseRad = 1;
    const int kMulRad = 1;
    for (int table = 0; table < 16; ++table)
    {
        int tMin = kTabMin[table];
        int tMax = kTabMax[table];
        int span = tMax - tMin;
        int mult0 = clampi((range + span * 4) / (span * 8), 0, 15);
        if (mult0 == 0 && range > span)
            mult0 = 1;
        int mPix = mult0 > 0 ? mult0 * 8 : 1;
        int basePix = vmin - tMin * mPix;
        int basePixC = (vmin + vmax) / 2 - ((tMin + tMax) * mPix) / 2;
        basePix = (basePix + basePixC) / 2;
        int base0 = (u.signedMode != 0u)
            ? clampi((basePix + (basePix < 0 ? -4 : 4)) / 8, baseLo, baseHi)
            : clampi((basePix - 4) / 8, baseLo, baseHi);

        int bMin = clampi(base0 - kBaseRad, baseLo, baseHi);
        int bMax = clampi(base0 + kBaseRad, baseLo, baseHi);
        int mMin = clampi(mult0 - kMulRad, 0, 15);
        int mMax = clampi(mult0 + kMulRad, 0, 15);
        for (int baseCw = bMin; baseCw <= bMax; ++baseCw)
            for (int mult = mMin; mult <= mMax; ++mult)
                consider(pixels, baseCw, mult, table, bestErr, bestBase, bestMult, bestTable);
        if (bestErr == 0u)
            break;
    }

    // Refine winner table more tightly; also probe neighbors ±1 table.
    if (bestErr > 0u)
    {
        int bMin = clampi(bestBase - 4, baseLo, baseHi);
        int bMax = clampi(bestBase + 4, baseLo, baseHi);
        int mMin = clampi(bestMult - 2, 0, 15);
        int mMax = clampi(bestMult + 2, 0, 15);
        int t0 = max(bestTable - 1, 0);
        int t1 = min(bestTable + 1, 15);
        for (int table = t0; table <= t1; ++table)
            for (int baseCw = bMin; baseCw <= bMax; ++baseCw)
                for (int mult = mMin; mult <= mMax; ++mult)
                    consider(pixels, baseCw, mult, table, bestErr, bestBase, bestMult, bestTable);
    }

    blocks[by * u.blocksX + bx] = packEac(pixels, bestBase, bestMult, uint(bestTable));
}
)GLSL"
