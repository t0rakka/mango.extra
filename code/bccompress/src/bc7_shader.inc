R"GLSL(
#version 450
/*
    BC7 mode-6 compute encoder.

    Algorithm adapted from ArmorPaint gpu_bc7.shader (zlib), itself a port of
    richgel999/bc7enc mode-6 (MIT / public domain). See info/LICENSE-BC7.md.

    One thread per 4x4 block. RGBA8 UNORM source → 16-byte BC7 blocks.
*/
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(binding = 0) uniform sampler2D uSrc;
layout(std430, binding = 1) writeonly buffer Blocks {
    uvec4 blocks[];
};

layout(push_constant) uniform Push {
    uint width;
    uint height;
    uint blocksX;
    uint _pad;
} u;

// Pixel i as 0..255 float4 (ArmorPaint/bc7enc convention).
vec4 loadPixel(ivec2 base, int i)
{
    int x = i & 3;
    int y = i >> 2;
    ivec2 p = clamp(base + ivec2(x, y), ivec2(0),
                    ivec2(int(u.width) - 1, int(u.height) - 1));
    return texelFetch(uSrc, p, 0) * 255.0;
}

// 7-bit endpoint with p-bit → reconstructed 8-bit value (ep << 1 | p).
int quantize(float x, int p)
{
    int v = int((x * 255.0 - float(p)) / 2.0 + 0.5) * 2 + p;
    v = max(v, p);
    v = min(v, 254 + p);
    return v;
}

float quantizeError(vec4 x, int p, bool hasAlpha)
{
    float d = float(quantize(x.x, p)) - x.x * 255.0;
    float err = d * d;
    d = float(quantize(x.y, p)) - x.y * 255.0;
    err += d * d;
    d = float(quantize(x.z, p)) - x.z * 255.0;
    err += d * d;
    if (hasAlpha)
    {
        d = float(quantize(x.w, p)) - x.w * 255.0;
        err += d * d;
    }
    return err;
}

int bestPbit(vec4 x, bool hasAlpha)
{
    return quantizeError(x, 1, hasAlpha) < quantizeError(x, 0, hasAlpha) ? 1 : 0;
}

int interpolate(int a, int b, int j)
{
    int w = (j * 64 + 7) / 15;
    return (a * (64 - w) + b * w + 32) >> 6;
}

uint selector(uint lo, uint hi, int i)
{
    if (i < 8)
        return (lo >> uint(i * 4)) & 15u;
    return (hi >> uint((i - 8) * 4)) & 15u;
}

uint bitsInWord(uint val, int ofs, int word)
{
    int shift = ofs - word * 32;
    if (shift >= 0 && shift < 32)
        return val << uint(shift);
    if (shift < 0 && shift > -32)
        return val >> uint(-shift);
    return 0u;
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

    bool hasAlpha = false;
    vec4 meanSum = vec4(0.0);
    vec4 pix[16];
    for (int i = 0; i < 16; ++i)
    {
        pix[i] = loadPixel(base, i);
        if (pix[i].w < 255.0)
            hasAlpha = true;
        meanSum += pix[i];
    }

    vec4 meanScaled = meanSum * 0.0625; // /16
    vec4 meanColor = clamp(meanSum * (1.0 / (16.0 * 255.0)), vec4(0.0), vec4(1.0));

    vec4 axis = vec4(0.0);
    if (hasAlpha)
    {
        for (int i = 0; i < 16; ++i)
        {
            vec4 color = pix[i] - meanScaled;
            vec4 n = (i == 0) ? color : axis;
            float s = dot(n, n);
            if (s != 0.0)
                n *= inversesqrt(s);
            axis.x += dot(color * color.x, n);
            axis.y += dot(color * color.y, n);
            axis.z += dot(color * color.z, n);
            axis.w += dot(color * color.w, n);
        }
        float s = dot(axis, axis);
        if (s != 0.0)
            axis *= inversesqrt(s);
    }
    else
    {
        float cov0 = 0.0, cov1 = 0.0, cov2 = 0.0, cov3 = 0.0, cov4 = 0.0, cov5 = 0.0;
        for (int i = 0; i < 16; ++i)
        {
            float r = pix[i].x - meanScaled.x;
            float g = pix[i].y - meanScaled.y;
            float b = pix[i].z - meanScaled.z;
            cov0 += r * r;
            cov1 += r * g;
            cov2 += r * b;
            cov3 += g * g;
            cov4 += g * b;
            cov5 += b * b;
        }

        float vfr = 0.9, vfg = 1.0, vfb = 0.7;
        for (int iter = 0; iter < 3; ++iter)
        {
            float r = vfr * cov0 + vfg * cov1 + vfb * cov2;
            float g = vfr * cov1 + vfg * cov3 + vfb * cov4;
            float b = vfr * cov2 + vfg * cov4 + vfb * cov5;
            float m = max(max(abs(r), abs(g)), abs(b));
            if (m > 1e-10)
            {
                m = 1.0 / m;
                r *= m;
                g *= m;
                b *= m;
            }
            vfr = r;
            vfg = g;
            vfb = b;
        }

        float len = vfr * vfr + vfg * vfg + vfb * vfb;
        if (len >= 1e-10)
        {
            len = inversesqrt(len);
            axis = vec4(vfr * len, vfg * len, vfb * len, 0.0);
        }
    }

    if (dot(axis, axis) < 0.5)
    {
        axis = vec4(0.213, 0.715, 0.072, 0.0);
        if (hasAlpha)
            axis.w = 0.715;
        axis *= inversesqrt(dot(axis, axis));
    }

    float lo = 1e9;
    float hi = -1e9;
    for (int i = 0; i < 16; ++i)
    {
        vec4 q = pix[i] - meanScaled;
        float d = dot(q.xyz, axis.xyz);
        if (hasAlpha)
            d += q.w * axis.w;
        lo = min(lo, d);
        hi = max(hi, d);
    }
    lo *= (1.0 / 255.0);
    hi *= (1.0 / 255.0);

    vec4 minColor = clamp(meanColor + axis * lo, vec4(0.0), vec4(1.0));
    vec4 maxColor = clamp(meanColor + axis * hi, vec4(0.0), vec4(1.0));
    if (dot(minColor, vec4(1.0)) > dot(maxColor, vec4(1.0)))
    {
        vec4 t = minColor;
        minColor = maxColor;
        maxColor = t;
    }

    int pbit0 = bestPbit(minColor, hasAlpha);
    int pbit1 = bestPbit(maxColor, hasAlpha);
    int loR = quantize(minColor.x, pbit0);
    int loG = quantize(minColor.y, pbit0);
    int loB = quantize(minColor.z, pbit0);
    int loA = quantize(minColor.w, pbit0);
    int hiR = quantize(maxColor.x, pbit1);
    int hiG = quantize(maxColor.y, pbit1);
    int hiB = quantize(maxColor.z, pbit1);
    int hiA = quantize(maxColor.w, pbit1);

    uint selLo = 0u;
    uint selHi = 0u;
    for (int i = 0; i < 16; ++i)
    {
        int px = int(pix[i].x + 0.5);
        int py = int(pix[i].y + 0.5);
        int pz = int(pix[i].z + 0.5);
        int pa = int(pix[i].w + 0.5);
        int pixLum = px * 109 + py * 366 + pz * 37;
        float pixL = float(pixLum);
        float pixCr = float(px * 512 - pixLum);
        float pixCb = float(pz * 512 - pixLum);
        float pixA = float(pa);

        float bestErr = 1e30;
        int bestSel = 0;
        for (int j = 0; j < 16; ++j)
        {
            int r = interpolate(loR, hiR, j);
            int g = interpolate(loG, hiG, j);
            int b = interpolate(loB, hiB, j);
            int lum = r * 109 + g * 366 + b * 37;
            float dr = (float(lum) - pixL) * 0.00390625;
            float dg = (float(r * 512 - lum) - pixCr) * 0.00390625;
            float db = (float(b * 512 - lum) - pixCb) * 0.00390625;
            float err = 512.0 * (dr * dr) + 103.0 * (dg * dg) + 18.0 * (db * db);
            if (hasAlpha)
            {
                float da = float(interpolate(loA, hiA, j)) - pixA;
                err += 128.0 * (da * da);
            }
            if (err < bestErr)
            {
                bestErr = err;
                bestSel = j;
            }
        }
        if (i < 8)
            selLo |= uint(bestSel) << uint(i * 4);
        else
            selHi |= uint(bestSel) << uint((i - 8) * 4);
    }

    int eLoR = loR >> 1, eLoG = loG >> 1, eLoB = loB >> 1, eLoA = loA >> 1;
    int eHiR = hiR >> 1, eHiG = hiG >> 1, eHiB = hiB >> 1, eHiA = hiA >> 1;
    if ((selLo & 8u) != 0u)
    {
        uint allOnes = 0xffffffffu;
        selLo ^= allOnes;
        selHi ^= allOnes;
        eLoR = hiR >> 1; eLoG = hiG >> 1; eLoB = hiB >> 1; eLoA = hiA >> 1;
        eHiR = loR >> 1; eHiG = loG >> 1; eHiB = loB >> 1; eHiA = loA >> 1;
        int t = pbit0; pbit0 = pbit1; pbit1 = t;
    }

    // Mode 6: mode=64 at bit0, endpoints, pbits, indices
    uvec4 block = uvec4(0u);
    for (int w = 0; w < 4; ++w)
    {
        uint word = bitsInWord(64u, 0, w);
        word |= bitsInWord(uint(eLoR), 7, w);
        word |= bitsInWord(uint(eHiR), 14, w);
        word |= bitsInWord(uint(eLoG), 21, w);
        word |= bitsInWord(uint(eHiG), 28, w);
        word |= bitsInWord(uint(eLoB), 35, w);
        word |= bitsInWord(uint(eHiB), 42, w);
        word |= bitsInWord(uint(eLoA), 49, w);
        word |= bitsInWord(uint(eHiA), 56, w);
        word |= bitsInWord(uint(pbit0), 63, w);
        word |= bitsInWord(uint(pbit1), 64, w);
        word |= bitsInWord(selLo & 7u, 65, w);
        for (int i = 1; i < 16; ++i)
            word |= bitsInWord(selector(selLo, selHi, i), 68 + (i - 1) * 4, w);
        block[w] = word;
    }

    blocks[by * u.blocksX + bx] = block;
}

)GLSL"