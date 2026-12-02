R"GLSL(
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(binding = 0) uniform sampler2D uSrc;
layout(std430, binding = 1) writeonly restrict buffer Blocks { uvec4 blocks[]; };
layout(push_constant) uniform Push {
    uint width;
    uint height;
    uint blocksX;
    uint _pad;
} pc;

// Adapted from Knarkowicz GPURealTimeBC6H (dual PD/MIT) — unsigned mode 11.
const float HALF_MAX = 65504.0;

uint f32tof16(float v) {
    return packHalf2x16(vec2(v, 0.0)) & 0xFFFFu;
}
float f16tof32(uint h) {
    return unpackHalf2x16(h & 0xFFFFu).x;
}
vec3 f32tof16(vec3 v) {
    return vec3(float(f32tof16(v.x)), float(f32tof16(v.y)), float(f32tof16(v.z)));
}
vec3 f16tof32(uvec3 v) {
    return vec3(f16tof32(v.x), f16tof32(v.y), f16tof32(v.z));
}
vec3 f16tof32(vec3 v) {
    return vec3(f16tof32(uint(v.x)), f16tof32(uint(v.y)), f16tof32(uint(v.z)));
}


float CalcMSLE(vec3 a, vec3 b)
{
 vec3 delta = log2((b + 1.0f) / (a + 1.0f));
 vec3 deltaSq = delta * delta;


 vec3 luminanceWeights = vec3(0.299f, 0.587f, 0.114f);
 deltaSq *= luminanceWeights;


 return deltaSq.x + deltaSq.y + deltaSq.z;
}





vec3 Quantize7(vec3 x)
{
 return (f32tof16(x) * 128.0f) / (0x7bff + 1.0f);
}

vec3 Quantize9(vec3 x)
{
 return (f32tof16(x) * 512.0f) / (0x7bff + 1.0f);
}

vec3 Quantize10(vec3 x)
{
 return (f32tof16(x) * 1024.0f) / (0x7bff + 1.0f);
}

vec3 Unquantize7(vec3 x)
{
 return (x * 65536.0f + 0x8000) / 128.0f;
}

vec3 Unquantize9(vec3 x)
{
 return (x * 65536.0f + 0x8000) / 512.0f;
}

vec3 Unquantize10(vec3 x)
{
 return (x * 65536.0f + 0x8000) / 1024.0f;
}

vec3 FinishUnquantize(vec3 endpoint0Unq, vec3 endpoint1Unq, float weight)
{
 vec3 comp = (endpoint0Unq * (64.0f - weight) + endpoint1Unq * weight + 32.0f) * (31.0f / 4096.0f);
 return f16tof32(uvec3(uint(comp.x), uint(comp.y), uint(comp.z)));
}

void Swap(inout vec3 a, inout vec3 b)
{
 vec3 tmp = a;
 a = b;
 b = tmp;
}

void Swap(inout float a, inout float b)
{
 float tmp = a;
 a = b;
 b = tmp;
}

uint ComputeIndex3(float texelPos, float endPoint0Pos, float endPoint1Pos)
{
 float r = (texelPos - endPoint0Pos) / (endPoint1Pos - endPoint0Pos);
 return uint(clamp(r * 6.98182f + 0.00909f + 0.5f, 0.0f, 7.0f));
}

uint ComputeIndex4(float texelPos, float endPoint0Pos, float endPoint1Pos)
{
 float r = (texelPos - endPoint0Pos) / (endPoint1Pos - endPoint0Pos);
 return uint(clamp(r * 14.93333f + 0.03333f + 0.5f, 0.0f, 15.0f));
}



// Refine endpoints by insetting bounding box in log2 RGB space
void InsetColorBBoxP1(vec3 texels[16], inout vec3 blockMin, inout vec3 blockMax)
{
 vec3 refinedBlockMin = blockMax;
 vec3 refinedBlockMax = blockMin;

 for (uint i = 0; i < 16; ++i)
 {
 refinedBlockMin = min(refinedBlockMin, texels[i] == blockMin ? refinedBlockMin : texels[i]);
 refinedBlockMax = max(refinedBlockMax, texels[i] == blockMax ? refinedBlockMax : texels[i]);
 }

 vec3 logRefinedBlockMax = log2(refinedBlockMax + 1.0f);
 vec3 logRefinedBlockMin = log2(refinedBlockMin + 1.0f);

 vec3 logBlockMax = log2(blockMax + 1.0f);
 vec3 logBlockMin = log2(blockMin + 1.0f);
 vec3 logBlockMaxExt = (logBlockMax - logBlockMin) * (1.0f / 32.0f);

 logBlockMin += min(logRefinedBlockMin - logBlockMin, logBlockMaxExt);
 logBlockMax -= min(logBlockMax - logRefinedBlockMax, logBlockMaxExt);

 blockMin = exp2(logBlockMin) - 1.0f;
 blockMax = exp2(logBlockMax) - 1.0f;
}

// Refine endpoints by insetting bounding box in log2 RGB space


// Least squares optimization to find best endpoints for the selected block indices
void OptimizeEndpointsP1(vec3 texels[16], inout vec3 blockMin, inout vec3 blockMax, in vec3 blockMinNonInset, in vec3 blockMaxNonInset)
{
 vec3 blockDir = blockMax - blockMin;
 blockDir = blockDir / (blockDir.x + blockDir.y + blockDir.z);

 float endPoint0Pos = float(f32tof16(dot(blockMin, blockDir)));
 float endPoint1Pos = float(f32tof16(dot(blockMax, blockDir)));

 vec3 alphaTexelSum = vec3(0.0);
 vec3 betaTexelSum = vec3(0.0);
 float alphaBetaSum = 0.0f;
 float alphaSqSum = 0.0f;
 float betaSqSum = 0.0f;

 for (int i = 0; i < 16; i++)
 {
 float texelPos = float(f32tof16(dot(texels[i], blockDir)));
 uint texelIndex = ComputeIndex4(texelPos, endPoint0Pos, endPoint1Pos);

 float beta = clamp(float(texelIndex) / 15.0f, 0.0, 1.0);
 float alpha = 1.0f - beta;

 vec3 texelF16 = f32tof16(texels[i].xyz);
 alphaTexelSum += alpha * texelF16;
 betaTexelSum += beta * texelF16;

 alphaBetaSum += alpha * beta;

 alphaSqSum += alpha * alpha;
 betaSqSum += beta * beta;
 }

 float det = alphaSqSum * betaSqSum - alphaBetaSum * alphaBetaSum;

 if (abs(det) > 0.00001f)
 {
 float detRcp = (1.0/(det));
 blockMin = clamp(f16tof32(clamp(detRcp * (alphaTexelSum * betaSqSum - betaTexelSum * alphaBetaSum), 0.0f, HALF_MAX)), blockMinNonInset, blockMaxNonInset);
 blockMax = clamp(f16tof32(clamp(detRcp * (betaTexelSum * alphaSqSum - alphaTexelSum * alphaBetaSum), 0.0f, HALF_MAX)), blockMinNonInset, blockMaxNonInset);
 }
}

// Least squares optimization to find best endpoints for the selected block indices


void EncodeP1(inout uvec4 block, inout float blockMSLE, vec3 texels[16])
{
 // compute endpoints (min/max RGB bbox)
 vec3 blockMin = texels[0];
 vec3 blockMax = texels[0];
 for (uint i = 1; i < 16; ++i)
 {
 blockMin = min(blockMin, texels[i]);
 blockMax = max(blockMax, texels[i]);
 }

 vec3 blockMinNonInset = blockMin;
 vec3 blockMaxNonInset = blockMax;

 InsetColorBBoxP1(texels, blockMin, blockMax);



 OptimizeEndpointsP1(texels, blockMin, blockMax, blockMinNonInset, blockMaxNonInset);


 vec3 blockDir = blockMax - blockMin;
 blockDir = blockDir / (blockDir.x + blockDir.y + blockDir.z);

 vec3 endpoint0 = Quantize10(blockMin);
 vec3 endpoint1 = Quantize10(blockMax);
 float endPoint0Pos = float(f32tof16(dot(blockMin, blockDir)));
 float endPoint1Pos = float(f32tof16(dot(blockMax, blockDir)));

 // check if endpoint swap is required
 float fixupTexelPos = float(f32tof16(dot(texels[0], blockDir)));
 uint fixupIndex = ComputeIndex4(fixupTexelPos, endPoint0Pos, endPoint1Pos);
 if (fixupIndex > 7)
 {
 Swap(endPoint0Pos, endPoint1Pos);
 Swap(endpoint0, endpoint1);
 }

 // compute indices
 uint indices[16]; for (uint _zi = 0u; _zi < 16u; ++_zi) indices[_zi] = 0u;
 for (uint i = 0; i < 16; ++i)
 {
 float texelPos = float(f32tof16(dot(texels[i], blockDir)));
 indices[i] = ComputeIndex4(texelPos, endPoint0Pos, endPoint1Pos);
 }

 // compute compression error (MSLE)
 vec3 endpoint0Unq = Unquantize10(endpoint0);
 vec3 endpoint1Unq = Unquantize10(endpoint1);
 float msle = 0.0f;
 for (uint i = 0; i < 16; ++i)
 {
 float weight = floor((indices[i] * 64.0f) / 15.0f + 0.5f);
 vec3 texelUnc = FinishUnquantize(endpoint0Unq, endpoint1Unq, weight);

 msle += CalcMSLE(texels[i], texelUnc);
 }

 // encode block for mode 11
 blockMSLE = msle;
 block.x = 0x03;

 // endpoints
 block.x |= uint(endpoint0.x) << 5;
 block.x |= uint(endpoint0.y) << 15;
 block.x |= uint(endpoint0.z) << 25;
 block.y |= uint(endpoint0.z) >> 7;
 block.y |= uint(endpoint1.x) << 3;
 block.y |= uint(endpoint1.y) << 13;
 block.y |= uint(endpoint1.z) << 23;
 block.z |= uint(endpoint1.z) >> 9;

 // indices
 block.z |= indices[0] << 1;
 block.z |= indices[1] << 4;
 block.z |= indices[2] << 8;
 block.z |= indices[3] << 12;
 block.z |= indices[4] << 16;
 block.z |= indices[5] << 20;
 block.z |= indices[6] << 24;
 block.z |= indices[7] << 28;
 block.w |= indices[8] << 0;
 block.w |= indices[9] << 4;
 block.w |= indices[10] << 8;
 block.w |= indices[11] << 12;
 block.w |= indices[12] << 16;
 block.w |= indices[13] << 20;
 block.w |= indices[14] << 24;
 block.w |= indices[15] << 28;
}



void main()
{
    uvec2 blockCoord = gl_GlobalInvocationID.xy;
    if (blockCoord.x >= pc.blocksX) return;
    uint blocksY = (pc.height + 3u) / 4u;
    if (blockCoord.y >= blocksY) return;

    vec3 texels[16];
    ivec2 base = ivec2(blockCoord) * 4;
    for (uint i = 0u; i < 16u; ++i)
    {
        ivec2 p = base + ivec2(int(i & 3u), int(i >> 2u));
        p = clamp(p, ivec2(0), ivec2(int(pc.width) - 1, int(pc.height) - 1));
        vec3 s = texelFetch(uSrc, p, 0).rgb;
        texels[i] = max(s, vec3(0.0));
    }

    uvec4 block = uvec4(0u);
    float blockMSLE = 0.0;
    EncodeP1(block, blockMSLE, texels);

    uint blockIndex = blockCoord.y * pc.blocksX + blockCoord.x;
    blocks[blockIndex] = block;
}

)GLSL"