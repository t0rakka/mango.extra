#include "astc_niepp2_compute.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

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

    static const char* kAstcSource =
R"GLSL(
#version 450
/*
    ASTC 4x4 LDR RGB compute — niepp2 path.
    niepp packaging (MIT) + dual-plane / LS refine (astcenc-style).
    Default: classic QUANT_12 floor + dual QUANT_2/3/5 search.
    Optional: ASTC_NIEPP2_DEFINES=TUNE_FULL_1P for 1-plane mode search;
              TUNE_NO_DUAL / TUNE_DUAL_GATE=N for ablation.
    See info/LICENSE-ASTC.md.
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

#define DIM 4
#define BLOCK_SIZE 16
#define BLOCK_BYTES 16
#define X_GRIDS 4
#define Y_GRIDS 4
#define SMALL_VALUE 0.00001
#define CEM_LDR_RGB_DIRECT 8
#define CEM_LDR_RGBA_DIRECT 12
#define HAS_ALPHA 0
#define IS_NORMALMAP 0
#define BLOCK_6X6 0
#define QUANT_2 0
#define QUANT_3 1
#define QUANT_4 2
#define QUANT_5 3
#define QUANT_6 4
#define QUANT_8 5
#define QUANT_10 6
#define QUANT_12 7
#define QUANT_16 8
#define QUANT_20 9
#define QUANT_24 10
#define QUANT_32 11
#define QUANT_40 12
#define QUANT_48 13
#define QUANT_64 14
#define QUANT_80 15
#define QUANT_96 16
#define QUANT_128 17
#define QUANT_160 18
#define QUANT_192 19
#define QUANT_256 20
#define QUANT_MAX 21
#define WEIGHT_QUANTIZE_NUM 32


// from [ARM:astc-encoder] quantization_and_transfer_table quant_and_xfer_tables
#define WEIGHT_QUANTIZE_NUM 32
const int scramble_table[12 * WEIGHT_QUANTIZE_NUM] = {
	// quantization method 0, range 0..1
	//{
		0, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 1, range 0..2
	//{
		0, 1, 2,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 2, range 0..3
	//{
		0, 1, 2, 3,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 3, range 0..4
	//{
		0, 1, 2, 3, 4,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 4, range 0..5
	//{
		0, 2, 4, 5, 3, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 5, range 0..7
	//{
		0, 1, 2, 3, 4, 5, 6, 7,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 6, range 0..9
	//{
		0, 2, 4, 6, 8, 9, 7, 5, 3, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 7, range 0..11
	//{
		0, 4, 8, 2, 6, 10, 11, 7, 3, 9, 5, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 8, range 0..15
	//{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 9, range 0..19
	//{
		0, 4, 8, 12, 16, 2, 6, 10, 14, 18, 19, 15, 11, 7, 3, 17, 13, 9, 5, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 10, range 0..23
	//{
		0, 8, 16, 2, 10, 18, 4, 12, 20, 6, 14, 22, 23, 15, 7, 21, 13, 5, 19,
		11, 3, 17, 9, 1, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 11, range 0..31
	//{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
		20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
	//}

};


 /**
  * Table that describes the number of trits or quints along with bits required
  * for storing each range.
  */
const int bits_trits_quints_table[QUANT_MAX * 3] =
{
	1, 0, 0,  // RANGE_2
	0, 1, 0,  // RANGE_3
	2, 0, 0,  // RANGE_4
	0, 0, 1,  // RANGE_5
	1, 1, 0,  // RANGE_6
	3, 0, 0,  // RANGE_8
	1, 0, 1,  // RANGE_10
	2, 1, 0,  // RANGE_12
	4, 0, 0,  // RANGE_16
	2, 0, 1,  // RANGE_20
	3, 1, 0,  // RANGE_24
	5, 0, 0,  // RANGE_32
	3, 0, 1,  // RANGE_40
	4, 1, 0,  // RANGE_48
	6, 0, 0,  // RANGE_64
	4, 0, 1,  // RANGE_80
	5, 1, 0,  // RANGE_96
	7, 0, 0,  // RANGE_128
	5, 0, 1,  // RANGE_160
	6, 1, 0,  // RANGE_192
	8, 0, 0   // RANGE_256
};

const int integer_from_trits[243] =
{
	0,1,2,    4,5,6,    8,9,10, 
	16,17,18, 20,21,22, 24,25,26,
	3,7,15,   19,23,27, 12,13,14, 
	32,33,34, 36,37,38, 40,41,42,
	48,49,50, 52,53,54, 56,57,58,
	35,39,47, 51,55,59, 44,45,46, 
	64,65,66, 68,69,70, 72,73,74,
	80,81,82, 84,85,86, 88,89,90,
	67,71,79, 83,87,91, 76,77,78,

	128,129,130, 132,133,134, 136,137,138,
	144,145,146, 148,149,150, 152,153,154,
	131,135,143, 147,151,155, 140,141,142,
	160,161,162, 164,165,166, 168,169,170,
	176,177,178, 180,181,182, 184,185,186,
	163,167,175, 179,183,187, 172,173,174,
	192,193,194, 196,197,198, 200,201,202,
	208,209,210, 212,213,214, 216,217,218,
	195,199,207, 211,215,219, 204,205,206,

	96,97,98, 	 100,101,102, 104,105,106,
	112,113,114, 116,117,118, 120,121,122,
	99,103,111,  115,119,123, 108,109,110, 
	224,225,226, 228,229,230, 232,233,234,
	240,241,242, 244,245,246, 248,249,250,
	227,231,239, 243,247,251, 236,237,238,
	28,29,30, 	 60,61,62, 	  92,93,94, 
	156,157,158, 188,189,190, 220,221,222,
	31,63,127, 	 159,191,255, 252,253,254,

};

const int integer_from_quints[125] =
{
	0,1,2,3,4, 			8,9,10,11,12, 			16,17,18,19,20,			24,25,26,27,28, 		5,13,21,29,6,
	32,33,34,35,36, 	40,41,42,43,44, 		48,49,50,51,52, 		56,57,58,59,60, 		37,45,53,61,14,	
	64,65,66,67,68, 	72,73,74,75,76, 		80,81,82,83,84, 		88,89,90,91,92, 		69,77,85,93,22,
	96,97,98,99,100, 	104,105,106,107,108,	112,113,114,115,116,	120,121,122,123,124, 	101,109,117,125,30,	
	102,103,70,71,38, 	110,111,78,79,46, 		118,119,86,87,54, 		126,127,94,95,62, 		39,47,55,63,31
};


// Compute the number of bits required to store a number of items in a specific
// range using the bounded integer sequence encoding.
uint compute_ise_bitcount(uint items, int range)
{
	uint bits = bits_trits_quints_table[range * 3 + 0];
	uint trits = bits_trits_quints_table[range * 3 + 1];
	uint quints = bits_trits_quints_table[range * 3 + 2];

	if (trits != 0u)
	{
		return ((8 + 5 * bits) * items + 4) / 5;
	}

	if (quints != 0u)
	{
		return ((7 + 3 * bits) * items + 2) / 3;
	}

	return items * bits;
}


// 把number的低bitcount位写到bytes的bitoffset偏移处开始的位置
// number must be <= 255; bitcount must be <= 8
void orbits8_ptr(inout uvec4 outputs, inout uint bitoffset, uint number, uint bitcount)
{
	//bitcount = clamp(bitcount, 0, 8);
	//number &= (1u << bitcount) - 1u;
	uint newpos = bitoffset + bitcount;

	uint nidx = newpos >> 5;
	uint uidx = bitoffset >> 5;
	uint bit_idx = bitoffset & 31;

	uint bytes[4] = {outputs.x, outputs.y, outputs.z, outputs.w};
	bytes[uidx] |= (number << bit_idx);
	bytes[uidx + 1] |= (nidx > uidx) ? (number >> (32 - bit_idx)) : 0;

	outputs.x = bytes[0];
	outputs.y = bytes[1];
	outputs.z = bytes[2];
	outputs.w = bytes[3];

	bitoffset = newpos;

}

void put_bits(inout uvec4 b, uint pos, uint value, uint n)
{
	if (n == 0u) return;
	value &= (n >= 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
	uint w = pos >> 5;
	uint sft = pos & 31u;
	if (w < 4u) {
		if (w == 0u) b.x |= value << sft;
		else if (w == 1u) b.y |= value << sft;
		else if (w == 2u) b.z |= value << sft;
		else b.w |= value << sft;
	}
	if (sft != 0u && sft + n > 32u && w + 1u < 4u)
	{
		uint v = value >> (32u - sft);
		if (w + 1u == 1u) b.y |= v;
		else if (w + 1u == 2u) b.z |= v;
		else if (w + 1u == 3u) b.w |= v;
	}
}

void split_high_low(uint n, uint i, out int high, out uint low)
{
	uint low_mask = ((1u << i) - 1u);
	low = n & low_mask;
	high = int((n >> i) & 0xFFu);
}

/**
 * Reverse bits of a byte.
 */
uint reverse_byte(uint p)
{
	p = ((p & 0xFu) << 4) | ((p >> 4) & 0xFu);
	p = ((p & 0x33u) << 2) | ((p >> 2) & 0x33u);
	p = ((p & 0x55u) << 1) | ((p >> 1) & 0x55u);
	return p;
}

/**
 * Encode a group of 5 numbers using trits and bits.
 */
void encode_trits(uint bitcount,
	uint b0,
	uint b1,
	uint b2,
	uint b3,
	uint b4,
	inout uvec4 outputs, inout uint outpos)
{
	int t0, t1, t2, t3, t4;
	uint m0, m1, m2, m3, m4;

	split_high_low(b0, bitcount, t0, m0);
	split_high_low(b1, bitcount, t1, m1);
	split_high_low(b2, bitcount, t2, m2);
	split_high_low(b3, bitcount, t3, m3);
	split_high_low(b4, bitcount, t4, m4);

	uint packhigh = integer_from_trits[t4 * 81 + t3 * 27 + t2 * 9 + t1 * 3 + t0];

	orbits8_ptr(outputs, outpos, m0, bitcount);
	orbits8_ptr(outputs, outpos, packhigh & 3, 2);

	orbits8_ptr(outputs, outpos, m1, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 2) & 3, 2);

	orbits8_ptr(outputs, outpos, m2, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 4) & 1, 1);

	orbits8_ptr(outputs, outpos, m3, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 5) & 3, 2);

	orbits8_ptr(outputs, outpos, m4, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 7) & 1, 1);

}

/**
 * Encode a group of 3 numbers using quints and bits.
 */
void encode_quints(uint bitcount,
	uint b0,
	uint b1,
	uint b2,
	inout uvec4 outputs, inout uint outpos)
{
	int q0, q1, q2;
	uint m0, m1, m2;

	split_high_low(b0, bitcount, q0, m0);
	split_high_low(b1, bitcount, q1, m1);
	split_high_low(b2, bitcount, q2, m2);

	uint packhigh = integer_from_quints[q2 * 25 + q1 * 5 + q0];

	orbits8_ptr(outputs, outpos, m0, bitcount);	
	orbits8_ptr(outputs, outpos, packhigh & 7, 3);
	
	orbits8_ptr(outputs, outpos, m1, bitcount);	
	orbits8_ptr(outputs, outpos, (packhigh >> 3) & 3, 2);
	
	orbits8_ptr(outputs, outpos, m2, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 5) & 3, 2);

}

void bise_endpoints(uint numbers[8], int range, inout uvec4 outputs)
{
	uint bitpos = 0;
	uint bits = bits_trits_quints_table[range * 3 + 0];
	uint trits = bits_trits_quints_table[range * 3 + 1];
	uint quints = bits_trits_quints_table[range * 3 + 2];

#if HAS_ALPHA
	int count = 8;
#else
	int count = 6;
#endif

	if (trits == 1u)
	{
		encode_trits(bits, numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], outputs, bitpos);
		encode_trits(bits, numbers[5], numbers[6], numbers[7], 0u, 0u, outputs, bitpos);
		bitpos = ((8 + 5 * bits) * count + 4) / 5;
	}
	else if (quints == 1u)
	{
		encode_quints(bits, numbers[0], numbers[1], numbers[2], outputs, bitpos);
		encode_quints(bits, numbers[3], numbers[4], numbers[5], outputs, bitpos);
		encode_quints(bits, numbers[6], numbers[7], 0u, outputs, bitpos);
		bitpos = ((7 + 3 * bits) * count + 2) / 3;
	}
	else
	{
		for (int i = 0; i < count; ++i)
		{
			orbits8_ptr(outputs, bitpos, numbers[i], bits);
		}
	}

}

void bise_weights_n(uint numbers[32], int count, int range, inout uvec4 outputs)
{
	uint bitpos = 0;
	uint bits = bits_trits_quints_table[range * 3 + 0];
	uint trits = bits_trits_quints_table[range * 3 + 1];
	uint quints = bits_trits_quints_table[range * 3 + 2];

	if (trits == 1u)
	{
		for (int base = 0; base < count; base += 5)
		{
			encode_trits(bits,
				base + 0 < count ? numbers[base + 0] : 0u,
				base + 1 < count ? numbers[base + 1] : 0u,
				base + 2 < count ? numbers[base + 2] : 0u,
				base + 3 < count ? numbers[base + 3] : 0u,
				base + 4 < count ? numbers[base + 4] : 0u,
				outputs, bitpos);
		}
		bitpos = ((8 + 5 * bits) * uint(count) + 4) / 5;
	}
	else if (quints == 1u)
	{
		for (int base = 0; base < count; base += 3)
		{
			encode_quints(bits,
				base + 0 < count ? numbers[base + 0] : 0u,
				base + 1 < count ? numbers[base + 1] : 0u,
				base + 2 < count ? numbers[base + 2] : 0u,
				outputs, bitpos);
		}
		bitpos = ((7 + 3 * bits) * uint(count) + 2) / 3;
	}
	else
	{
		for (int i = 0; i < count; ++i)
			orbits8_ptr(outputs, bitpos, numbers[i], bits);
	}
}

void bise_weights(uint numbers[16], int range, inout uvec4 outputs)
{
	uint tmp[32];
	for (int i = 0; i < 16; ++i) tmp[i] = numbers[i];
	for (int i = 16; i < 32; ++i) tmp[i] = 0u;
	bise_weights_n(tmp, 16, range, outputs);
}




//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// calc the dominant axis
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
void swap(inout vec4 lhs, inout vec4 rhs)
{
	vec4 tmp = lhs;
	lhs = rhs;
	rhs = tmp;
}

vec4 eigen_vector(mat4 m)
{
	// calc the max eigen value by iteration
	vec4 v = vec4(0.26726, 0.80178, 0.53452, 0.0);
	for (int i = 0; i < 8; ++i)
	{
		v = (m * v);
		if (length(v) < SMALL_VALUE) {
			return v;
		}
		v = normalize(m * v);
	}
	return v;
}

void find_min_max(vec4 texels[BLOCK_SIZE], vec4 pt_mean, vec4 vec_k, out vec4 e0, out vec4 e1)
{
	float a = 1e31;
	float b = -1e31;
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		vec4 texel = texels[i] - pt_mean;
		float t = dot(texel, vec_k);
		a = min(a, t);
		b = max(b, t);
	}

	e0 = clamp(vec_k * a + pt_mean, 0.0, 255.0);
	e1 = clamp(vec_k * b + pt_mean, 0.0, 255.0);

	// if the direction-vector ends up pointing from light to dark, FLIP IT!
	// this will make the first endpoint the darkest one.
	vec4 e0u = round(e0);
	vec4 e1u = round(e1);
	if (e0u.x + e0u.y + e0u.z > e1u.x + e1u.y + e1u.z)
	{
		swap(e0, e1);
	}

#if !HAS_ALPHA
	e0.a = 255.0;
	e1.a = 255.0;
#endif

}

void principal_component_analysis(vec4 texels[BLOCK_SIZE], out vec4 e0, out vec4 e1)
{
	int i = 0;
	vec4 pt_mean = vec4(0.0);
	for (i = 0; i < BLOCK_SIZE; ++i)
	{
		pt_mean += texels[i];
	}
	pt_mean /= BLOCK_SIZE;

	mat4 cov = mat4(0.0);
	float s = 0;
	for (int k = 0; k < BLOCK_SIZE; ++k)
	{
		vec4 texel = texels[k] - pt_mean;
		for (i = 0; i < 4; ++i)
		{
			for (int j = 0; j < 4; ++j)
			{
				cov[i][j] += texel[i] * texel[j];
			}
		}
	}
	cov /= BLOCK_SIZE - 1;

	vec4 vec_k = eigen_vector(cov);

	find_min_max(texels, pt_mean, vec_k, e0, e1);

}

void max_accumulation_pixel_direction(vec4 texels[BLOCK_SIZE], out vec4 e0, out vec4 e1)
{
	int i = 0;
	vec4 pt_mean = vec4(0.0);
	for (i = 0; i < BLOCK_SIZE; ++i)
	{
		pt_mean += texels[i];
	}
	pt_mean /= BLOCK_SIZE;

	vec4 sum_r = vec4(0.0);
	vec4 sum_g = vec4(0.0);
	vec4 sum_b = vec4(0.0);
	vec4 sum_a = vec4(0.0);
	for (i = 0; i < BLOCK_SIZE; ++i)
	{
		vec4 dt = texels[i] - pt_mean;
		sum_r += (dt.x > 0) ? dt : vec4(0.0);
		sum_g += (dt.y > 0) ? dt : vec4(0.0);
		sum_b += (dt.z > 0) ? dt : vec4(0.0);
		sum_a += (dt.w > 0) ? dt : vec4(0.0);
	}

	float dot_r = dot(sum_r, sum_r);
	float dot_g = dot(sum_g, sum_g);
	float dot_b = dot(sum_b, sum_b);
	float dot_a = dot(sum_a, sum_a);

	float maxdot = dot_r;
	vec4 vec_k = sum_r;

	if (dot_g > maxdot)
	{
		vec_k = sum_g;
		maxdot = dot_g;
	}

	if (dot_b > maxdot)
	{
		vec_k = sum_b;
		maxdot = dot_b;
	}

#if HAS_ALPHA
	if (dot_a > maxdot)
	{
		vec_k = sum_a;
		maxdot = dot_a;
	}
#endif

	// safe normalize
	float lenk = length(vec_k);
	vec_k = (lenk < SMALL_VALUE) ? vec_k : normalize(vec_k);

	find_min_max(texels, pt_mean, vec_k, e0, e1);

}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// quantize & unquantize the endpoints
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// for QUANT_256 quantization
void encode_color(uint qm_index, vec4 e0, vec4 e1, out uint endpoint_quantized[8])
{
	uvec4 e0q = uvec4(round(e0));
	uvec4 e1q = uvec4(round(e1));
	endpoint_quantized[0] = e0q.r;
	endpoint_quantized[1] = e1q.r;
	endpoint_quantized[2] = e0q.g;
	endpoint_quantized[3] = e1q.g;
	endpoint_quantized[4] = e0q.b;
	endpoint_quantized[5] = e1q.b;
	endpoint_quantized[6] = e0q.a;
	endpoint_quantized[7] = e1q.a;
}

void decode_color(uint qm_index, uint endpoint_quantized[8], out vec4 e0, out vec4 e1)
{
	e0 = vec4(endpoint_quantized[0], endpoint_quantized[2], endpoint_quantized[4], endpoint_quantized[6]);
	e1 = vec4(endpoint_quantized[1], endpoint_quantized[3], endpoint_quantized[5], endpoint_quantized[7]);
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// calculate quantized weights
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
uint quantize_weight(uint weight_range, float weight)
{
	uint q = uint(round(weight * float(weight_range)));
	return clamp(q, 0, weight_range);
}

float unquantize_weight(uint weight_range, uint qw)
{
	float w = 1.0 * qw / weight_range;
	return clamp(w, 0.0, 1.0);
}

const uvec4 idx_grids[16] = {
	uvec4(0, 1, 6, 7),
	uvec4(1, 2, 7, 8),
	uvec4(3, 4, 9, 10),
	uvec4(4, 5, 10, 11),
	uvec4(6, 7, 12, 13),
	uvec4(7, 8, 13, 14),
	uvec4(9, 10, 15, 16),
	uvec4(10, 11, 16, 17),
	uvec4(18, 19, 24, 25),
	uvec4(19, 20, 25, 26),
	uvec4(21, 22, 27, 28),
	uvec4(22, 23, 28, 29),
	uvec4(24, 25, 30, 31),
	uvec4(25, 26, 31, 32),
	uvec4(27, 28, 33, 34),
	uvec4(28, 29, 34, 35),
};

const vec4 wt_grids[16] = {
	vec4(0.444, 0.222, 0.222, 0.111),
	vec4(0.222, 0.444, 0.111, 0.222),
	vec4(0.444, 0.222, 0.222, 0.111),
	vec4(0.222, 0.444, 0.111, 0.222),
	vec4(0.222, 0.111, 0.444, 0.222),
	vec4(0.111, 0.222, 0.222, 0.444),
	vec4(0.222, 0.111, 0.444, 0.222),
	vec4(0.111, 0.222, 0.222, 0.444),
	vec4(0.444, 0.222, 0.222, 0.111),
	vec4(0.222, 0.444, 0.111, 0.222),
	vec4(0.444, 0.222, 0.222, 0.111),
	vec4(0.222, 0.444, 0.111, 0.222),
	vec4(0.222, 0.111, 0.444, 0.222),
	vec4(0.111, 0.222, 0.222, 0.444),
	vec4(0.222, 0.111, 0.444, 0.222),
	vec4(0.111, 0.222, 0.222, 0.444),
};


vec4 sample_texel(vec4 texels[BLOCK_SIZE], uvec4 index, vec4 coff)
{
	vec4 sum = texels[index.x] * coff.x;
	sum += texels[index.y] * coff.y;
	sum += texels[index.z] * coff.z;
	sum += texels[index.w] * coff.w;
	return sum;
}

void calculate_normal_weights(vec4 texels[BLOCK_SIZE],
	vec4 ep0,
	vec4 ep1,
	out float projw[X_GRIDS * Y_GRIDS])
{
	int i = 0;
	vec4 vec_k = ep1 - ep0;
	if (length(vec_k) < SMALL_VALUE)
	{
		for (i = 0; i < X_GRIDS * Y_GRIDS; ++i)
		{
			projw[i] = 0;
		}
	}
	else
	{
		vec_k = normalize(vec_k);
		float minw = 1e31;
		float maxw = -1e31;
#if BLOCK_6X6

/* bilinear interpolation: GirdSize is 4，BlockSize is 6

	0     1     2     3     4     5
|-----|-----|-----|-----|-----|-----|
|--------|--------|--------|--------|
    0        1        2        3
*/
		for (i = 0; i < X_GRIDS * Y_GRIDS; ++i)
		{
			vec4 sum = sample_texel(texels, idx_grids[i], wt_grids[i]);
			float w = dot(vec_k, sum - ep0);
			minw = min(w, minw);
			maxw = max(w, maxw);
			projw[i] = w;
		}
#else
		// ensure "X_GRIDS * Y_GRIDS == BLOCK_SIZE"
		for (i = 0; i < BLOCK_SIZE; ++i)
		{
			vec4 texel = texels[i];
			float w = dot(vec_k, texel - ep0);
			minw = min(w, minw);
			maxw = max(w, maxw);
			projw[i] = w;
		}
#endif

		float invlen = maxw - minw;
		invlen = max(SMALL_VALUE, invlen);
		invlen = 1.0 / invlen;
		for (i = 0; i < X_GRIDS * Y_GRIDS; ++i)
		{
			projw[i] = (projw[i] - minw) * invlen;
		}
	}
}

void quantize_weights(float projw[X_GRIDS * Y_GRIDS],
	uint weight_range,
	out uint weights[X_GRIDS * Y_GRIDS])
{
	for (int i = 0; i < X_GRIDS * Y_GRIDS; ++i)
	{
		weights[i] = quantize_weight(weight_range, projw[i]);
	}
}

void calculate_quantized_weights(vec4 texels[BLOCK_SIZE],
	uint weight_range,
	vec4 ep0,
	vec4 ep1,
	out uint weights[X_GRIDS * Y_GRIDS])
{
	float projw[X_GRIDS * Y_GRIDS];
	calculate_normal_weights(texels, ep0, ep1, projw);
	quantize_weights(projw, weight_range, weights);
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// encode single partition
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// candidate blockmode uvec4(weights quantmethod, endpoints quantmethod, weights range, endpoints quantmethod index of table)

uvec4 assemble_block(uint blockmode, uint color_endpoint_mode, uvec4 ep_ise, uint epbits, uvec4 wt_ise, uint wbits, int ccs)
{
	uvec4 phy_blk = uvec4(0u);

	// Weight ISE from the top (byte-reversed). Do not touch phy.x — header lives there.
	phy_blk.w |= reverse_byte(wt_ise.x & 0xFFu) << 24;
	phy_blk.w |= reverse_byte((wt_ise.x >> 8) & 0xFFu) << 16;
	phy_blk.w |= reverse_byte((wt_ise.x >> 16) & 0xFFu) << 8;
	phy_blk.w |= reverse_byte((wt_ise.x >> 24) & 0xFFu);

	phy_blk.z |= reverse_byte(wt_ise.y & 0xFFu) << 24;
	phy_blk.z |= reverse_byte((wt_ise.y >> 8) & 0xFFu) << 16;
	phy_blk.z |= reverse_byte((wt_ise.y >> 16) & 0xFFu) << 8;
	phy_blk.z |= reverse_byte((wt_ise.y >> 24) & 0xFFu);

	phy_blk.y |= reverse_byte(wt_ise.z & 0xFFu) << 24;
	phy_blk.y |= reverse_byte((wt_ise.z >> 8) & 0xFFu) << 16;
	phy_blk.y |= reverse_byte((wt_ise.z >> 16) & 0xFFu) << 8;
	phy_blk.y |= reverse_byte((wt_ise.z >> 24) & 0xFFu);

	put_bits(phy_blk, 0u, blockmode, 11u);
	put_bits(phy_blk, 11u, 0u, 2u);
	put_bits(phy_blk, 13u, color_endpoint_mode & 0xFu, 4u);

	for (uint i = 0u; i < epbits; ++i)
	{
		uint word = i >> 5;
		uint src = (word == 0u) ? ep_ise.x : (word == 1u) ? ep_ise.y : ep_ise.z;
		if (((src >> (i & 31u)) & 1u) != 0u)
			put_bits(phy_blk, 17u + i, 1u, 1u);
	}

	if (ccs >= 0)
	{
		uint bitpos = 128u - wbits - 2u;
		put_bits(phy_blk, bitpos, uint(ccs), 2u);
	}
	return phy_blk;
}

uint assemble_blockmode(uint weight_quantmethod, bool dual)
{
/*
	the first row of "Table C.2.8 - 2D Block Mode Layout".
	------------------------------------------------------------------------
	10  9   8   7   6   5   4   3   2   1   0   Width Height Notes
	------------------------------------------------------------------------
	D   H     B       A     R0  0   0   R2  R1  B + 4   A + 2
*/
	uint a = (Y_GRIDS - 2) & 0x3;
	uint b = (X_GRIDS - 4) & 0x3;
	uint d = dual ? 1u : 0u;
	uint h = (weight_quantmethod < 6u) ? 0u : 1u;
	uint r = (weight_quantmethod % 6u) + 2u;

	uint blockmode = (r >> 1) & 0x3u;
	blockmode |= (r & 0x1u) << 4;
	blockmode |= (a & 0x3u) << 5;
	blockmode |= (b & 0x3u) << 7;
	blockmode |= h << 9;
	blockmode |= d << 10;
	return blockmode;
}

uvec4 endpoint_ise(uint colorquant_index, vec4 ep0, vec4 ep1, uint endpoint_quantmethod)
{
	// encode endpoints
	uint ep_quantized[8];
	encode_color(colorquant_index, ep0, ep1, ep_quantized);
#if !HAS_ALPHA
	ep_quantized[6] = 0;
	ep_quantized[7] = 0;
#endif

	// endpoints quantized ise encode
	uvec4 ep_ise = uvec4(0u);
	bise_endpoints(ep_quantized, int(endpoint_quantmethod), ep_ise);
	return ep_ise;
}

uvec4 weight_ise(vec4 texels[BLOCK_SIZE], uint weight_range, vec4 ep0, vec4 ep1, uint  weight_quantmethod)
{
	int i = 0;
	// encode weights
	uint wt_quantized[X_GRIDS * Y_GRIDS];
	calculate_quantized_weights(texels, weight_range, ep0, ep1, wt_quantized);

	for (i = 0; i < X_GRIDS * Y_GRIDS; ++i)
	{
		int w = int(weight_quantmethod) * WEIGHT_QUANTIZE_NUM + int(wt_quantized[i]);
		wt_quantized[i] = uint(scramble_table[w]);
	}

	// weights quantized ise encode
	uvec4 wt_ise = uvec4(0u);
	bise_weights(wt_quantized, int(weight_quantmethod), wt_ise);
	return wt_ise;
}

// ISE bit-count helpers. QUANT_2..QUANT_12 fit with QUANT_256 RGB endpoints on 4x4 1p.
const uint WQ_LEVELS[12] = uint[12](2u, 3u, 4u, 5u, 6u, 8u, 10u, 12u, 16u, 20u, 24u, 32u);
const uint ISE_SCALE[12] = uint[12](1u, 8u, 2u, 7u, 13u, 3u, 10u, 18u, 4u, 13u, 23u, 5u);
const uint ISE_DIV[12]   = uint[12](1u, 5u, 1u, 3u, 5u, 1u, 3u, 5u, 1u, 3u, 5u, 1u);


// ARM astcenc weight unquant (0..64), packed 4 levels/word. Used so refine matches decode.
const uint WUNQ[96] = uint[96](
    0x00004000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00402000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x402b1500u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x30201000u, 0x00000040u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x27190c00u, 0x00004034u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x1b120900u, 0x40372e25u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x150e0700u, 0x322b241cu, 0x00004039u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x110b0500u, 0x29241c17u, 0x403b352fu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x0c080400u, 0x1d191511u, 0x2f2b2723u, 0x403c3834u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x09060300u, 0x1713100du, 0x26231d1au, 0x33302d29u, 0x403d3a37u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x08050200u, 0x13100d0bu, 0x1e1b1816u, 0x2a282522u, 0x3533302du, 0x403e3b38u, 0x00000000u, 0x00000000u,
    0x06040200u, 0x0e0c0a08u, 0x16141210u, 0x1e1c1a18u, 0x28262422u, 0x302e2c2au, 0x38363432u, 0x403e3c3au
);

uint wunq(uint wq, uint i)
{
    return (WUNQ[wq * 8u + (i >> 2)] >> ((i & 3u) * 8u)) & 255u;
}

uint quant_weight_arm(float v, uint wq)
{
    uint levels = WQ_LEVELS[wq];
    float target = clamp(v, 0.0, 1.0) * 64.0;
    int i = clamp(int(v * float(levels - 1u) + 0.5), 0, int(levels) - 1);
    int best = i;
    float bd = abs(float(wunq(wq, uint(i))) - target);
    if (i > 0)
    {
        float d = abs(float(wunq(wq, uint(i - 1))) - target);
        if (d < bd) { bd = d; best = i - 1; }
    }
    if (i < int(levels) - 1)
    {
        float d = abs(float(wunq(wq, uint(i + 1))) - target);
        if (d < bd) { bd = d; best = i + 1; }
    }
    return uint(best);
}


uint weight_ise_bits(uint wq)
{
	uint n = uint(X_GRIDS * Y_GRIDS);
	return (ISE_SCALE[wq] * n + ISE_DIV[wq] - 1u) / ISE_DIV[wq];
}

float block_sse(vec4 texels[BLOCK_SIZE], vec4 ep0, vec4 ep1, float w[BLOCK_SIZE])
{
	float e = 0.0;
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		vec3 d = mix(ep0.rgb, ep1.rgb, w[i]) - texels[i].rgb;
		e += dot(d, d);
	}
	return e;
}

// Least-squares endpoints for fixed per-texel weights (ARM refine style).
void ls_endpoints(vec4 texels[BLOCK_SIZE], float w[BLOCK_SIZE], out vec4 ep0, out vec4 ep1)
{
	float z00 = 0.0, z01 = 0.0, z11 = 0.0;
	vec3 s0 = vec3(0.0), s1 = vec3(0.0);
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		float u = 1.0 - w[i];
		float v = w[i];
		z00 += u * u; z01 += u * v; z11 += v * v;
		s0 += u * texels[i].rgb;
		s1 += v * texels[i].rgb;
	}
	float det = z00 * z11 - z01 * z01;
	if (abs(det) < 1e-8)
	{
		principal_component_analysis(texels, ep0, ep1);
		return;
	}
	float inv = 1.0 / det;
	ep0 = vec4(clamp((z11 * s0 - z01 * s1) * inv, 0.0, 255.0), 255.0);
	ep1 = vec4(clamp((z00 * s1 - z01 * s0) * inv, 0.0, 255.0), 255.0);
}

float block_sse_dual(vec4 texels[BLOCK_SIZE], vec4 ep0, vec4 ep1, float w0[BLOCK_SIZE], float w1[BLOCK_SIZE], int ch)
{
	float e = 0.0;
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		vec3 c = mix(ep0.rgb, ep1.rgb, w0[i]);
		c[ch] = mix(ep0[ch], ep1[ch], w1[i]);
		vec3 d = c - texels[i].rgb;
		e += dot(d, d);
	}
	return e;
}

// Dual-plane fit: channel `ch` on plane 1, PCA on the other two for plane 0.
void fit_dual(vec4 texels[BLOCK_SIZE], int ch, out vec4 ep0, out vec4 ep1, out float w0[BLOCK_SIZE], out float w1[BLOCK_SIZE])
{
	vec3 sel = vec3(1.0);
	sel[ch] = 0.0;
	vec3 mean = vec3(0.0);
	for (int i = 0; i < BLOCK_SIZE; ++i)
		mean += texels[i].rgb;
	mean *= (1.0 / float(BLOCK_SIZE));

	mat3 C = mat3(0.0);
	float cmin = 1e30, cmax = -1e30;
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		vec3 d = (texels[i].rgb - mean) * sel;
		C[0] += d * d.x; C[1] += d * d.y; C[2] += d * d.z;
		cmin = min(cmin, texels[i][ch]);
		cmax = max(cmax, texels[i][ch]);
	}
	// Power iteration for dominant direction in the two-channel subspace.
	vec3 dir = vec3(C[0][0], C[1][1], C[2][2]) * sel + vec3(0.01);
	dir *= sel;
	for (int it = 0; it < 8; ++it)
	{
		vec3 v = C * dir;
		v *= sel;
		float len = length(v);
		dir = len > 1e-6 ? v / len : dir;
	}

	float tmin = 1e30, tmax = -1e30;
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		float s = dot((texels[i].rgb - mean) * sel, dir);
		tmin = min(tmin, s);
		tmax = max(tmax, s);
	}
	float range = max(tmax - tmin, 1e-6);
	float crange = max(cmax - cmin, 1e-6);
	ep0 = vec4(mean + dir * tmin, 255.0);
	ep1 = vec4(mean + dir * tmax, 255.0);
	ep0[ch] = cmin;
	ep1[ch] = cmax;
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		float s = dot((texels[i].rgb - mean) * sel, dir);
		w0[i] = (s - tmin) / range;
		w1[i] = (texels[i][ch] - cmin) / crange;
	}
}


// ---------------------------------------------------------------------------
// 2-partition (ASTC seed masks + QUANT_16 endpoints / QUANT_8 weights)
// ---------------------------------------------------------------------------

uint hash52(uint inp)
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

int select_partition(int seed, int x, int y)
{
	// 4x4 is a small block → coordinates are doubled.
	x <<= 1;
	y <<= 1;
	seed += 1024; // partition_count 2
	uint rnum = hash52(uint(seed));
	int s1 = int(rnum & 0xFu); int s2 = int((rnum >> 4) & 0xFu);
	int s3 = int((rnum >> 8) & 0xFu); int s4 = int((rnum >> 12) & 0xFu);
	int s5 = int((rnum >> 16) & 0xFu); int s6 = int((rnum >> 20) & 0xFu);
	int s7 = int((rnum >> 24) & 0xFu); int s8 = int((rnum >> 28) & 0xFu);
	int s9 = int((rnum >> 18) & 0xFu); int s10 = int((rnum >> 22) & 0xFu);
	int s11 = int((rnum >> 26) & 0xFu); int s12 = int(((rnum >> 30) | (rnum << 2)) & 0xFu);
	s1 *= s1; s2 *= s2; s3 *= s3; s4 *= s4; s5 *= s5; s6 *= s6;
	s7 *= s7; s8 *= s8; s9 *= s9; s10 *= s10; s11 *= s11; s12 *= s12;
	int sh1, sh2;
	if ((seed & 1) != 0) { sh1 = ((seed & 2) != 0) ? 4 : 5; sh2 = 5; }
	else { sh1 = 5; sh2 = ((seed & 2) != 0) ? 4 : 5; }
	int sh3 = ((seed & 0x10) != 0) ? sh1 : sh2;
	s1 >>= sh1; s2 >>= sh2; s3 >>= sh1; s4 >>= sh2;
	s5 >>= sh1; s6 >>= sh2; s7 >>= sh1; s8 >>= sh2;
	s9 >>= sh3; s10 >>= sh3; s11 >>= sh3; s12 >>= sh3;
	int a = (s1 * x + s2 * y + int(rnum >> 14)) & 0x3F;
	int b = (s3 * x + s4 * y + int(rnum >> 10)) & 0x3F;
	return (a >= b) ? 0 : 1;
}

void bise_endpoints12(uint numbers[12], int range, inout uvec4 outputs)
{
	uint bitpos = 0u;
	uint bits = bits_trits_quints_table[range * 3 + 0];
	uint trits = bits_trits_quints_table[range * 3 + 1];
	uint quints = bits_trits_quints_table[range * 3 + 2];
	int count = 12;
	if (trits == 1u)
	{
		for (int base = 0; base < count; base += 5)
			encode_trits(bits,
				base + 0 < count ? numbers[base + 0] : 0u,
				base + 1 < count ? numbers[base + 1] : 0u,
				base + 2 < count ? numbers[base + 2] : 0u,
				base + 3 < count ? numbers[base + 3] : 0u,
				base + 4 < count ? numbers[base + 4] : 0u,
				outputs, bitpos);
	}
	else if (quints == 1u)
	{
		for (int base = 0; base < count; base += 3)
			encode_quints(bits,
				base + 0 < count ? numbers[base + 0] : 0u,
				base + 1 < count ? numbers[base + 1] : 0u,
				base + 2 < count ? numbers[base + 2] : 0u,
				outputs, bitpos);
	}
	else
	{
		for (int i = 0; i < count; ++i)
			orbits8_ptr(outputs, bitpos, numbers[i], bits);
	}
}

// QUANT_16 color: storage = level*17, ISE symbol = level (0..15).
uint quant16_symbol(float v)
{
	int level = clamp(int(round(clamp(v, 0.0, 255.0) / 17.0)), 0, 15);
	return uint(level);
}
float dequant16(uint sym) { return float(sym) * 17.0; }

const float Q32_STORE[32] = float[32](
	0.0,8.0,16.0,24.0,33.0,41.0,49.0,57.0,66.0,74.0,82.0,90.0,99.0,107.0,115.0,123.0,
	132.0,140.0,148.0,156.0,165.0,173.0,181.0,189.0,198.0,206.0,214.0,222.0,231.0,239.0,247.0,255.0);
uint quant32_symbol(float v)
{
	v = clamp(v, 0.0, 255.0);
	int best = 0; float bd = abs(Q32_STORE[0] - v);
	for (int i = 1; i < 32; ++i) {
		float d = abs(Q32_STORE[i] - v);
		if (d < bd) { bd = d; best = i; }
	}
	return uint(best);
}
float dequant32(uint sym) { return Q32_STORE[sym]; }

const float Q48_STORE[48] = float[48](
	0.0,255.0,16.0,239.0,32.0,223.0,48.0,207.0,65.0,190.0,81.0,174.0,97.0,158.0,113.0,142.0,
	5.0,250.0,21.0,234.0,38.0,217.0,54.0,201.0,70.0,185.0,86.0,169.0,103.0,152.0,119.0,136.0,
	11.0,244.0,27.0,228.0,43.0,212.0,59.0,196.0,76.0,179.0,92.0,163.0,108.0,147.0,124.0,131.0);
uint quant48_symbol(float v)
{
	v = clamp(v, 0.0, 255.0);
	int best = 0; float bd = abs(Q48_STORE[0] - v);
	for (int i = 1; i < 48; ++i) {
		float d = abs(Q48_STORE[i] - v);
		if (d < bd) { bd = d; best = i; }
	}
	return uint(best);
}
float dequant48(uint sym) { return Q48_STORE[sym]; }

const float Q160_STORE[160] = float[160](
	0.0,255.0,8.0,247.0,16.0,239.0,24.0,231.0,32.0,223.0,40.0,215.0,48.0,207.0,56.0,199.0,
	64.0,191.0,72.0,183.0,80.0,175.0,88.0,167.0,96.0,159.0,104.0,151.0,112.0,143.0,120.0,135.0,
	1.0,254.0,9.0,246.0,17.0,238.0,25.0,230.0,33.0,222.0,41.0,214.0,49.0,206.0,57.0,198.0,
	65.0,190.0,73.0,182.0,81.0,174.0,89.0,166.0,97.0,158.0,105.0,150.0,113.0,142.0,121.0,134.0,
	3.0,252.0,11.0,244.0,19.0,236.0,27.0,228.0,35.0,220.0,43.0,212.0,51.0,204.0,59.0,196.0,
	67.0,188.0,75.0,180.0,83.0,172.0,91.0,164.0,99.0,156.0,107.0,148.0,115.0,140.0,123.0,132.0,
	4.0,251.0,12.0,243.0,20.0,235.0,28.0,227.0,36.0,219.0,44.0,211.0,52.0,203.0,60.0,195.0,
	68.0,187.0,76.0,179.0,84.0,171.0,92.0,163.0,100.0,155.0,108.0,147.0,116.0,139.0,124.0,131.0,
	6.0,249.0,14.0,241.0,22.0,233.0,30.0,225.0,38.0,217.0,46.0,209.0,54.0,201.0,62.0,193.0,
	70.0,185.0,78.0,177.0,86.0,169.0,94.0,161.0,102.0,153.0,110.0,145.0,118.0,137.0,126.0,129.0);
uint quant160_symbol(float v)
{
	v = clamp(v, 0.0, 255.0);
	int best = 0; float bd = abs(Q160_STORE[0] - v);
	for (int i = 1; i < 160; ++i) {
		float d = abs(Q160_STORE[i] - v);
		if (d < bd) { bd = d; best = i; }
	}
	return uint(best);
}
float dequant160(uint sym) { return Q160_STORE[sym]; }


float block_sse_2p(vec4 texels[BLOCK_SIZE], uint pmask, vec4 ep0a, vec4 ep1a, vec4 ep0b, vec4 ep1b, float w[BLOCK_SIZE])
{
	float e = 0.0;
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		bool part1 = ((pmask >> uint(i)) & 1u) != 0u;
		vec3 c = part1 ? mix(ep0b.rgb, ep1b.rgb, w[i]) : mix(ep0a.rgb, ep1a.rgb, w[i]);
		vec3 d = c - texels[i].rgb;
		e += dot(d, d);
	}
	return e;
}

uvec4 pack_2p(uint blockmode, int seed, uvec4 ep_ise, uint epbits, uvec4 wt_ise, uint wbits)
{
	// ARM-style: header + endpoints with put_bits; weights bitfield-reversed into the top.
	uvec4 blk = uvec4(0u);
	put_bits(blk, 0u, blockmode, 11u);
	put_bits(blk, 11u, 1u, 2u);
	put_bits(blk, 13u, uint(seed), 10u);
	put_bits(blk, 23u, CEM_LDR_RGB_DIRECT << 2, 6u);

	for (uint i = 0u; i < epbits; ++i)
	{
		uint word = i >> 5;
		uint src = (word == 0u) ? ep_ise.x : (word == 1u) ? ep_ise.y : ep_ise.z;
		uint bit = (src >> (i & 31u)) & 1u;
		if (bit != 0u) put_bits(blk, 29u + i, 1u, 1u);
	}

	// Full 32-bit reverse per word (ASTC weight bitstream from the end).
	uvec4 wr = uvec4(bitfieldReverse(wt_ise.w), bitfieldReverse(wt_ise.z),
	                 bitfieldReverse(wt_ise.y), bitfieldReverse(wt_ise.x));
	// Place so bit 0 of wt_ise lands at bit (128 - wbits) of the block.
	// Equivalent to OR of reversed words into the high end when wbits ≤ 96.
	blk |= wr;
	return blk;
}

int find_part_seeds(vec4 texels[BLOCK_SIZE], out int seeds[4])
{
	for (int i = 0; i < 4; ++i) seeds[i] = -1;
	vec3 mean = vec3(0.0);
	for (int i = 0; i < BLOCK_SIZE; ++i) mean += texels[i].rgb;
	mean *= (1.0 / float(BLOCK_SIZE));
	int i0 = 0; float dmax = -1.0;
	for (int i = 0; i < BLOCK_SIZE; ++i) {
		float l = dot(texels[i].rgb - mean, texels[i].rgb - mean);
		if (l > dmax) { dmax = l; i0 = i; }
	}
	vec3 c0 = texels[i0].rgb;
	int i1 = 0; dmax = -1.0;
	for (int i = 0; i < BLOCK_SIZE; ++i) {
		float l = dot(texels[i].rgb - c0, texels[i].rgb - c0);
		if (l > dmax) { dmax = l; i1 = i; }
	}
	if (dmax < 1e-6) return 0;
	vec3 c1 = texels[i1].rgb;
	uint amask = 0u;
	for (int it = 0; it < 4; ++it)
	{
		amask = 0u;
		vec3 s0 = vec3(0.0), s1 = vec3(0.0);
		float n0 = 0.0, n1 = 0.0;
		for (int t = 0; t < BLOCK_SIZE; ++t)
		{
			float d0 = dot(texels[t].rgb - c0, texels[t].rgb - c0);
			float d1 = dot(texels[t].rgb - c1, texels[t].rgb - c1);
			if (d1 < d0) { amask |= 1u << uint(t); s1 += texels[t].rgb; n1 += 1.0; }
			else { s0 += texels[t].rgb; n0 += 1.0; }
		}
		if (n0 > 0.0) c0 = s0 / n0;
		if (n1 > 0.0) c1 = s1 / n1;
	}
	int mm[4];
	int found = 0;
	const int K = 4;
	for (int s = 0; s < 1024; ++s)
	{
		uint pmask = 0u;
		for (int t = 0; t < BLOCK_SIZE; ++t)
			if (select_partition(s, t % DIM, t / DIM) == 1)
				pmask |= 1u << uint(t);
		int m = int(bitCount(amask ^ pmask));
		m = min(m, BLOCK_SIZE - m);
		if (found == K && m >= mm[K - 1]) continue;
		int pos = (found < K) ? found : K - 1;
		while (pos > 0 && mm[pos - 1] > m)
		{
			mm[pos] = mm[pos - 1];
			seeds[pos] = seeds[pos - 1];
			--pos;
		}
		mm[pos] = m;
		seeds[pos] = s;
		if (found < K) ++found;
	}
	return found;
}


// 4x4 grid==texel: try ±1 weight level per texel, keep SSE improvements.
void realign_1p(vec4 texels[BLOCK_SIZE], vec4 ep0, vec4 ep1, uint wq, inout uint qw[BLOCK_SIZE], inout float w[BLOCK_SIZE], inout float bestE)
{
	uint levels = WQ_LEVELS[wq];
	for (int pass = 0; pass < 1; ++pass)
	{
		bool changed = false;
		for (int i = 0; i < BLOCK_SIZE; ++i)
		{
			uint old = qw[i];
			float oldw = w[i];
			for (int delta = -1; delta <= 1; delta += 2)
			{
				int cand = int(old) + delta;
				if (cand < 0 || cand >= int(levels)) continue;
				float nw = float(wunq(wq, uint(cand))) * (1.0 / 64.0);
				w[i] = nw;
				float e = block_sse(texels, ep0, ep1, w);
				if (e < bestE)
				{
					bestE = e;
					qw[i] = uint(cand);
					old = uint(cand);
					oldw = nw;
					changed = true;
				}
				else
					w[i] = oldw;
			}
		}
		if (!changed) break;
	}
}

// LDR void-extent / constant-color (coords = all 1s). UNORM16 = byte-replicated 8-bit.
uvec4 pack_void_extent_ldr(uint r, uint g, uint b, uint a)
{
	uint r16 = r | (r << 8);
	uint g16 = g | (g << 8);
	uint b16 = b | (b << 8);
	uint a16 = a | (a << 8);
	return uvec4(0xFFFFFDFCu, 0xFFFFFFFFu, r16 | (g16 << 16), b16 | (a16 << 16));
}

bool block_is_constant(vec4 texels[BLOCK_SIZE], out uvec4 color8)
{
	uvec4 c0 = uvec4(round(clamp(texels[0], vec4(0.0), vec4(255.0))));
#if !HAS_ALPHA
	c0.a = 255u;
#endif
	for (int i = 1; i < BLOCK_SIZE; ++i)
	{
		uvec4 c = uvec4(round(clamp(texels[i], vec4(0.0), vec4(255.0))));
#if !HAS_ALPHA
		c.a = 255u;
#endif
		if (any(notEqual(c, c0)))
			return false;
	}
	color8 = c0;
	return true;
}

uvec4 encode_block(vec4 texels[BLOCK_SIZE])
{
	uvec4 solid;
	if (block_is_constant(texels, solid))
		return pack_void_extent_ldr(solid.r, solid.g, solid.b, solid.a);

	vec4 ep_pca0, ep_pca1;
	principal_component_analysis(texels, ep_pca0, ep_pca1);

	float bestE = 1e30;
	uint bestWq = QUANT_12;
	vec4 bestEp0 = ep_pca0;
	vec4 bestEp1 = ep_pca1;
	uint bestQw0[BLOCK_SIZE];
	uint bestQw1[BLOCK_SIZE];
	bool bestDual = false;
	int bestCcs = -1;
	uint bestCq = QUANT_256;

	// Floor: classic niepp QUANT_12. Never regress vs OG.
	{
		uint wq = QUANT_12;
		uint wr = 11u;
		float projw[BLOCK_SIZE];
		calculate_normal_weights(texels, ep_pca0, ep_pca1, projw);
		uint qw[BLOCK_SIZE];
		quantize_weights(projw, wr, qw);
		float w[BLOCK_SIZE];
		for (int i = 0; i < BLOCK_SIZE; ++i)
			w[i] = unquantize_weight(wr, qw[i]);
		bestE = block_sse(texels, ep_pca0, ep_pca1, w);
		bestEp0 = vec4(round(ep_pca0.rgb), 255.0);
		bestEp1 = vec4(round(ep_pca1.rgb), 255.0);
		bestCq = QUANT_256;
		for (int i = 0; i < BLOCK_SIZE; ++i)
			bestQw0[i] = qw[i];
	}

	// 1-plane LS/realign mode search: optional. Ablation on mango1 showed +0.26 dB
	// for ~+13 ms vs floor+dual; enable with ASTC_NIEPP2_DEFINES=TUNE_FULL_1P.
#ifdef TUNE_FULL_1P
	vec4 ep_alt0, ep_alt1;
	max_accumulation_pixel_direction(texels, ep_alt0, ep_alt1);
	const uint WQ_1P[3] = uint[3](QUANT_8, QUANT_10, QUANT_12);
	for (int seed = 0; seed < 2; ++seed)
	{
		vec4 ep_s0 = seed == 0 ? ep_pca0 : ep_alt0;
		vec4 ep_s1 = seed == 0 ? ep_pca1 : ep_alt1;
		for (int ci = 0; ci < 3; ++ci)
		{
			uint wq = WQ_1P[ci];
			if (weight_ise_bits(wq) > 63u) continue;
			float projw[BLOCK_SIZE];
			calculate_normal_weights(texels, ep_s0, ep_s1, projw);
			uint qw[BLOCK_SIZE];
			float w[BLOCK_SIZE];
			for (int i = 0; i < BLOCK_SIZE; ++i)
			{
				qw[i] = quant_weight_arm(projw[i], wq);
				w[i] = float(wunq(wq, qw[i])) * (1.0 / 64.0);
			}
			vec4 ep0, ep1;
			ls_endpoints(texels, w, ep0, ep1);
			ep0 = vec4(round(clamp(ep0.rgb, 0.0, 255.0)), 255.0);
			ep1 = vec4(round(clamp(ep1.rgb, 0.0, 255.0)), 255.0);
			float e = block_sse(texels, ep0, ep1, w);
			realign_1p(texels, ep0, ep1, wq, qw, w, e);
			// Re-fit endpoints after realign.
			ls_endpoints(texels, w, ep0, ep1);
			ep0 = vec4(round(clamp(ep0.rgb, 0.0, 255.0)), 255.0);
			ep1 = vec4(round(clamp(ep1.rgb, 0.0, 255.0)), 255.0);
			e = block_sse(texels, ep0, ep1, w);
			if (e < bestE)
			{
				bestE = e; bestWq = wq; bestDual = false; bestCcs = -1; bestCq = QUANT_256;
				bestEp0 = ep0; bestEp1 = ep1;
				for (int i = 0; i < BLOCK_SIZE; ++i) bestQw0[i] = qw[i];
			}
		}
	}
#endif // TUNE_FULL_1P

	// Dual QUANT_256 + QUANT_2/3 (coarse weights, fine endpoints).
#ifndef TUNE_NO_DUAL
	bool tryDual = true;
#ifdef TUNE_DUAL_GATE
	// Skip dual when 1p SSE is already tight (per-texel mean ~ < gate).
	tryDual = bestE > float(TUNE_DUAL_GATE);
#endif
	if (tryDual)
	{
		const uint WQ_DUAL[2] = uint[2](QUANT_2, QUANT_3);
		for (int ch = 0; ch < 3; ++ch)
		{
			vec4 ep0, ep1;
			float w0[BLOCK_SIZE], w1[BLOCK_SIZE];
			fit_dual(texels, ch, ep0, ep1, w0, w1);
			for (int ci = 0; ci < 2; ++ci)
			{
				uint wq = WQ_DUAL[ci];
				if (compute_ise_bitcount(32u, int(wq)) + 2u > 61u) continue;
				uint qw0[BLOCK_SIZE], qw1[BLOCK_SIZE];
				float u0[BLOCK_SIZE], u1[BLOCK_SIZE];
				for (int i = 0; i < BLOCK_SIZE; ++i)
				{
					qw0[i] = quant_weight_arm(w0[i], wq);
					qw1[i] = quant_weight_arm(w1[i], wq);
					u0[i] = float(wunq(wq, qw0[i])) * (1.0 / 64.0);
					u1[i] = float(wunq(wq, qw1[i])) * (1.0 / 64.0);
				}
				vec4 tex_masked[BLOCK_SIZE];
				for (int i = 0; i < BLOCK_SIZE; ++i)
				{
					tex_masked[i] = texels[i];
					tex_masked[i][ch] = mix(ep0[ch], ep1[ch], u1[i]);
				}
				vec4 lep0, lep1;
				ls_endpoints(tex_masked, u0, lep0, lep1);
				lep0 = vec4(round(clamp(lep0.rgb, 0.0, 255.0)), 255.0);
				lep1 = vec4(round(clamp(lep1.rgb, 0.0, 255.0)), 255.0);
				lep0[ch] = round(ep0[ch]);
				lep1[ch] = round(ep1[ch]);
				float e = block_sse_dual(texels, lep0, lep1, u0, u1, ch);
				if (e < bestE)
				{
					bestE = e; bestWq = wq; bestDual = true; bestCcs = ch; bestCq = QUANT_256;
					bestEp0 = lep0; bestEp1 = lep1;
					for (int i = 0; i < BLOCK_SIZE; ++i) { bestQw0[i] = qw0[i]; bestQw1[i] = qw1[i]; }
				}
			}
		}
	}

	// Dual finer weights: leftover bits select cq (Q5→Q48, Q4→Q160).
	if (tryDual)
	{
		const uint WQ_D[1] = uint[1](QUANT_5);
		const uint CQ_D[1] = uint[1](QUANT_48);
		for (int ch = 0; ch < 3; ++ch)
		{
			vec4 ep0, ep1;
			float w0[BLOCK_SIZE], w1[BLOCK_SIZE];
			fit_dual(texels, ch, ep0, ep1, w0, w1);
			for (int ci = 0; ci < 1; ++ci)
			{
				uint wq = WQ_D[ci];
				uint cq = CQ_D[ci];
				uint wbits = compute_ise_bitcount(32u, int(wq));
				uint epbits = compute_ise_bitcount(6u, int(cq));
				uint avail = 128u - 17u - 2u - wbits;
				if (epbits > avail) continue;
				if (cq == QUANT_48 && compute_ise_bitcount(6u, int(QUANT_64)) <= avail) continue;
				if (cq == QUANT_160 && compute_ise_bitcount(6u, int(QUANT_192)) <= avail) continue;

				uint qw0[BLOCK_SIZE], qw1[BLOCK_SIZE];
				float u0[BLOCK_SIZE], u1[BLOCK_SIZE];
				for (int i = 0; i < BLOCK_SIZE; ++i)
				{
					qw0[i] = quant_weight_arm(w0[i], wq);
					qw1[i] = quant_weight_arm(w1[i], wq);
					u0[i] = float(wunq(wq, qw0[i])) * (1.0 / 64.0);
					u1[i] = float(wunq(wq, qw1[i])) * (1.0 / 64.0);
				}
				vec4 lep0 = vec4(0.0), lep1 = vec4(0.0);
				for (int c = 0; c < 3; ++c) {
					if (cq == QUANT_48) {
						lep0[c] = dequant48(quant48_symbol(ep0[c]));
						lep1[c] = dequant48(quant48_symbol(ep1[c]));
					} else {
						lep0[c] = dequant160(quant160_symbol(ep0[c]));
						lep1[c] = dequant160(quant160_symbol(ep1[c]));
					}
				}
				lep0.a = lep1.a = 255.0;
				float e = block_sse_dual(texels, lep0, lep1, u0, u1, ch);
				if (e < bestE)
				{
					bestE = e; bestWq = wq; bestDual = true; bestCcs = ch; bestCq = cq;
					bestEp0 = lep0; bestEp1 = lep1;
					for (int i = 0; i < BLOCK_SIZE; ++i) { bestQw0[i] = qw0[i]; bestQw1[i] = qw1[i]; }
				}
			}
		}
	}
#endif // TUNE_NO_DUAL

	// 2-partition: QUANT_16+QUANT_8.
	uvec4 best2p = uvec4(0u);
	bool have2p = false;
	float best2pE = bestE;
	{
		int seeds[4];
		int nseeds = 0; // find_part_seeds(texels, seeds); // speed: disable 2p
		const uint CQ_2P[1] = uint[1](QUANT_16);
		const uint WQ_2P[1] = uint[1](QUANT_8);
		for (int si = 0; si < nseeds; ++si)
		{
			int seed = seeds[si];
			uint pmask = 0u;
			for (int t = 0; t < BLOCK_SIZE; ++t)
				if (select_partition(seed, t % DIM, t / DIM) == 1)
					pmask |= 1u << uint(t);
			if (pmask == 0u || pmask == 0xFFFFu) continue;

			vec4 ep0a, ep1a, ep0b, ep1b;
			float w[BLOCK_SIZE];
			for (int part = 0; part < 2; ++part)
			{
				vec3 mean = vec3(0.0); float cnt = 0.0;
				for (int t = 0; t < BLOCK_SIZE; ++t)
				{
					bool p1 = ((pmask >> uint(t)) & 1u) != 0u;
					if (p1 != (part == 1)) continue;
					mean += texels[t].rgb; cnt += 1.0;
				}
				if (cnt < 1.0) { mean = vec3(0.0); cnt = 1.0; }
				mean /= cnt;
				mat3 C = mat3(0.0);
				for (int t = 0; t < BLOCK_SIZE; ++t)
				{
					bool p1 = ((pmask >> uint(t)) & 1u) != 0u;
					if (p1 != (part == 1)) continue;
					vec3 d = texels[t].rgb - mean;
					C[0] += d * d.x; C[1] += d * d.y; C[2] += d * d.z;
				}
				vec3 dir = vec3(C[0][0], C[1][1], C[2][2]) + vec3(0.01);
				for (int it = 0; it < 8; ++it) {
					vec3 v = C * dir; float len = length(v);
					dir = len > 1e-6 ? v / len : dir;
				}
				float tmin = 1e30, tmax = -1e30;
				for (int t = 0; t < BLOCK_SIZE; ++t)
				{
					bool p1 = ((pmask >> uint(t)) & 1u) != 0u;
					if (p1 != (part == 1)) continue;
					float s = dot(texels[t].rgb - mean, dir);
					tmin = min(tmin, s); tmax = max(tmax, s);
				}
				float range = max(tmax - tmin, 1e-6);
				vec4 e0 = vec4(mean + dir * tmin, 255.0);
				vec4 e1 = vec4(mean + dir * tmax, 255.0);
				if (part == 0) { ep0a = e0; ep1a = e1; }
				else { ep0b = e0; ep1b = e1; }
				for (int t = 0; t < BLOCK_SIZE; ++t)
				{
					bool p1 = ((pmask >> uint(t)) & 1u) != 0u;
					if (p1 != (part == 1)) continue;
					float s = dot(texels[t].rgb - mean, dir);
					w[t] = (s - tmin) / range;
				}
			}

			for (int qi = 0; qi < 1; ++qi)
			{
				uint cq = CQ_2P[qi];
				uint wq = WQ_2P[qi];
				uint epbits = compute_ise_bitcount(12u, int(cq));
				uint wbits = compute_ise_bitcount(16u, int(wq));
				// Decoder picks cq from remaining bits (128-29-wbits); require exact match.
				uint avail = 128u - 29u - wbits;
				if (epbits > avail) continue;
				// Next finer color quant must not fit.
				if (cq == QUANT_16 && compute_ise_bitcount(12u, int(QUANT_20)) <= avail) continue;
				if (cq == QUANT_32 && compute_ise_bitcount(12u, int(QUANT_40)) <= avail) continue;

				uint qw[BLOCK_SIZE];
				float uw[BLOCK_SIZE];
				for (int i = 0; i < BLOCK_SIZE; ++i)
				{
					qw[i] = quant_weight_arm(w[i], wq);
					uw[i] = float(wunq(wq, qw[i])) * (1.0 / 64.0);
				}
				uint sym[12];
				vec4 q0a = vec4(0.0), q1a = vec4(0.0), q0b = vec4(0.0), q1b = vec4(0.0);
				for (int c = 0; c < 3; ++c)
				{
					uint s0, s1, t0, t1;
					if (cq == QUANT_16) {
						s0 = quant16_symbol(ep0a[c]); s1 = quant16_symbol(ep1a[c]);
						t0 = quant16_symbol(ep0b[c]); t1 = quant16_symbol(ep1b[c]);
						q0a[c] = dequant16(s0); q1a[c] = dequant16(s1);
						q0b[c] = dequant16(t0); q1b[c] = dequant16(t1);
					} else {
						s0 = quant32_symbol(ep0a[c]); s1 = quant32_symbol(ep1a[c]);
						t0 = quant32_symbol(ep0b[c]); t1 = quant32_symbol(ep1b[c]);
						q0a[c] = dequant32(s0); q1a[c] = dequant32(s1);
						q0b[c] = dequant32(t0); q1b[c] = dequant32(t1);
					}
					sym[c * 2 + 0] = s0; sym[c * 2 + 1] = s1;
					sym[6 + c * 2 + 0] = t0; sym[6 + c * 2 + 1] = t1;
				}
				q0a.a = q1a.a = q0b.a = q1b.a = 255.0;
				float e = block_sse_2p(texels, pmask, q0a, q1a, q0b, q1b, uw);
				if (e < best2pE)
				{
					best2pE = e;
					uvec4 ep_ise = uvec4(0u);
					bise_endpoints12(sym, int(cq), ep_ise);
					uint wt[16];
					for (int i = 0; i < BLOCK_SIZE; ++i)
						wt[i] = uint(scramble_table[int(wq) * WEIGHT_QUANTIZE_NUM + int(qw[i])]);
					uvec4 wt_ise = uvec4(0u);
					bise_weights(wt, int(wq), wt_ise);
					uint blockmode = assemble_blockmode(wq, false);
					best2p = pack_2p(blockmode, seed, ep_ise, epbits, wt_ise, wbits);
					have2p = true;
				}
			}
		}
	}

	if (have2p && best2pE < bestE)
		return best2p;

	uint blockmode = assemble_blockmode(bestWq, bestDual);
	uvec4 ep_ise = uvec4(0u);
	uint epbits;
	if (bestCq == QUANT_256)
	{
		ep_ise = endpoint_ise(7u, bestEp0, bestEp1, QUANT_256);
		epbits = 48u;
	}
	else
	{
		uint nums[8];
		for (int c = 0; c < 3; ++c) {
			if (bestCq == QUANT_48) {
				nums[c * 2 + 0] = quant48_symbol(bestEp0[c]);
				nums[c * 2 + 1] = quant48_symbol(bestEp1[c]);
			} else if (bestCq == QUANT_160) {
				nums[c * 2 + 0] = quant160_symbol(bestEp0[c]);
				nums[c * 2 + 1] = quant160_symbol(bestEp1[c]);
			} else {
				nums[c * 2 + 0] = quant32_symbol(bestEp0[c]);
				nums[c * 2 + 1] = quant32_symbol(bestEp1[c]);
			}
		}
		nums[6] = nums[7] = 0u;
		bise_endpoints(nums, int(bestCq), ep_ise);
		epbits = compute_ise_bitcount(6u, int(bestCq));
	}

	uvec4 wt_ise = uvec4(0u);
	uint wbits;
	if (bestDual)
	{
		uint wt[32];
		for (int i = 0; i < BLOCK_SIZE; ++i)
		{
			wt[i * 2 + 0] = uint(scramble_table[int(bestWq) * WEIGHT_QUANTIZE_NUM + int(bestQw0[i])]);
			wt[i * 2 + 1] = uint(scramble_table[int(bestWq) * WEIGHT_QUANTIZE_NUM + int(bestQw1[i])]);
		}
		bise_weights_n(wt, 32, int(bestWq), wt_ise);
		wbits = compute_ise_bitcount(32u, int(bestWq));
	}
	else
	{
		uint wt[16];
		for (int i = 0; i < BLOCK_SIZE; ++i)
			wt[i] = uint(scramble_table[int(bestWq) * WEIGHT_QUANTIZE_NUM + int(bestQw0[i])]);
		bise_weights(wt, int(bestWq), wt_ise);
		wbits = compute_ise_bitcount(16u, int(bestWq));
	}
	return assemble_block(blockmode, CEM_LDR_RGB_DIRECT, ep_ise, epbits, wt_ise, wbits, bestCcs);
}


void main()
{
    uint bx = gl_GlobalInvocationID.x;
    uint by = gl_GlobalInvocationID.y;
    if (bx >= u.blocksX) return;
    uint blocksY = (u.height + uint(DIM) - 1u) / uint(DIM);
    if (by >= blocksY) return;

    vec4 texels[BLOCK_SIZE];
    for (int k = 0; k < BLOCK_SIZE; ++k)
    {
        int y = k / DIM;
        int x = k - y * DIM;
        ivec2 pixelPos = ivec2(int(bx) * DIM + x, int(by) * DIM + y);
        pixelPos = clamp(pixelPos, ivec2(0), ivec2(int(u.width) - 1, int(u.height) - 1));
        texels[k] = texelFetch(uSrc, pixelPos, 0) * 255.0;
    }
    uint blockID = by * u.blocksX + bx;
    blocks[blockID] = encode_block(texels);
}

)GLSL"
    ;

    struct PushConstants
    {
        u32 width;
        u32 height;
        u32 blocksX;
        u32 _pad;
    };

} // namespace

    AstcNiepp2ComputeAvailability queryAstcNiepp2Compute(VkPhysicalDevice)
    {
        return { true, "ASTC niepp2 compute available (4x4 LDR)" };
    }

    AstcNiepp2Compute::~AstcNiepp2Compute()
    {
        destroy();
    }

    void AstcNiepp2Compute::destroy()
    {
        if (m_device == VK_NULL_HANDLE)
            return;
        if (m_desc_pool) vkDestroyDescriptorPool(m_device, m_desc_pool, nullptr);
        if (m_sampler) vkDestroySampler(m_device, m_sampler, nullptr);
        if (m_pipeline) vkDestroyPipeline(m_device, m_pipeline, nullptr);
        if (m_pipeline_layout) vkDestroyPipelineLayout(m_device, m_pipeline_layout, nullptr);
        if (m_set_layout) vkDestroyDescriptorSetLayout(m_device, m_set_layout, nullptr);
        if (m_shader) vkDestroyShaderModule(m_device, m_shader, nullptr);
        m_desc_pool = VK_NULL_HANDLE;
        m_sampler = VK_NULL_HANDLE;
        m_pipeline = VK_NULL_HANDLE;
        m_pipeline_layout = VK_NULL_HANDLE;
        m_set_layout = VK_NULL_HANDLE;
        m_shader = VK_NULL_HANDLE;
        m_device = VK_NULL_HANDLE;
        m_physical = VK_NULL_HANDLE;
        m_queue = VK_NULL_HANDLE;
        m_pool = VK_NULL_HANDLE;
    }

    u32 AstcNiepp2Compute::findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const
    {
        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceMemoryProperties(m_physical, &memProps);
        for (u32 i = 0; i < memProps.memoryTypeCount; ++i)
            if ((typeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props)
                return i;
        return 0;
    }

    void AstcNiepp2Compute::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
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

    void AstcNiepp2Compute::submitOneTime(const std::function<void(VkCommandBuffer)>& record) const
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

    bool AstcNiepp2Compute::create(VkPhysicalDevice physical, VkDevice device,
                             VkQueue queue, VkCommandPool pool, std::string& error)
    {
        destroy();
        m_physical = physical;
        m_device = device;
        m_queue = queue;
        m_pool = pool;

        std::string defines;
        if (const char* env = std::getenv("ASTC_NIEPP2_DEFINES"))
        {
            // "A=1;B" -> "#define A 1\n#define B\n"
            std::string list = env;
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

        Compiler compiler;
        Shader shader = compiler.compile(kAstcSource, ShaderStage::Compute, defines);
        if (!shader)
        {
            error = "ASTC niepp2 shader compile failed:\n" + shader.log;
            destroy();
            return false;
        }
        m_shader = Compiler::createShaderModule(m_device, shader);

        VkDescriptorSetLayoutBinding bindings[2] = {
            { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        };
        VkDescriptorSetLayoutCreateInfo setInfo { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings };
        if (vkCreateDescriptorSetLayout(m_device, &setInfo, nullptr, &m_set_layout) != VK_SUCCESS)
        {
            error = "ASTC niepp2: set layout failed";
            destroy();
            return false;
        }

        VkPushConstantRange push { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConstants) };
        VkPipelineLayoutCreateInfo plInfo { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &m_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push };
        if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipeline_layout) != VK_SUCCESS)
        {
            error = "ASTC niepp2: pipeline layout failed";
            destroy();
            return false;
        }

        VkComputePipelineCreateInfo pipeInfo {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m_shader, .pName = "main" },
            .layout = m_pipeline_layout,
        };
        if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &m_pipeline) != VK_SUCCESS)
        {
            error = "ASTC niepp2: pipeline failed";
            destroy();
            return false;
        }

        VkDescriptorPoolSize poolSizes[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 },
        };
        VkDescriptorPoolCreateInfo poolInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = poolSizes,
        };
        if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_desc_pool) != VK_SUCCESS)
        {
            error = "ASTC niepp2: descriptor pool failed";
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
            error = "ASTC niepp2: sampler failed";
            destroy();
            return false;
        }
        return true;
    }

    AstcNiepp2ComputeEncodeResult AstcNiepp2Compute::encodeFromImage(
        VkImage /*src_image*/, VkImageView src_view,
        u32 width, u32 height,
        VkFormat bc_format,
        VkImage* out_image, VkImageView* out_view, VkDeviceMemory* out_memory,
        u8* out_blocks, u64 out_bytes)
    {
        AstcNiepp2ComputeEncodeResult result;
        if (!ready())
        {
            result.error = "ASTC niepp2 not initialized";
            return result;
        }

        TextureCompression tc(TextureCompression::ASTC_UNORM_4x4);
        const u64 need = tc.getBlockBytes(int(width), int(height));
        if (out_blocks && out_bytes < need)
        {
            result.error = "ASTC niepp2: output buffer too small";
            return result;
        }

        const u32 blocksX = (width + 3u) / 4u;
        const u32 blocksY = (height + 3u) / 4u;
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
        VkWriteDescriptorSet writes[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &imageInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bufferInfo },
        };
        vkUpdateDescriptorSets(m_device, 2, writes, 0, nullptr);

        PushConstants push { .width = width, .height = height, .blocksX = blocksX };

        const u64 t0 = Time::us();
        submitOneTime([&](VkCommandBuffer cmd)
        {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline_layout, 0, 1, &descSet, 0, nullptr);
            vkCmdPushConstants(cmd, m_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, (blocksX + 7u) / 8u, (blocksY + 7u) / 8u, 1);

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
        vkDestroyBuffer(m_device, blockBuf, nullptr);
        vkFreeMemory(m_device, blockMem, nullptr);

        *out_image = bcImage;
        *out_view = bcView;
        *out_memory = bcMem;
        result.success = true;
        return result;
    }

} // namespace bccompress
