R"GLSL(
#version 450
/*
    ASTC 4x4 HDR RGB compute — astc_hdr path.
    Packaging from niepp/astc_encoder (MIT); HDR CEM 11 / LNS / void-extent
    from ARM astc-encoder ideas. See info/LICENSE-ASTC.md.
    Source: linear float (R16G16B16A16_SFLOAT or R32G32B32A32_SFLOAT).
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
#define CEM_HDR_RGB 11
#define HAS_ALPHA 0
#define IS_NORMALMAP 0
#define BLOCK_6X6 0
#define LNS_MAX 65020.0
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

void bise_weights(uint numbers[16], int range, inout uvec4 outputs)
{
	uint bitpos = 0;
	uint bits = bits_trits_quints_table[range * 3 + 0];
	uint trits = bits_trits_quints_table[range * 3 + 1];
	uint quints = bits_trits_quints_table[range * 3 + 2];

	if (trits == 1u)
	{
		encode_trits(bits, numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], outputs, bitpos);
		encode_trits(bits, numbers[5], numbers[6], numbers[7], numbers[8], numbers[9], outputs, bitpos);
		encode_trits(bits, numbers[10], numbers[11], numbers[12], numbers[13], numbers[14], outputs, bitpos);
		encode_trits(bits, numbers[15], 0, 0, 0u, 0u, outputs, bitpos);
		bitpos = ((8 + 5 * bits) * 16 + 4) / 5;
	}
	else if (quints == 1u)
	{
		encode_quints(bits, numbers[0], numbers[1], numbers[2], outputs, bitpos);
		encode_quints(bits, numbers[3], numbers[4], numbers[5], outputs, bitpos);
		encode_quints(bits, numbers[6], numbers[7], numbers[8], outputs, bitpos);
		encode_quints(bits, numbers[9], numbers[10], numbers[11], outputs, bitpos);
		encode_quints(bits, numbers[12], numbers[13], numbers[14], outputs, bitpos);
		encode_quints(bits, numbers[15], 0u, 0u, outputs, bitpos);
		bitpos = ((7 + 3 * bits) * 16 + 2) / 3;
	}
	else
	{
		for (int i = 0; i < 16; ++i)
		{
			orbits8_ptr(outputs, bitpos, numbers[i], bits);
		}
	}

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

	e0 = clamp(vec_k * a + pt_mean, 0.0, LNS_MAX);
	e1 = clamp(vec_k * b + pt_mean, 0.0, LNS_MAX);

	// if the direction-vector ends up pointing from light to dark, FLIP IT!
	// this will make the first endpoint the darkest one.
	vec4 e0u = round(e0);
	vec4 e1u = round(e1);
	if (e0u.x + e0u.y + e0u.z > e1u.x + e1u.y + e1u.z)
	{
		swap(e0, e1);
	}

#if !HAS_ALPHA
	e0.a = 0.0;
	e1.a = 0.0;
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
// HDR RGB CEM 11 majcomp=3 flat pack (astcenc quantize_hdr_rgb fallback).
// Endpoints are LNS 0..65020; packed as 8/8/7-bit then expanded on decode.
void encode_hdr_endpoints(vec4 e0, vec4 e1, out uint endpoint_quantized[8])
{
	uint r0 = uint(clamp(round(e0.r * (1.0 / 256.0)), 0.0, 255.0));
	uint r1 = uint(clamp(round(e1.r * (1.0 / 256.0)), 0.0, 255.0));
	uint g0 = uint(clamp(round(e0.g * (1.0 / 256.0)), 0.0, 255.0));
	uint g1 = uint(clamp(round(e1.g * (1.0 / 256.0)), 0.0, 255.0));
	uint b0 = uint(clamp(round(e0.b * (1.0 / 512.0)), 0.0, 127.0)) | 128u;
	uint b1 = uint(clamp(round(e1.b * (1.0 / 512.0)), 0.0, 127.0)) | 128u;
	endpoint_quantized[0] = r0;
	endpoint_quantized[1] = r1;
	endpoint_quantized[2] = g0;
	endpoint_quantized[3] = g1;
	endpoint_quantized[4] = b0;
	endpoint_quantized[5] = b1;
	endpoint_quantized[6] = 0u;
	endpoint_quantized[7] = 0u;
}

void decode_hdr_endpoints(uint endpoint_quantized[8], out vec4 e0, out vec4 e1)
{
	// Matches astcenc hdr_rgb_unpack majcomp==3
	e0 = vec4(float(endpoint_quantized[0] << 8),
	          float(endpoint_quantized[2] << 8),
	          float((endpoint_quantized[4] & 0x7Fu) << 9),
	          0.0);
	e1 = vec4(float(endpoint_quantized[1] << 8),
	          float(endpoint_quantized[3] << 8),
	          float((endpoint_quantized[5] & 0x7Fu) << 9),
	          0.0);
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

uvec4 assemble_block(uint blockmode, uint color_endpoint_mode, uint partition_count, uint partition_index, uvec4 ep_ise, uvec4 wt_ise)
{
	uvec4 phy_blk = uvec4(0, 0, 0, 0);
	// weights ise
	phy_blk.w |= reverse_byte(wt_ise.x & 0xFF) << 24;
	phy_blk.w |= reverse_byte((wt_ise.x >> 8) & 0xFF) << 16;
	phy_blk.w |= reverse_byte((wt_ise.x >> 16) & 0xFF) << 8;
	phy_blk.w |= reverse_byte((wt_ise.x >> 24) & 0xFF);

	phy_blk.z |= reverse_byte(wt_ise.y & 0xFF) << 24;
	phy_blk.z |= reverse_byte((wt_ise.y >> 8) & 0xFF) << 16;
	phy_blk.z |= reverse_byte((wt_ise.y >> 16) & 0xFF) << 8;
	phy_blk.z |= reverse_byte((wt_ise.y >> 24) & 0xFF);

	phy_blk.y |= reverse_byte(wt_ise.z & 0xFF) << 24;
	phy_blk.y |= reverse_byte((wt_ise.z >> 8) & 0xFF) << 16;
	phy_blk.y |= reverse_byte((wt_ise.z >> 16) & 0xFF) << 8;
	phy_blk.y |= reverse_byte((wt_ise.z >> 24) & 0xFF);

	// blockmode & partition count
	phy_blk.x = blockmode; // blockmode is 11 bit

	//if (partition_count > 1)
	//{
	//	uint endpoint_offset = 29;
	//	uint cem_bits = 6;
	//	uint bitpos = 13;
	//	orbits8_ptr(phy_blk, bitpos, partition_count - 1, 2);
	//	orbits8_ptr(phy_blk, bitpos, partition_index & 63, 6);
	//	orbits8_ptr(phy_blk, bitpos, partition_index >> 6, 4);
	//  ...
	//}

	// cem: color_endpoint_mode is 4 bit
	phy_blk.x |= (color_endpoint_mode & 0xFu) << 13;

	// endpoints start from ( multi_part ? bits 29 : bits 17 )
	phy_blk.x |= (ep_ise.x & 0x7FFF) << 17;
	phy_blk.y = ((ep_ise.x >> 15) & 0x1FFFF);
	phy_blk.y |= (ep_ise.y & 0x7FFF) << 17;
	phy_blk.z |= ((ep_ise.y >> 15) & 0x1FFFF);

	return phy_blk;

}

uint assemble_blockmode(uint weight_quantmethod)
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

	uint d = 0;  // dual plane

	// more details from "Table C.2.7 - Weight Range Encodings"	
	uint h = (weight_quantmethod < 6) ? 0 : 1;	// "a precision bit H"
	uint r = (weight_quantmethod % 6) + 2;		// "The weight ranges are encoded using a 3 bit value R"

	// block mode
	uint blockmode = (r >> 1) & 0x3;
	blockmode |= (r & 0x1) << 4;
	blockmode |= (a & 0x3) << 5;
	blockmode |= (b & 0x3) << 7;
	blockmode |= h << 9;
	blockmode |= d << 10;
	return blockmode;
}

uvec4 endpoint_ise(vec4 ep0, vec4 ep1, uint endpoint_quantmethod)
{
	uint ep_quantized[8];
	encode_hdr_endpoints(ep0, ep1, ep_quantized);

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

// float → 16-bit ASTC LNS (astcenc float_to_lns scalar).
float float_to_lns(float a)
{
	if (!(a > (1.0 / 67108864.0)))
		return 0.0;
	if (a >= 65536.0)
		return 65535.0;

	int expv;
	float mant = frexp(a, expv);

	float aval;
	int e;
	if (expv < -13)
	{
		aval = a * 33554432.0;
		e = 0;
	}
	else
	{
		aval = (mant - 0.5) * 4096.0;
		e = expv + 14;
	}

	if (aval < 384.0)
		aval = aval * (4.0 / 3.0);
	else if (aval <= 1408.0)
		aval = aval + 128.0;
	else
		aval = (aval + 512.0) * (4.0 / 5.0);

	return aval + float(e) * 2048.0 + 1.0;
}

vec4 float_to_lns4(vec4 c)
{
	return vec4(float_to_lns(c.r), float_to_lns(c.g), float_to_lns(c.b), 0.0);
}

uint float_to_fp16(float f)
{
	return packHalf2x16(vec2(f, 0.0)) & 0xFFFFu;
}

// HDR void-extent / constant-color (coords = all 1s). Colors are IEEE FP16.
uvec4 pack_void_extent_hdr(vec4 color)
{
	uint r16 = float_to_fp16(color.r);
	uint g16 = float_to_fp16(color.g);
	uint b16 = float_to_fp16(color.b);
	uint a16 = float_to_fp16(1.0);
	// bytes: FC FF FF FF | FF FF FF FF | r g | b a
	return uvec4(0xFFFFFFFCu, 0xFFFFFFFFu, r16 | (g16 << 16), b16 | (a16 << 16));
}

bool block_is_constant_float(vec4 texels_f[BLOCK_SIZE], out vec4 color)
{
	vec4 c0 = texels_f[0];
	for (int i = 1; i < BLOCK_SIZE; ++i)
	{
		vec4 d = abs(texels_f[i] - c0);
		if (d.r > 1e-6 || d.g > 1e-6 || d.b > 1e-6)
			return false;
	}
	color = vec4(c0.rgb, 1.0);
	return true;
}

uvec4 encode_block(vec4 texels_lns[BLOCK_SIZE], vec4 texels_f[BLOCK_SIZE])
{
	vec4 solid;
	if (block_is_constant_float(texels_f, solid))
		return pack_void_extent_hdr(solid);

	vec4 ep0, ep1;
	principal_component_analysis(texels_lns, ep0, ep1);

	// QUANT_12 weights + QUANT_256 endpoints (same bit budget as LDR RGB niepp)
	uvec4 best_blockmode = uvec4(QUANT_12, QUANT_256, 12, 7);

	uint weight_quantmethod = best_blockmode.x;
	uint endpoint_quantmethod = best_blockmode.y;
	uint weight_range = best_blockmode.z;

	uint ep_quantized[8];
	encode_hdr_endpoints(ep0, ep1, ep_quantized);
	vec4 ep0q, ep1q;
	decode_hdr_endpoints(ep_quantized, ep0q, ep1q);

	uint blockmode = assemble_blockmode(weight_quantmethod);

	uvec4 ep_ise = uvec4(0u);
	bise_endpoints(ep_quantized, int(endpoint_quantmethod), ep_ise);

	uvec4 wt_ise = weight_ise(texels_lns, weight_range - 1, ep0q, ep1q, weight_quantmethod);

	return assemble_block(blockmode, CEM_HDR_RGB, 1, 0, ep_ise, wt_ise);
}



void main()
{
    uint bx = gl_GlobalInvocationID.x;
    uint by = gl_GlobalInvocationID.y;
    if (bx >= u.blocksX) return;
    uint blocksY = (u.height + uint(DIM) - 1u) / uint(DIM);
    if (by >= blocksY) return;

    vec4 texels_f[BLOCK_SIZE];
    vec4 texels_lns[BLOCK_SIZE];
    for (int k = 0; k < BLOCK_SIZE; ++k)
    {
        int y = k / DIM;
        int x = k - y * DIM;
        ivec2 pixelPos = ivec2(int(bx) * DIM + x, int(by) * DIM + y);
        pixelPos = clamp(pixelPos, ivec2(0), ivec2(int(u.width) - 1, int(u.height) - 1));
        vec4 s = texelFetch(uSrc, pixelPos, 0);
        // unsigned HDR — clamp negatives (BC6H UF style)
        s = max(s, vec4(0.0));
        texels_f[k] = s;
        texels_lns[k] = float_to_lns4(s);
    }
    uint blockID = by * u.blocksX + bx;
    blocks[blockID] = encode_block(texels_lns, texels_f);
}
)GLSL"
