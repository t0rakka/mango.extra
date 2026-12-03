R"GLSL(
#version 450
#extension GL_EXT_control_flow_attributes : require

/*
    ASTC arm compute: astcenc-style LDR RGB search for all 2D footprints.

    Candidates are 1 partition, 2 partitions (k-means ranked seeds) and
    1 partition with dual weight planes (one per RGB channel).
    Pass 0 (per block) sets up the candidates and writes their ideal weights and
    error terms to a record buffer.
    Pass 1 (per block, candidate and grid group) estimates every legal block mode
    in weight space and keeps a local top-N. Neighbouring invocations share the
    grid, so control flow is uniform.
    Pass 2 (per block) merges the local lists into the global top-N.
    Passes 3-4 counting-sort the ranked candidates by grid shape.
    Pass 5 (per ranked candidate, in shape order) runs the exact decode-emulated
    refinement: quantized weights -> least-squares endpoints -> ordered endpoint
    quantization -> per-weight realignment.
    Pass 6 keeps the lowest-error encoding per block.

    Tables (block modes, partition masks, quant/scramble tables) are generated on
    the host from ARM astc-encoder (Apache-2.0). See info/LICENSE-ASTC.md.
*/

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

#ifndef DIM_X
#define DIM_X 4
#endif
#ifndef DIM_Y
#define DIM_Y 4
#endif
#ifndef SIZE_INDEX
#define SIZE_INDEX 0
#endif
#ifndef PASS
#define PASS 0          // 0: setup, 1: grid sweep, 2: rank, 3: scan, 4: scatter, 5: refine, 6: select
#endif

#define NTEX (DIM_X * DIM_Y)
#define MASK_WORDS ((NTEX + 31) / 32)
#define MAX_GRID ((2 * NTEX) < 64 ? (2 * NTEX) : 64)
#define MAX_GRID_X (DIM_X < 12 ? DIM_X : 12)
#define MODES_PER_SIZE 1024
#define PART_STRIDE 8
#define MAX_PART_CAND 16
#ifndef MAX_TOP
#define MAX_TOP 16
#endif
#define MAX_GRIDS 128
#define DUAL_BASE 1000
#define DIM_INDEX(d) ((d) == 4 ? 0 : (d) == 5 ? 1 : (d) == 6 ? 2 : (d) == 8 ? 3 : (d) == 10 ? 4 : 5)
#define CEM_RGB_DIRECT 8u
#define CEM_RGB_DELTA 9u

layout(binding = 0) uniform sampler2D uSrc;

layout(std430, binding = 1) writeonly buffer Blocks
{
    uvec4 blocks[];
};

layout(std430, binding = 2) readonly buffer Tables
{
    uint mode_count[16];
    uvec4 modes[14 * MODES_PER_SIZE];   // x: mode bits, y: gw | gh << 8, z: wq | dual << 8, w: cq1 | cq2 << 8 | percentile << 16
    uint parts[14 * 1024 * PART_STRIDE];// mask words, [7] = valid flag
    uint w_unq[12 * 32];
    uint w_scr[12 * 32];
    uint c_unq[17 * 512];
    uint c_scr[17 * 256];
    uint trits[243];
    uint quints[125];
    float pinv[6 * 13 * 144];           // [dim index][grid size] m x d least-squares infill inverse
    uint grid_count[32];                // [size][planes - 1]
    uvec2 grids[14 * 2 * MAX_GRIDS];    // x: first mode | mode count << 16, y: gw | gh << 8 | min mode percentile << 16
    float ginv[6 * 13 * 144];           // [dim index][grid size] m x m inverse 1D infill Gram matrix
} tb;

layout(std430, binding = 3) buffer Debug
{
    float dbg[];
};

layout(std430, binding = 4) buffer Candidates
{
    uint cands[];       // [top slot][block]
};

struct Result
{
    uvec4 blk;
    float e;
};

layout(std430, binding = 5) buffer Results
{
    Result results[];   // [top slot][block]
};

// Per (slot, block) candidate record, field-major for coalescing: [slot][field][chunk block].
layout(std430, binding = 6) buffer Records
{
    uint recs[];
};

// Per (slot, grid group, rank) stage-1 estimate: x = error bits, y = mode index. [..][chunk block].
layout(std430, binding = 7) buffer Partial
{
    uvec2 partial[];
};

// Refine ordering: counting sort of ranked candidates by (candidate type, grid shape) so the
// lanes of a SIMD group refine the same grid shape. [0, NKEYS) counts, [NKEYS, 2 NKEYS) offsets,
// [2 NKEYS] total.
#define NKEYS 384
layout(std430, binding = 9) buffer Bins
{
    uint bins[];
};

layout(std430, binding = 10) buffer Order
{
    uint order[];       // sorted (rank * blockCount + block) items
};

layout(push_constant) uniform Push
{
    uint width;
    uint height;
    uint blocksX;
    uint effort;
    uint ntop;
    uint blockBase;     // first block of this chunk
    uint blockCount;    // blocks in this chunk
    uint groups;        // grid groups per slot in the sweep pass
    uint slots;         // candidate slots per block
} u;

#define F_KIND 0
#define F_EPERP 1
#define F_PLW 2
#define F_PN 5
#define F_SHAPE 7
#define F_EPERR 8
#define F_MASK 25
#define F_WID (F_MASK + MASK_WORDS)
#define REC_WORDS (F_WID + NTEX)
#define KIND_NONE 0xFFFFFFFFu

const uint WLEVELS[12] = uint[12](2u, 3u, 4u, 5u, 6u, 8u, 10u, 12u, 16u, 20u, 24u, 32u);
const uint BTQ_BITS[21]   = uint[21](1u,0u,2u,0u,1u,3u,1u,2u,4u,2u,3u,5u,3u,4u,6u,4u,5u,7u,5u,6u,8u);
const uint BTQ_TRITS[21]  = uint[21](0u,1u,0u,0u,1u,0u,0u,1u,0u,0u,1u,0u,0u,1u,0u,0u,1u,0u,0u,1u,0u);
const uint BTQ_QUINTS[21] = uint[21](0u,0u,0u,1u,0u,0u,1u,0u,0u,1u,0u,0u,1u,0u,0u,1u,0u,0u,1u,0u,0u);

// ---------------------------------------------------------------------------
// Per-invocation state
// ---------------------------------------------------------------------------

uint texp[NTEX];        // RGB8 packed

vec3 texc(int t)
{
    uint v = texp[t];
    return vec3(float(v & 255u), float((v >> 8) & 255u), float(v >> 16));
}

// candidate: partitioning / planes
int pcount;
int nplanes;
int ccs;                // channel on plane 1, or -1
uint pmask[MASK_WORDS];
float wid[2 * NTEX];    // ideal weight per plane and texel

uint recSlot;           // sweep pass: record being read
uint recLi;

uint rec_index(uint slot, uint field, uint li)
{
    return (slot * uint(REC_WORDS) + field) * u.blockCount + li;
}

#if PASS == 1
float getW(int t, int pl)
{
    uint v = recs[rec_index(recSlot, uint(F_WID + t), recLi)];
    return float((v >> uint(pl * 16)) & 0xFFFFu) * (1.0 / 65535.0);
}
#else
float getW(int t, int pl)
{
    return wid[pl * NTEX + t];
}
#endif
float plw[4];           // squared line length per plane * 2 + partition
vec3 pe0[2];
vec3 pe1[2];
float pn[2];
float eperp;

// weight grid
int gW;
int gH;
int ax_j[DIM_X];
int ax_f[DIM_X];
int ay_j[DIM_Y];
int ay_f[DIM_Y];
uint gx_range[DIM_X];   // texel x range influenced by grid column: x0 | x1 << 8
uint gy_range[DIM_Y];
float g[MAX_GRID];
#define GV(j) g[j]
float gcx[DIM_X];
float gcy[DIM_Y];
float glw[2];
float edecim;

// working encoding
uint qi[MAX_GRID];      // plane p, grid point j at p * gW * gH + j
int wu[MAX_GRID];       // unquantized qi (0..64)
uint Sp[NTEX];          // unrounded infill sum (0..1024) per texel: plane 0 | plane 1 << 16

int getS(int t, int pl)
{
    return int((Sp[t] >> uint(pl * 16)) & 0xFFFFu);
}

int getP(int t, int pl)
{
    return (getS(t, pl) + 8) >> 4;
}

void setS(int t, int pl, int v)
{
    uint sh = uint(pl * 16);
    Sp[t] = (Sp[t] & ~(0xFFFFu << sh)) | (uint(v) << sh);
}
ivec3 q0[2];            // decoded endpoints
ivec3 q1[2];
ivec3 r0[2];            // stored (unquantized) endpoint values
ivec3 r1[2];
uint cemSel;

// best encoding
float bestE;
uint bestMode;
int bestSeed;
int bestPc;
int bestPlanes;
int bestCcs;
uint bestCq;
uint bestWq;
int bestGridN;
uint bestQi[MAX_GRID];
ivec3 bestR0[2];
ivec3 bestR1[2];
uint bestCem;

uint encVals[MAX_GRID];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

int partOf(int t)
{
    return int((pmask[t >> 5] >> uint(t & 31)) & 1u);
}

// Weight unquantization (astcenc), 4 levels per word: [quant][level / 4].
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

uint quant_weight(float v, uint wq)
{
    uint levels = WLEVELS[wq];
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

int quant_color(uint cq, float v)
{
    v = clamp(v, 0.0, 255.0);
    int iv = int(v + 0.5);
    int idx = iv * 2 + ((v - float(iv)) >= -0.1 ? 1 : 0);
    return int(tb.c_unq[(cq - 4u) * 512u + uint(idx)]);
}

ivec3 quant_color3(uint cq, vec3 v)
{
    return ivec3(quant_color(cq, v.x), quant_color(cq, v.y), quant_color(cq, v.z));
}

// astcenc quantize_rgb: nudge apart until the sum ordering (no blue contraction) holds.
void quantize_rgb(vec3 c0, vec3 c1, uint cq, out ivec3 a, out ivec3 b)
{
    for (int it = 0; it < 64; ++it)
    {
        a = quant_color3(cq, c0);
        b = quant_color3(cq, c1);
        if (a.x + a.y + a.z <= b.x + b.y + b.z)
            return;
        c0 -= vec3(0.2);
        c1 += vec3(0.2);
    }
    b = a;
}

int quant_color_int(uint cq, int v)
{
    return int(tb.c_unq[(cq - 4u) * 512u + uint(clamp(v, 0, 255)) * 2u + 1u]);
}

ivec3 quant_color3_int(uint cq, ivec3 v)
{
    return ivec3(quant_color_int(cq, v.x), quant_color_int(cq, v.y), quant_color_int(cq, v.z));
}

int hsum(ivec3 v)
{
    return v.x + v.y + v.z;
}

ivec3 uncontract(ivec3 c)
{
    return ivec3((c.x + c.z) >> 1, (c.y + c.z) >> 1, c.z);
}

// CEM 8 decode
void unpack_rgb(ivec3 v0, ivec3 v1, out ivec3 o0, out ivec3 o1)
{
    if (hsum(v0) > hsum(v1))
    {
        o0 = uncontract(v1);
        o1 = uncontract(v0);
    }
    else
    {
        o0 = v0;
        o1 = v1;
    }
}

// bit_transfer_signed(offset, base)
void bit_transfer_signed(inout ivec3 offs, inout ivec3 base)
{
    base = (base >> 1) | (offs & 0x80);
    offs = (offs >> 1) & 0x3F;
    offs -= ivec3(greaterThanEqual(offs, ivec3(0x20))) * 0x40;
}

// CEM 9 decode
void unpack_rgb_delta(ivec3 v0, ivec3 v1, out ivec3 o0, out ivec3 o1)
{
    ivec3 base = v0;
    ivec3 offs = v1;
    bit_transfer_signed(offs, base);
    int s = hsum(offs);
    ivec3 e0 = base;
    ivec3 e1 = base + offs;
    if (s < 0)
    {
        ivec3 t = uncontract(e0);
        e0 = uncontract(e1);
        e1 = t;
    }
    o0 = clamp(e0, ivec3(0), ivec3(255));
    o1 = clamp(e1, ivec3(0), ivec3(255));
}

ivec3 rtn3(vec3 v)
{
    return ivec3(floor(v + 0.5));
}

bool try_quantize_rgb_blue_contract(vec3 c0, vec3 c1, uint cq, out ivec3 v0, out ivec3 v1)
{
    c0 += c0 - vec3(c0.z);
    c1 += c1 - vec3(c1.z);
    v0 = ivec3(0);
    v1 = ivec3(0);
    if (any(lessThan(c0, vec3(0.0))) || any(greaterThan(c0, vec3(255.0))) ||
        any(lessThan(c1, vec3(0.0))) || any(greaterThan(c1, vec3(255.0))))
        return false;
    ivec3 a = quant_color3(cq, c0);
    ivec3 b = quant_color3(cq, c1);
    if (hsum(b) <= hsum(a))
        return false;
    v0 = b;
    v1 = a;
    return true;
}

bool try_quantize_delta_core(vec3 c0, vec3 c1, uint cq, bool want_bc, out ivec3 v0, out ivec3 v1)
{
    v0 = ivec3(0);
    v1 = ivec3(0);
    ivec3 a = rtn3(c0) << 1;
    ivec3 b0 = a & 0xFF;
    ivec3 b0e = quant_color3_int(cq, b0);
    ivec3 b = b0e | (a & 0x100);
    ivec3 d = (rtn3(c1) << 1) - b;
    if (any(greaterThan(d, ivec3(63))) || any(lessThan(d, ivec3(-64))))
        return false;
    d = (d & 0x7F) | ((b & 0x100) >> 1);
    ivec3 de = quant_color3_int(cq, d);
    if (any(notEqual((d ^ de) & 0xC0, ivec3(0))))
        return false;
    ivec3 base = b0e;
    ivec3 offs = de;
    bit_transfer_signed(offs, base);
    if (want_bc ? (hsum(offs) >= 0) : (hsum(offs) < 0))
        return false;
    ivec3 e = base + offs;
    if (any(lessThan(e, ivec3(0))) || any(greaterThan(e, ivec3(255))))
        return false;
    v0 = b0e;
    v1 = de;
    return true;
}

bool try_quantize_rgb_delta(vec3 c0, vec3 c1, uint cq, out ivec3 v0, out ivec3 v1)
{
    return try_quantize_delta_core(c0, c1, cq, false, v0, v1);
}

bool try_quantize_rgb_delta_blue_contract(vec3 c0, vec3 c1, uint cq, out ivec3 v0, out ivec3 v1)
{
    vec3 t0 = c1 + (c1 - vec3(c1.z));
    vec3 t1 = c0 + (c0 - vec3(c0.z));
    v0 = ivec3(0);
    v1 = ivec3(0);
    if (any(lessThan(t0, vec3(0.0))) || any(greaterThan(t0, vec3(255.0))) ||
        any(lessThan(t1, vec3(0.0))) || any(greaterThan(t1, vec3(255.0))))
        return false;
    return try_quantize_delta_core(t0, t1, cq, true, v0, v1);
}

float ep_error(vec3 c0, vec3 c1, ivec3 o0, ivec3 o1)
{
    vec3 a = vec3(o0) - c0;
    vec3 b = vec3(o1) - c1;
    return dot(a, a) + dot(b, b);
}

// Best CEM 8 encoding (direct or blue-contracted).
float encode_rgb(vec3 c0, vec3 c1, uint cq, out ivec3 v0, out ivec3 v1, out ivec3 o0, out ivec3 o1)
{
    quantize_rgb(c0, c1, cq, v0, v1);
    unpack_rgb(v0, v1, o0, o1);
    float best = ep_error(c0, c1, o0, o1);
    ivec3 a, b;
    if (cq < 20u && try_quantize_rgb_blue_contract(c0, c1, cq, a, b))
    {
        ivec3 u0, u1;
        unpack_rgb(a, b, u0, u1);
        float e = ep_error(c0, c1, u0, u1);
        if (e < best)
        {
            best = e;
            v0 = a; v1 = b; o0 = u0; o1 = u1;
        }
    }
    return best;
}

// Best CEM 9 encoding (base+offset, optionally blue-contracted); negative if not encodable.
float encode_rgb_delta(vec3 c0, vec3 c1, uint cq, out ivec3 v0, out ivec3 v1, out ivec3 o0, out ivec3 o1)
{
    float best = -1.0;
    v0 = ivec3(0); v1 = ivec3(0); o0 = ivec3(0); o1 = ivec3(0);
    if (cq > 18u)
        return best;
    ivec3 a, b, u0, u1;
    if (try_quantize_rgb_delta_blue_contract(c0, c1, cq, a, b))
    {
        unpack_rgb_delta(a, b, u0, u1);
        best = ep_error(c0, c1, u0, u1);
        v0 = a; v1 = b; o0 = u0; o1 = u1;
    }
    if (try_quantize_rgb_delta(c0, c1, cq, a, b))
    {
        unpack_rgb_delta(a, b, u0, u1);
        float e = ep_error(c0, c1, u0, u1);
        if (best < 0.0 || e < best)
        {
            best = e;
            v0 = a; v1 = b; o0 = u0; o1 = u1;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Weight grid infill (exact ASTC)
// ---------------------------------------------------------------------------

void setup_grid(int gw, int gh)
{
    gW = gw;
    gH = gh;
    const int Ds = (1024 + DIM_X / 2) / (DIM_X - 1);
    const int Dt = (1024 + DIM_Y / 2) / (DIM_Y - 1);
    for (int s = 0; s < DIM_X; ++s)
    {
        int gs = (Ds * s * (gw - 1) + 32) >> 6;
        ax_j[s] = gs >> 4;
        ax_f[s] = gs & 15;
    }
    for (int t = 0; t < DIM_Y; ++t)
    {
        int gt = (Dt * t * (gh - 1) + 32) >> 6;
        ay_j[t] = gt >> 4;
        ay_f[t] = gt & 15;
    }
    for (int j = 0; j < gw; ++j)
    {
        int x0 = DIM_X, x1 = -1;
        for (int s = 0; s < DIM_X; ++s)
            if (ax_j[s] == j || (ax_j[s] == j - 1 && ax_f[s] > 0)) { x0 = min(x0, s); x1 = max(x1, s); }
        gx_range[j] = uint(x0) | (uint(x1) << 8);
    }
    for (int j = 0; j < gh; ++j)
    {
        int y0 = DIM_Y, y1 = -1;
        for (int t = 0; t < DIM_Y; ++t)
            if (ay_j[t] == j || (ay_j[t] == j - 1 && ay_f[t] > 0)) { y0 = min(y0, t); y1 = max(y1, t); }
        gy_range[j] = uint(y0) | (uint(y1) << 8);
    }
}

void infill(int t, out ivec4 idx, out ivec4 f)
{
    int y = t / DIM_X;
    int x = t - y * DIM_X;
    int js = ax_j[x], fs = ax_f[x];
    int jt = ay_j[y], ft = ay_f[y];
    int v0 = js + jt * gW;
    int w11 = (fs * ft + 8) >> 4;
    int w10 = ft - w11;
    int w01 = fs - w11;
    int w00 = 16 - fs - ft + w11;
    int last = gW * gH - 1;
    idx = min(ivec4(v0, v0 + 1, v0 + gW, v0 + gW + 1), ivec4(last));
    f = ivec4(w00, w01, w10, w11);
}

// Least-squares projection of the ideal weights onto the grid, g = Py * W * Px^T
// (separable), plus the exact infill residual. Per-grid-point quantization
// sensitivity is the separable factor glw[plane] * gcx[jx] * gcy[jy].
#if PASS == 1
// Row pass W.Px^T depends only on the grid width; the sweep shares it across a width segment.
float tmpS[2 * DIM_Y * MAX_GRID_X];

void decimate_rows()
{
    uint px = uint((DIM_INDEX(DIM_X) * 13 + gW) * 144);
    for (int pl = 0; pl < nplanes; ++pl)
    {
        for (int jx = 0; jx < gW; ++jx)
        {
            float pr[DIM_X];
            for (int x = 0; x < DIM_X; ++x)
                pr[x] = tb.pinv[px + uint(jx * DIM_X + x)];
            for (int y = 0; y < DIM_Y; ++y)
            {
                float a = 0.0;
                for (int x = 0; x < DIM_X; ++x)
                    a += pr[x] * getW(y * DIM_X + x, pl);
                tmpS[pl * (DIM_Y * MAX_GRID_X) + y * MAX_GRID_X + jx] = a;
            }
        }
    }
}
#endif

void decimate_ls()
{
    int n = gW * gH;
    edecim = 0.0;

    for (int j = 0; j < gW; ++j) gcx[j] = 0.0;
    for (int j = 0; j < gH; ++j) gcy[j] = 0.0;
    for (int s = 0; s < DIM_X; ++s)
    {
        float f = float(ax_f[s]) * (1.0 / 16.0);
        gcx[ax_j[s]] += (1.0 - f) * (1.0 - f);
        if (ax_f[s] > 0) gcx[ax_j[s] + 1] += f * f;
    }
    for (int s = 0; s < DIM_Y; ++s)
    {
        float f = float(ay_f[s]) * (1.0 / 16.0);
        gcy[ay_j[s]] += (1.0 - f) * (1.0 - f);
        if (ay_f[s] > 0) gcy[ay_j[s] + 1] += f * f;
    }
    glw[0] = pcount == 1 ? plw[0] : (pn[0] * plw[0] + pn[1] * plw[1]) * (1.0 / float(NTEX));
    glw[1] = plw[2];

    if (gW == DIM_X && gH == DIM_Y)
    {
        for (int pl = 0; pl < nplanes; ++pl)
            for (int t = 0; t < NTEX; ++t)
                GV(pl * n + t) = getW(t, pl);
        return;
    }

    uint px = uint((DIM_INDEX(DIM_X) * 13 + gW) * 144);
    uint py = uint((DIM_INDEX(DIM_Y) * 13 + gH) * 144);

    for (int pl = 0; pl < nplanes; ++pl)
    {
        int go = pl * n;
        int to = pl * NTEX;

#if PASS == 1
#define TMP(i) tmpS[pl * (DIM_Y * MAX_GRID_X) + (i)]
#else
        float tmp[DIM_Y * MAX_GRID_X];
#define TMP(i) tmp[i]
        for (int jx = 0; jx < gW; ++jx)
        {
            float pr[DIM_X];
            for (int x = 0; x < DIM_X; ++x)
                pr[x] = tb.pinv[px + uint(jx * DIM_X + x)];
            for (int y = 0; y < DIM_Y; ++y)
            {
                float a = 0.0;
                for (int x = 0; x < DIM_X; ++x)
                    a += pr[x] * getW(y * DIM_X + x, pl);
                TMP(y * MAX_GRID_X + jx) = a;
            }
        }
#endif
        for (int jy = 0; jy < gH; ++jy)
        {
            float pc[DIM_Y];
            for (int y = 0; y < DIM_Y; ++y)
                pc[y] = tb.pinv[py + uint(jy * DIM_Y + y)];
            for (int jx = 0; jx < gW; ++jx)
            {
                float a = 0.0;
                for (int y = 0; y < DIM_Y; ++y)
                    a += pc[y] * TMP(y * MAX_GRID_X + jx);
                GV(go + jy * gW + jx) = clamp(a, 0.0, 1.0);
            }
        }

#if PASS != 5
        for (int y = 0; y < DIM_Y; ++y)
        {
            int ft = ay_f[y];
            int r0 = go + ay_j[y] * gW;
            int r1 = go + min(ay_j[y] + 1, gH - 1) * gW;
            for (int x = 0; x < DIM_X; ++x)
            {
                int fs = ax_f[x];
                int c0 = ax_j[x];
                int c1 = min(c0 + 1, gW - 1);
                int w11 = (fs * ft + 8) >> 4;
                float v = float(16 - fs - ft + w11) * GV(r0 + c0) + float(fs - w11) * GV(r0 + c1) +
                          float(ft - w11) * GV(r1 + c0) + float(w11) * GV(r1 + c1);
                int t = y * DIM_X + x;
                float e = getW(t, pl) - v * (1.0 / 16.0);
                edecim += plw[pl * 2 + partOf(t)] * e * e;
            }
        }
#endif
    }
}

// ---------------------------------------------------------------------------
// Candidates
// ---------------------------------------------------------------------------

vec3 principal_direction(mat3 C, vec3 start)
{
    vec3 dir = start;
    float dl = dot(dir, dir);
    dir = dl > 1e-12 ? dir * inversesqrt(dl) : vec3(0.57735);
    for (int it = 0; it < 8; ++it)
    {
        vec3 nd = C * dir;
        float l = dot(nd, nd);
        if (l < 1e-12) break;
        dir = nd * inversesqrt(l);
    }
    if (dir.x + dir.y + dir.z < 0.0)
        dir = -dir;
    return dir;
}

void setup_partitioning(int seed)
{
    nplanes = 1;
    ccs = -1;
    if (seed < 0)
    {
        pcount = 1;
        for (int k = 0; k < MASK_WORDS; ++k)
            pmask[k] = 0u;
    }
    else
    {
        pcount = 2;
        uint base = (uint(SIZE_INDEX) * 1024u + uint(seed)) * uint(PART_STRIDE);
        for (int k = 0; k < MASK_WORDS; ++k)
            pmask[k] = tb.parts[base + uint(k)];
    }

    eperp = 0.0;
    for (int p = 0; p < pcount; ++p)
    {
        vec3 mean = vec3(0.0);
        float cnt = 0.0;
        for (int t = 0; t < NTEX; ++t)
        {
            if (partOf(t) != p) continue;
            mean += texc(t);
            cnt += 1.0;
        }
        pn[p] = cnt;
        if (cnt == 0.0)
        {
            pe0[p] = vec3(0.0);
            pe1[p] = vec3(0.0);
            continue;
        }
        mean /= cnt;

        mat3 C = mat3(0.0);
        for (int t = 0; t < NTEX; ++t)
        {
            if (partOf(t) != p) continue;
            vec3 d = texc(t) - mean;
            C += outerProduct(d, d);
        }
        vec3 dir = principal_direction(C, vec3(C[0][0], C[1][1], C[2][2]));

        float tmin = 1e30, tmax = -1e30;
        for (int t = 0; t < NTEX; ++t)
        {
            if (partOf(t) != p) continue;
            float s = dot(texc(t) - mean, dir);
            tmin = min(tmin, s);
            tmax = max(tmax, s);
        }
        float range = tmax - tmin;
        float lsq = range * range;
        for (int t = 0; t < NTEX; ++t)
        {
            if (partOf(t) != p) continue;
            vec3 d = texc(t) - mean;
            float s = dot(d, dir);
            wid[t] = range > 1e-6 ? (s - tmin) / range : 0.0;
            eperp += max(dot(d, d) - s * s, 0.0);
        }
        plw[p] = lsq;
        pe0[p] = mean + dir * tmin;
        pe1[p] = mean + dir * tmax;
    }
}

// One partition, channel ch on its own weight plane.
void setup_dual(int ch)
{
    pcount = 1;
    nplanes = 2;
    ccs = ch;
    for (int k = 0; k < MASK_WORDS; ++k)
        pmask[k] = 0u;
    pn[0] = float(NTEX);

    vec3 sel = vec3(1.0);
    sel[ch] = 0.0;

    vec3 mean = vec3(0.0);
    for (int t = 0; t < NTEX; ++t)
        mean += texc(t);
    mean /= float(NTEX);

    mat3 C = mat3(0.0);
    float cmin = 1e30, cmax = -1e30;
    for (int t = 0; t < NTEX; ++t)
    {
        vec3 d = (texc(t) - mean) * sel;
        C += outerProduct(d, d);
        cmin = min(cmin, texc(t)[ch]);
        cmax = max(cmax, texc(t)[ch]);
    }
    vec3 dir = principal_direction(C, vec3(C[0][0], C[1][1], C[2][2]) * sel);
    dir *= sel;

    float tmin = 1e30, tmax = -1e30;
    for (int t = 0; t < NTEX; ++t)
    {
        float s = dot(texc(t) - mean, dir);
        tmin = min(tmin, s);
        tmax = max(tmax, s);
    }
    float range = tmax - tmin;
    float crange = cmax - cmin;
    eperp = 0.0;
    for (int t = 0; t < NTEX; ++t)
    {
        vec3 d = (texc(t) - mean) * sel;
        float s = dot(d, dir);
        wid[t] = range > 1e-6 ? (s - tmin) / range : 0.0;
        wid[NTEX + t] = crange > 1e-6 ? (texc(t)[ch] - cmin) / crange : 0.0;
        eperp += max(dot(d, d) - s * s, 0.0);
    }
    plw[0] = range * range;
    plw[2] = crange * crange;
    pe0[0] = mean + dir * tmin;
    pe1[0] = mean + dir * tmax;
    pe0[0][ch] = cmin;
    pe1[0][ch] = cmax;
}

void setup_candidate(int code, int seeds[MAX_PART_CAND])
{
    if (code >= DUAL_BASE)
        setup_dual(code - DUAL_BASE);
    else
        setup_partitioning(code == 0 ? -1 : seeds[code - 1]);
}

float endpoint_quant_err(uint cq)
{
    float e8 = 0.0;
    float e9 = 0.0;
    bool ok9 = true;
    for (int p = 0; p < pcount; ++p)
    {
        vec3 a = clamp(pe0[p], 0.0, 255.0);
        vec3 b = clamp(pe1[p], 0.0, 255.0);
        ivec3 v0, v1, o0, o1;
        e8 += pn[p] * (1.0 / 3.0) * encode_rgb(a, b, cq, v0, v1, o0, o1);
        float d = encode_rgb_delta(a, b, cq, v0, v1, o0, o1);
        ok9 = ok9 && d >= 0.0;
        e9 += pn[p] * (1.0 / 3.0) * max(d, 0.0);
    }
    return ok9 ? min(e8, e9) : e8;
}

// ---------------------------------------------------------------------------
// Exact evaluation
// ---------------------------------------------------------------------------

int texel_S(int t, int pl)
{
    ivec4 idx, f;
    infill(t, idx, f);
    int o = pl * gW * gH;
    return f.x * wu[o + idx.x] + f.y * wu[o + idx.y] + f.z * wu[o + idx.z] + f.w * wu[o + idx.w];
}

float texel_err(int t, int P0, int P1)
{
    int p = partOf(t);
    ivec3 Pv = ivec3(P0);
    if (ccs >= 0)
        Pv[ccs] = P1;
    ivec3 c = (q0[p] * 257 * (64 - Pv) + q1[p] * 257 * Pv + 32) >> 6;
    vec3 d = vec3(c) * (1.0 / 257.0) - texc(t);
    return dot(d, d);
}

float total_err()
{
    float e = 0.0;
    for (int t = 0; t < NTEX; ++t)
        e += texel_err(t, getP(t, 0), getP(t, 1));
    return e;
}

void compute_all_P(uint wq)
{
    for (int j = 0; j < nplanes * gW * gH; ++j)
        wu[j] = int(wunq(wq, qi[j]));
    for (int pl = 0; pl < nplanes; ++pl)
        for (int t = 0; t < NTEX; ++t)
            setS(t, pl, texel_S(t, pl));
}

void least_squares_plane(int pl, int p, out vec3 e0, out vec3 e1)
{
    float saa = 0.0, sab = 0.0, sbb = 0.0, cnt = 0.0;
    vec3 ra = vec3(0.0), rb = vec3(0.0), mean = vec3(0.0);
    for (int t = 0; t < NTEX; ++t)
    {
        if (partOf(t) != p) continue;
        float w = float(getP(t, pl)) * (1.0 / 64.0);
        float iw = 1.0 - w;
        saa += iw * iw;
        sab += iw * w;
        sbb += w * w;
        ra += iw * texc(t);
        rb += w * texc(t);
        mean += texc(t);
        cnt += 1.0;
    }
    mean /= max(cnt, 1.0);
    float det = saa * sbb - sab * sab;
    if (abs(det) < 1e-4 * max(saa * sbb, 1e-6))
    {
        e0 = mean;
        e1 = mean;
    }
    else
    {
        float inv = 1.0 / det;
        e0 = clamp((ra * sbb - rb * sab) * inv, 0.0, 255.0);
        e1 = clamp((rb * saa - ra * sab) * inv, 0.0, 255.0);
    }
}

void least_squares_endpoints(out vec3 e0[2], out vec3 e1[2])
{
    e0[1] = vec3(0.0);
    e1[1] = vec3(0.0);
    for (int p = 0; p < pcount; ++p)
        least_squares_plane(0, p, e0[p], e1[p]);
    if (ccs >= 0)
    {
        vec3 a, b;
        least_squares_plane(1, 0, a, b);
        e0[0][ccs] = a[ccs];
        e1[0][ccs] = b[ccs];
    }
}

void consider(float E, uint mode, int seed, uint cq, uint wq)
{
    if (E >= bestE) return;
    bestE = E;
    bestMode = mode;
    bestSeed = seed;
    bestPc = pcount;
    bestPlanes = nplanes;
    bestCcs = ccs;
    bestCq = cq;
    bestWq = wq;
    bestGridN = gW * gH;
    for (int j = 0; j < nplanes * gW * gH; ++j)
        bestQi[j] = qi[j];
    bestR0[0] = r0[0]; bestR0[1] = r0[1];
    bestR1[0] = r1[0]; bestR1[1] = r1[1];
    bestCem = cemSel;
}


// Infill weight (of 16) of grid point (jx, jy) on texel (x, y); x, y within the point's range.
int grid_factor(int x, int y, int jx, int jy)
{
    int fs = ax_f[x], ft = ay_f[y];
    int w11 = (fs * ft + 8) >> 4;
    bool dx = jx != ax_j[x];
    bool dy = jy != ay_j[y];
    return dx ? (dy ? w11 : fs - w11) : (dy ? ft - w11 : 16 - fs - ft + w11);
}

// One downhill +-1 step per quantized grid weight: the sign of the error gradient over the
// affected texels picks the direction, then the exact error decides.
bool realign_gradient(uint wq)
{
    bool changed = false;
    int levels = int(WLEVELS[wq]);
    int n = gW * gH;
    for (int pl = 0; pl < nplanes; ++pl)
    for (int jy = 0; jy < gH; ++jy)
    for (int jx = 0; jx < gW; ++jx)
    {
        int j = pl * n + jx + jy * gW;
        int x0 = int(gx_range[jx] & 255u), x1 = int(gx_range[jx] >> 8);
        int y0 = int(gy_range[jy] & 255u), y1 = int(gy_range[jy] >> 8);

        float eOld = 0.0;
        float grad = 0.0;
        for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
        {
            int t = x + y * DIM_X;
            int p = partOf(t);
            int c0 = getP(t, 0), c1 = getP(t, 1);
            ivec3 Pv = ivec3(c0);
            if (ccs >= 0)
                Pv[ccs] = c1;
            ivec3 c = (q0[p] * 257 * (64 - Pv) + q1[p] * 257 * Pv + 32) >> 6;
            vec3 d = vec3(c) * (1.0 / 257.0) - texc(t);
            eOld += dot(d, d);
            vec3 slope = vec3(q1[p] - q0[p]);
            vec3 sel = vec3(1.0);
            if (ccs >= 0)
            {
                sel = vec3(pl == 1 ? 0.0 : 1.0);
                sel[ccs] = pl == 1 ? 1.0 : 0.0;
            }
            grad += float(grid_factor(x, y, jx, jy)) * dot(d * slope, sel);
        }
        if (grad == 0.0) continue;
        int cand = int(qi[j]) + (grad > 0.0 ? -1 : 1);
        if (cand < 0 || cand >= levels) continue;

        int dw = int(wunq(wq, uint(cand))) - wu[j];
        float eNew = 0.0;
        for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
        {
            int t = x + y * DIM_X;
            int np = (getS(t, pl) + grid_factor(x, y, jx, jy) * dw + 8) >> 4;
            int c0 = getP(t, 0), c1 = getP(t, 1);
            eNew += texel_err(t, pl == 0 ? np : c0, pl == 1 ? np : c1);
        }
        if (eNew < eOld)
        {
            for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
            {
                int t = x + y * DIM_X;
                setS(t, pl, getS(t, pl) + grid_factor(x, y, jx, jy) * dw);
            }
            qi[j] = uint(cand);
            wu[j] += dw;
            changed = true;
        }
    }
    return changed;
}

// Try +-1 steps on each quantized grid weight, keeping exact error improvements.
void select_endpoints(vec3 e0[2], vec3 e1[2], uint cq)
{
    ivec3 a0[2], a1[2], d0[2], d1[2];
    bool ok9 = true;
    for (int p = 0; p < pcount; ++p)
    {
        encode_rgb(e0[p], e1[p], cq, r0[p], r1[p], q0[p], q1[p]);
        ok9 = ok9 && encode_rgb_delta(e0[p], e1[p], cq, a0[p], a1[p], d0[p], d1[p]) >= 0.0;
    }
    cemSel = CEM_RGB_DIRECT;
    if (!ok9)
        return;

    float e8 = total_err();
    ivec3 s0[2], s1[2], sr0[2], sr1[2];
    for (int p = 0; p < pcount; ++p)
    {
        s0[p] = q0[p]; s1[p] = q1[p]; sr0[p] = r0[p]; sr1[p] = r1[p];
        q0[p] = d0[p]; q1[p] = d1[p]; r0[p] = a0[p]; r1[p] = a1[p];
    }
    if (total_err() < e8)
    {
        cemSel = CEM_RGB_DELTA;
        return;
    }
    for (int p = 0; p < pcount; ++p)
    {
        q0[p] = s0[p]; q1[p] = s1[p]; r0[p] = sr0[p]; r1[p] = sr1[p];
    }
}

void refine_candidate(uint mode, int seed, uint cq, uint wq, int iters)
{
    int n = nplanes * gW * gH;
    for (int j = 0; j < n; ++j)
        qi[j] = quant_weight(GV(j), wq);
    compute_all_P(wq);

    // e0: skip weight realign (LS + ordered endpoints already carry most quality).
    uint eff = min(u.effort & 15u, 3u);
    int passes = (eff == 0u) ? 0 : (1 + int(eff) / 2);
#ifdef TUNE_NOREALIGN
    passes = 0;
#endif
#ifdef TUNE_REALIGN
    passes = 1 + int(eff) / 2;
#endif
    for (int it = 0; it < iters; ++it)
    {
        vec3 e0[2], e1[2];
        least_squares_endpoints(e0, e1);

        if (pcount == 1 && (e0[0].x + e0[0].y + e0[0].z) > (e1[0].x + e1[0].y + e1[0].z))
        {
            vec3 tmp = e0[0]; e0[0] = e1[0]; e1[0] = tmp;
            uint top = WLEVELS[wq] - 1u;
            for (int j = 0; j < n; ++j)
                qi[j] = top - qi[j];
            compute_all_P(wq);
        }

        select_endpoints(e0, e1, cq);
        consider(total_err(), mode, seed, cq, wq);

        bool any = false;
        for (int r = 0; r < passes; ++r)
        {
            if (!realign_gradient(wq)) break;
            any = true;
        }
        if (!any) break;
        consider(total_err(), mode, seed, cq, wq);
    }
}

// ---------------------------------------------------------------------------
// Partition candidate selection (k-means + mismatch ranking, astcenc style)
// ---------------------------------------------------------------------------

int find_partition_candidates(int K, out int seeds[MAX_PART_CAND])
{
    for (int i = 0; i < MAX_PART_CAND; ++i)
        seeds[i] = -1;
    if (K <= 0) return 0;

    vec3 mean = vec3(0.0);
    for (int t = 0; t < NTEX; ++t)
        mean += texc(t);
    mean /= float(NTEX);

    int i0 = 0;
    float dmax = -1.0;
    for (int t = 0; t < NTEX; ++t)
    {
        vec3 d = texc(t) - mean;
        float l = dot(d, d);
        if (l > dmax) { dmax = l; i0 = t; }
    }
    vec3 c0 = texc(i0);
    int i1 = 0;
    dmax = -1.0;
    for (int t = 0; t < NTEX; ++t)
    {
        vec3 d = texc(t) - c0;
        float l = dot(d, d);
        if (l > dmax) { dmax = l; i1 = t; }
    }
    vec3 c1 = texc(i1);
    if (dmax < 1e-6) return 0;

    uint amask[MASK_WORDS];
    for (int it = 0; it < 4; ++it)
    {
        for (int k = 0; k < MASK_WORDS; ++k)
            amask[k] = 0u;
        vec3 s0 = vec3(0.0), s1 = vec3(0.0);
        float n0 = 0.0, n1 = 0.0;
        for (int t = 0; t < NTEX; ++t)
        {
            vec3 d0 = texc(t) - c0;
            vec3 d1 = texc(t) - c1;
            if (dot(d1, d1) < dot(d0, d0))
            {
                amask[t >> 5] |= 1u << uint(t & 31);
                s1 += texc(t);
                n1 += 1.0;
            }
            else
            {
                s0 += texc(t);
                n0 += 1.0;
            }
        }
        if (n0 > 0.0) c0 = s0 / n0;
        if (n1 > 0.0) c1 = s1 / n1;
    }

    int mm[MAX_PART_CAND];
    int found = 0;
    for (int s = 0; s < 1024; ++s)
    {
        uint base = (uint(SIZE_INDEX) * 1024u + uint(s)) * uint(PART_STRIDE);
        if ((tb.parts[base + 7u] & 1u) == 0u) continue;
        int m = 0;
        for (int k = 0; k < MASK_WORDS; ++k)
            m += bitCount(amask[k] ^ tb.parts[base + uint(k)]);
        m = min(m, NTEX - m);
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

// ---------------------------------------------------------------------------
// Bit packing
// ---------------------------------------------------------------------------

void put_bits(inout uvec4 b, uint pos, uint value, uint n)
{
    if (n == 0u) return;
    value &= (n >= 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    uint w = pos >> 5;
    uint s = pos & 31u;
    if (w < 4u) b[w] |= value << s;
    if (s != 0u && s + n > 32u && w + 1u < 4u) b[w + 1u] |= value >> (32u - s);
}

uint encode_ise(uint q, uint count, inout uvec4 b, uint pos)
{
    uint bits = BTQ_BITS[q];
    uint mask = (1u << bits) - 1u;
    if (BTQ_TRITS[q] != 0u)
    {
        const uint TB[5] = uint[5](2u, 2u, 1u, 2u, 1u);
        const uint TS[5] = uint[5](0u, 2u, 4u, 5u, 7u);
        for (uint i = 0u; i < count; i += 5u)
        {
            uint tt[5];
            uint mm[5];
            for (uint k = 0u; k < 5u; ++k)
            {
                uint v = (i + k < count) ? encVals[i + k] : 0u;
                tt[k] = v >> bits;
                mm[k] = v & mask;
            }
            uint T = tb.trits[tt[4] * 81u + tt[3] * 27u + tt[2] * 9u + tt[1] * 3u + tt[0]];
            for (uint k = 0u; k < 5u; ++k)
            {
                if (i + k >= count) break;
                put_bits(b, pos, mm[k], bits); pos += bits;
                put_bits(b, pos, (T >> TS[k]) & ((1u << TB[k]) - 1u), TB[k]); pos += TB[k];
            }
        }
    }
    else if (BTQ_QUINTS[q] != 0u)
    {
        const uint QB[3] = uint[3](3u, 2u, 2u);
        const uint QS[3] = uint[3](0u, 3u, 5u);
        for (uint i = 0u; i < count; i += 3u)
        {
            uint qq[3];
            uint mm[3];
            for (uint k = 0u; k < 3u; ++k)
            {
                uint v = (i + k < count) ? encVals[i + k] : 0u;
                qq[k] = v >> bits;
                mm[k] = v & mask;
            }
            uint Q = tb.quints[qq[2] * 25u + qq[1] * 5u + qq[0]];
            for (uint k = 0u; k < 3u; ++k)
            {
                if (i + k >= count) break;
                put_bits(b, pos, mm[k], bits); pos += bits;
                put_bits(b, pos, (Q >> QS[k]) & ((1u << QB[k]) - 1u), QB[k]); pos += QB[k];
            }
        }
    }
    else
    {
        for (uint i = 0u; i < count; ++i)
        {
            put_bits(b, pos, encVals[i], bits);
            pos += bits;
        }
    }
    return pos;
}

uvec4 pack_best()
{
    uvec4 blk = uvec4(0u);
    put_bits(blk, 0u, bestMode, 11u);
    uint pos;
    if (bestPc == 1)
    {
        put_bits(blk, 11u, 0u, 2u);
        put_bits(blk, 13u, bestCem, 4u);
        pos = 17u;
    }
    else
    {
        put_bits(blk, 11u, 1u, 2u);
        put_bits(blk, 13u, uint(bestSeed), 10u);
        put_bits(blk, 23u, bestCem << 2, 6u);
        pos = 29u;
    }

    uint cbase = (bestCq - 4u) * 256u;
    for (int p = 0; p < bestPc; ++p)
    {
        uint o = uint(p) * 6u;
        encVals[o + 0u] = tb.c_scr[cbase + uint(bestR0[p].x)];
        encVals[o + 1u] = tb.c_scr[cbase + uint(bestR1[p].x)];
        encVals[o + 2u] = tb.c_scr[cbase + uint(bestR0[p].y)];
        encVals[o + 3u] = tb.c_scr[cbase + uint(bestR1[p].y)];
        encVals[o + 4u] = tb.c_scr[cbase + uint(bestR0[p].z)];
        encVals[o + 5u] = tb.c_scr[cbase + uint(bestR1[p].z)];
    }
    encode_ise(bestCq, uint(bestPc) * 6u, blk, pos);

    uint count = uint(bestGridN * bestPlanes);
    for (int j = 0; j < bestGridN; ++j)
        for (int pl = 0; pl < bestPlanes; ++pl)
            encVals[j * bestPlanes + pl] = tb.w_scr[bestWq * 32u + bestQi[pl * bestGridN + j]];
    uvec4 wb = uvec4(0u);
    uint wbits = encode_ise(bestWq, count, wb, 0u);
    blk |= uvec4(bitfieldReverse(wb.w), bitfieldReverse(wb.z), bitfieldReverse(wb.y), bitfieldReverse(wb.x));

    if (bestPlanes == 2)
        put_bits(blk, 128u - wbits - 2u, uint(bestCcs), 2u);
    return blk;
}

// ---------------------------------------------------------------------------

void load_block(uint bx, uint by)
{
    for (int k = 0; k < NTEX; ++k)
    {
        int y = k / DIM_X;
        int x = k - y * DIM_X;
        ivec2 pp = ivec2(int(bx) * DIM_X + x, int(by) * DIM_Y + y);
        pp = clamp(pp, ivec2(0), ivec2(int(u.width) - 1, int(u.height) - 1));
        uvec3 c = uvec3(clamp(texelFetch(uSrc, pp, 0).rgb, 0.0, 1.0) * 255.0 + 0.5);
        texp[k] = c.r | (c.g << 8) | (c.b << 16);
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

bool block_is_constant(out uint rgb8)
{
    uint c0 = texp[0];
    for (int i = 1; i < NTEX; ++i)
        if (texp[i] != c0)
            return false;
    rgb8 = c0;
    return true;
}

// Candidate word: 0 = 1 partition, 1 + seed = 2 partitions, 0x800 | ch = dual plane; mode index << 12.
uint candidate_word(int code, int seeds[MAX_PART_CAND])
{
    if (code == 0) return 0u;
    if (code >= DUAL_BASE) return 0x800u | uint(code - DUAL_BASE);
    return 1u + uint(seeds[code - 1]);
}

uint mode_cq(uvec4 md)
{
    return (pcount == 1) ? (md.w & 255u) : ((md.w >> 8) & 255u);
}

void write_record(uint slot, uint li, uint kind)
{
    recs[rec_index(slot, F_KIND, li)] = kind;
    if (kind == KIND_NONE)
        return;
    recs[rec_index(slot, F_EPERP, li)] = floatBitsToUint(eperp);
    for (int k = 0; k < 3; ++k)
        recs[rec_index(slot, uint(F_PLW + k), li)] = floatBitsToUint(plw[k]);
    for (int k = 0; k < 2; ++k)
        recs[rec_index(slot, uint(F_PN + k), li)] = floatBitsToUint(pn[k]);
    recs[rec_index(slot, F_SHAPE, li)] = uint(pcount) | (uint(nplanes) << 4);
    for (int q = 0; q < 17; ++q)
        recs[rec_index(slot, uint(F_EPERR + q), li)] = floatBitsToUint(endpoint_quant_err(uint(q + 4)));
    for (int k = 0; k < MASK_WORDS; ++k)
        recs[rec_index(slot, uint(F_MASK + k), li)] = pmask[k];
    for (int t = 0; t < NTEX; ++t)
    {
        uint w0 = uint(clamp(wid[t], 0.0, 1.0) * 65535.0 + 0.5);
        uint w1 = nplanes == 2 ? uint(clamp(wid[NTEX + t], 0.0, 1.0) * 65535.0 + 0.5) : 0u;
        recs[rec_index(slot, uint(F_WID + t), li)] = w0 | (w1 << 16);
    }
}

uint partial_index(uint slot, uint group, uint rank, uint li)
{
    return ((slot * u.groups + group) * u.ntop + rank) * u.blockCount + li;
}

uint cand_key(uint cw)
{
    uvec4 md = tb.modes[uint(SIZE_INDEX) * uint(MODES_PER_SIZE) + (cw >> 12)];
    uint kind = cw & 0xFFFu;
    uint type = kind == 0u ? 0u : (kind >= 0x800u ? 1u : 2u);
    return type * 121u + ((md.y & 255u) - 2u) * 11u + (((md.y >> 8) & 255u) - 2u);
}

void main()
{
    uint effort = min(u.effort & 15u, 3u);
    const int KPART[4] = int[4](0, 2, 4, 8);
    uint mbase = uint(SIZE_INDEX) * uint(MODES_PER_SIZE);

#if PASS == 3
    // Scan: bin counts -> offsets; reset the counts for the next chunk.
    if (gl_GlobalInvocationID.x != 0u) return;
    uint sum = 0u;
    for (uint k = 0u; k < uint(NKEYS); ++k)
    {
        uint c = bins[k];
        bins[k] = 0u;
        bins[uint(NKEYS) + k] = sum;
        sum += c;
    }
    bins[2u * uint(NKEYS)] = sum;
    return;
    uint li = 0u;       // unreachable; keeps the shared tail below well-formed
#elif PASS == 4
    // Scatter ranked candidates into shape order.
    uint item = gl_GlobalInvocationID.x;
    if (item >= u.ntop * u.blockCount) return;
    uint cw = cands[item];
    if (cw == 0xFFFFFFFFu)
    {
        results[item].e = 1e30;
        return;
    }
    order[atomicAdd(bins[uint(NKEYS) + cand_key(cw)], 1u)] = item;
    return;
    uint li = 0u;
#elif PASS == 5
    // Refine one ranked candidate exactly.
#ifdef TUNE_DIRECT_REFINE
    // ntop==1: refine in candidate-buffer order (skip counting-sort).
    uint item = gl_GlobalInvocationID.x;
    if (item >= u.ntop * u.blockCount) return;
    uint li = item % u.blockCount;
#else
    // Shape-sorted order for better refine coherence when ntop>1.
    uint pos = gl_GlobalInvocationID.x;
    if (pos >= bins[2u * uint(NKEYS)]) return;
    uint item = order[pos];
    uint li = item % u.blockCount;
#endif
#else
    uint li = gl_GlobalInvocationID.x;
    if (li >= u.blockCount) return;
#endif
    uint blockID = u.blockBase + li;
    uint bx = blockID % u.blocksX;
    uint by = blockID / u.blocksX;

#if PASS == 0
    // Setup: candidate records. Slots: 0 = 1 partition, 1..KPART = 2-partition seeds, then dual plane.
    load_block(bx, by);
    {
        uint solidRgb;
        if (block_is_constant(solidRgb))
        {
            // Skip partition/dual setup — select pass emits void-extent.
            for (uint slot = 0u; slot < u.slots; ++slot)
                write_record(slot, li, KIND_NONE);
            return;
        }
    }
    int seeds[MAX_PART_CAND];
    int nseeds = find_partition_candidates(KPART[effort], seeds);

#ifdef TUNE_DUAL_ONLY
    if (effort == 0u)
    {
        int bestCh = 0;
        float bestPerp = 1e30;
        for (int ch = 0; ch < 3; ++ch)
        {
            setup_dual(ch);
            if (eperp < bestPerp)
            {
                bestPerp = eperp;
                bestCh = ch;
            }
        }
        if (bestCh != 2)
            setup_dual(bestCh);
        write_record(0u, li, 0x800u | uint(bestCh));
        return;
    }
#endif
    setup_partitioning(-1);
    write_record(0u, li, 0u);
    for (int k = 0; k < KPART[effort]; ++k)
    {
        uint slot = uint(1 + k);
        if (k < nseeds)
        {
            setup_partitioning(seeds[k]);
            write_record(slot, li, 1u + uint(seeds[k]));
        }
        else
            write_record(slot, li, KIND_NONE);
    }
    uint dslot = uint(1 + KPART[effort]);
    // Dual plane slots: e0/e1=1 (best channel), e2/e3=all 3.
    // TUNE_NODUAL drops dual at e0 for speed A/B (large PSNR hit on photos).
    const int KDUAL[4] = int[4](1, 1, 3, 3);
#ifdef TUNE_NODUAL
    int ndual = (effort == 0u) ? 0 : KDUAL[effort];
#else
    int ndual = KDUAL[effort];
#endif
    if (ndual == 1)
    {
        // Rank dual channels by setup eperp (plane fit residual); keep best.
        int bestCh = 0;
        float bestPerp = 1e30;
        for (int ch = 0; ch < 3; ++ch)
        {
            setup_dual(ch);
            if (eperp < bestPerp)
            {
                bestPerp = eperp;
                bestCh = ch;
            }
        }
        // Re-run only if the winner wasn't the last channel (already resident).
        if (bestCh != 2)
            setup_dual(bestCh);
        write_record(dslot, li, 0x800u | uint(bestCh));
    }
    else if (ndual >= 3)
    {
        for (int ch = 0; ch < 3; ++ch)
        {
            setup_dual(ch);
            write_record(dslot + uint(ch), li, 0x800u | uint(ch));
        }
    }

#elif PASS == 1
    // Sweep: one grid group of one candidate; keep the local top-N estimates.
    // astcenc block mode usage percentile cutoff (x10000), per effort.
    // e0: 9000 keeps common modes (~46 of 113) — big sweep win, ~0.1–0.3 dB hit vs 10000.
    const uint CUTOFF[4] = uint[4](9000u, 10000u, 10000u, 10000u);
    uint cutoff = CUTOFF[effort];
#ifdef TUNE_CUTOFF
    cutoff = TUNE_CUTOFF;
#endif
    uint slot = gl_GlobalInvocationID.z;
    uint group = gl_GlobalInvocationID.y;
    int maxTop = int(u.ntop);
    float topE[MAX_TOP];
    int topM[MAX_TOP];
    int ntop = 0;

    if (recs[rec_index(slot, F_KIND, li)] != KIND_NONE)
    {
        recSlot = slot;
        recLi = li;
        eperp = uintBitsToFloat(recs[rec_index(slot, F_EPERP, li)]);
        for (int k = 0; k < 3; ++k)
            plw[k] = uintBitsToFloat(recs[rec_index(slot, uint(F_PLW + k), li)]);
        for (int k = 0; k < 2; ++k)
            pn[k] = uintBitsToFloat(recs[rec_index(slot, uint(F_PN + k), li)]);
        uint shape = recs[rec_index(slot, F_SHAPE, li)];
        pcount = int(shape & 15u);
        nplanes = int(shape >> 4);
        for (int k = 0; k < MASK_WORDS; ++k)
            pmask[k] = recs[rec_index(slot, uint(F_MASK + k), li)];

        uint list = uint(SIZE_INDEX) * 2u + uint(nplanes - 1);
        uint ngrids = tb.grid_count[list];
        // groups==1: one thread walks every legal grid. Splitting one thread per
        // grid width re-read the mode list once per width; the block count already
        // fills the GPU. ASTC_ARM_GROUPS restores the split.
        uint segW = group + 2u;
        bool allWidths = (u.groups <= 1u);
        if (allWidths || segW <= uint(DIM_X))
        {
        int rowW = -1;
        for (uint gi = 0u; gi < ngrids; ++gi)
        {
            uvec2 gd = tb.grids[list * uint(MAX_GRIDS) + gi];
            uint gw = gd.y & 255u;
            if (!allWidths && gw != segW) continue;
            if ((gd.y >> 16) > cutoff) continue;
            uint gh = (gd.y >> 8) & 255u;
            if (gw > uint(DIM_X) || gh > uint(DIM_Y)) continue;
            setup_grid(int(gw), int(gh));
            if (rowW != int(gw))
            {
                decimate_rows();
                rowW = int(gw);
            }
            decimate_ls();
            float base = eperp + edecim;
            // Weight-quant and endpoint errors are >= 0, so a grid whose infill
            // residual already loses cannot host the winning mode.
            if (ntop == maxTop && base >= topE[0]) continue;
            uint m0 = gd.x & 0xFFFFu;
            uint m1 = m0 + (gd.x >> 16);

            // Weight quantization error for every quant level used by this grid, one pass over g.
            uint qmask = 0u;
            for (uint m = m0; m < m1; ++m)
            {
                uvec4 md = tb.modes[mbase + m];
                if ((md.w >> 16) <= cutoff)
                    qmask |= 1u << (md.z & 255u);
            }
            float eqL[12];
            [[unroll]] for (int q = 0; q < 12; ++q)
                eqL[q] = 0.0;
            for (int pl = 0; pl < nplanes; ++pl)
            {
                int j = pl * gW * gH;
                for (int jy = 0; jy < gH; ++jy)
                {
                    float rowL[12];
                    [[unroll]] for (int q = 0; q < 12; ++q)
                        rowL[q] = 0.0;
                    for (int jx = 0; jx < gW; ++jx, ++j)
                    {
                        float v = GV(j);
                        float c = gcx[jx];
                        [[unroll]] for (int q = 0; q < 12; ++q)
                        {
                            if ((qmask & (1u << q)) == 0u) continue;
                            float d = v - float(wunq(uint(q), uint(v * float(WLEVELS[q] - 1u) + 0.5))) * (1.0 / 64.0);
                            rowL[q] += c * d * d;
                        }
                    }
                    float wy = glw[pl] * gcy[jy];
                    [[unroll]] for (int q = 0; q < 12; ++q)
                        eqL[q] += wy * rowL[q];
                }
            }

            for (uint m = m0; m < m1; ++m)
            {
                uvec4 md = tb.modes[mbase + m];
                uint cq = mode_cq(md);
                if (cq == 255u || (md.w >> 16) > cutoff) continue;
                uint wq = md.z & 255u;
                float eq = 0.0;
                [[unroll]] for (int q = 0; q < 12; ++q)
                    eq = uint(q) == wq ? eqL[q] : eq;
                float E = base + eq + uintBitsToFloat(recs[rec_index(slot, F_EPERR + cq - 4u, li)]);

                if (ntop == maxTop && E >= topE[maxTop - 1]) continue;
                int pos = (ntop < maxTop) ? ntop : maxTop - 1;
                while (pos > 0 && topE[pos - 1] > E)
                {
                    topE[pos] = topE[pos - 1];
                    topM[pos] = topM[pos - 1];
                    --pos;
                }
                topE[pos] = E;
                topM[pos] = int(m);
                if (ntop < maxTop) ++ntop;
            }
        }
        }
    }
    for (int i = 0; i < maxTop; ++i)
        partial[partial_index(slot, group, uint(i), li)] = i < ntop ? uvec2(floatBitsToUint(topE[i]), uint(topM[i])) : uvec2(floatBitsToUint(1e30), 0u);

#elif PASS == 2
    // Rank: merge the sweep results into the global top-N candidate words.
    uint nslots = u.slots;
    int maxTop = int(u.ntop);
    float topE[MAX_TOP];
    uint topW[MAX_TOP];
    int ntop = 0;
    for (uint slot = 0u; slot < nslots; ++slot)
    {
        uint kind = recs[rec_index(slot, F_KIND, li)];
        if (kind == KIND_NONE) continue;
        for (uint group = 0u; group < u.groups; ++group)
            for (uint r = 0u; r < u.ntop; ++r)
            {
                uvec2 pe = partial[partial_index(slot, group, r, li)];
                float E = uintBitsToFloat(pe.x);
                if (E >= 1e30) break;
                if (ntop == maxTop && E >= topE[maxTop - 1]) break;
                int pos = (ntop < maxTop) ? ntop : maxTop - 1;
                while (pos > 0 && topE[pos - 1] > E)
                {
                    topE[pos] = topE[pos - 1];
                    topW[pos] = topW[pos - 1];
                    --pos;
                }
                topE[pos] = E;
                topW[pos] = kind | (pe.y << 12);
                if (ntop < maxTop) ++ntop;
            }
    }
    for (int i = 0; i < maxTop; ++i)
    {
        uint cw = i < ntop ? topW[i] : 0xFFFFFFFFu;
        cands[uint(i) * u.blockCount + li] = cw;
#ifndef TUNE_DIRECT_REFINE
        if (i < ntop)
            atomicAdd(bins[cand_key(cw)], 1u);
#endif
    }

#elif PASS == 5
    uint slot = item;
    uint cw = cands[slot];
    if (cw == 0xFFFFFFFFu)
    {
        results[slot].e = 1e30;
        return;
    }
    load_block(bx, by);
    uint kind = cw & 0xFFFu;
    int seed = -1;
    // Ideal weights and the plane fit were stored in pass 0. Reloading them
    // skips a second PCA / dual-plane fit (the whole setup pass's job).
    uint recSlotFound = 0u;
    for (uint s = 0u; s < u.slots; ++s)
    {
        if (recs[rec_index(s, F_KIND, li)] == kind)
        {
            recSlotFound = s;
            break;
        }
    }
    recSlot = recSlotFound;
    recLi = li;
    eperp = uintBitsToFloat(recs[rec_index(recSlot, F_EPERP, li)]);
    for (int k = 0; k < 3; ++k)
        plw[k] = uintBitsToFloat(recs[rec_index(recSlot, uint(F_PLW + k), li)]);
    for (int k = 0; k < 2; ++k)
        pn[k] = uintBitsToFloat(recs[rec_index(recSlot, uint(F_PN + k), li)]);
    uint shape = recs[rec_index(recSlot, F_SHAPE, li)];
    pcount = int(shape & 15u);
    nplanes = int(shape >> 4);
    for (int k = 0; k < MASK_WORDS; ++k)
        pmask[k] = recs[rec_index(recSlot, uint(F_MASK + k), li)];
    for (int t = 0; t < NTEX; ++t)
    {
        uint v = recs[rec_index(recSlot, uint(F_WID + t), li)];
        wid[t] = float(v & 0xFFFFu) * (1.0 / 65535.0);
        wid[NTEX + t] = float(v >> 16) * (1.0 / 65535.0);
    }
    if (kind >= 0x800u)
        ccs = int(kind & 3u);
    else
    {
        ccs = -1;
        seed = int(kind) - 1;
    }
    const int ITERS[4] = int[4](1, 2, 3, 3);
    uvec4 md = tb.modes[mbase + (cw >> 12)];
    bestE = 1e30;
    setup_grid(int(md.y & 255u), int(md.y >> 8));
    decimate_ls();
    refine_candidate(md.x, seed, mode_cq(md), md.z & 255u, ITERS[effort]);
    results[slot].blk = pack_best();
    results[slot].e = bestE;

#else
    // Select the best refined encoding (or LDR void-extent for solid blocks).
    load_block(bx, by);
    uint solidRgb;
    if (block_is_constant(solidRgb))
    {
        blocks[blockID] = pack_void_extent_ldr(
            solidRgb & 255u, (solidRgb >> 8) & 255u, solidRgb >> 16, 255u);
        if ((u.effort & 16u) != 0u)
            dbg[blockID] = 0.0;
        return;
    }
    float e = 1e30;
    uvec4 blk = uvec4(0u);
    for (uint i = 0u; i < u.ntop; ++i)
    {
        uint slot = i * u.blockCount + li;
        if (results[slot].e < e)
        {
            e = results[slot].e;
            blk = results[slot].blk;
        }
    }
    blocks[blockID] = blk;
    if ((u.effort & 16u) != 0u)
        dbg[blockID] = e;
#endif
}

)GLSL"
