// drafter_kernels.cu - kernels of the DFlash2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2), see docs/drafters-spec.md section 2.
//
// The drafter's matmuls run on k_df_gemv4 below (the draft block's matrices and the head, 4-bit) or the target's GEMV
// kernels (Q8_0: the context projections, whose windows are up to 16 rows); what is here is the rest: plain RMSNorm,
// the grouped dynamic causal conv, q/k norm + rope + KV cache writes, block attention over the draft KV cache, top-16
// of the head logits, and the candidate selector's chain walk.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "kernels.h"

#define WARP 32
// programmatic dependent launch, as in kernels.cu: every kernel starts with PDL_ENTRY, every launch allows overlap
#define PDL_ENTRY() do { asm volatile("griddepcontrol.launch_dependents;"); asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
template <typename... KA, typename... A>
static void launch(void (*k)(KA...), dim3 g, dim3 b, size_t smem, cudaStream_t st, A... a) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g; cfg.blockDim = b; cfg.stream = st; cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, (KA)a...);
}
#define DF_H 2048
#define DF_HD 128
#define DF_NQ 16
#define DF_NKV 2
#define DF_BLOCK 8
#define DF_TOPK 16
static_assert(DF_RING >= DF_WIN + DF_BLOCK + MAXT, "the draft K/V ring holds the window and the rows written ahead");
#define DF_EPS 1e-6f

static __device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
static __device__ float block_sum(float v) {   // blockDim.x multiple of 32, <= 1024
    __shared__ float tmp[32];
    __shared__ float res;
    v = warp_sum(v);
    int w = threadIdx.x / WARP, l = threadIdx.x % WARP;
    __syncthreads();
    if (l == 0) tmp[w] = v;
    __syncthreads();
    if (w == 0) {
        v = l < (int)(blockDim.x / WARP) ? tmp[l] : 0.f;
        v = warp_sum(v);
        if (l == 0) res = v;
    }
    __syncthreads();
    return res;
}

// int8 copy of a row for the target's GEMV (format of QX, see kernels.h); a full warp holds 32 consecutive columns
static __device__ __forceinline__ void quant32(float v, QX q, int64_t r, int cols, int c) {
    if (!q.q) return;
    float d = warp_max(fabsf(v)) / 127.f;
    int x = d > 0.f ? __float2int_rn(v / d) : 0;
    q.q[r * cols + c] = (int8_t)x;
    for (int o = 8; o; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);
    if ((c & 15) == 0) q.s[r * (cols / 16) + c / 16] = d * (float)x;
    if ((c & 31) == 0) q.d[r * (cols / 32) + c / 32] = d;
}

__constant__ int8_t df_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// rows of the target's token table (IQ4_NL, or Q8_0 with q8): out[r] = embed(ids[r])
__global__ void df_embed_k(const uint8_t *table, const int *ids, float *out, int q8) {
    PDL_ENTRY();
    int r = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x, i = c % 32;
    const int bb = q8 ? 34 : 18;
    const uint8_t *b = table + (int64_t)ids[r] * (DF_H / 32 * bb) + (c / 32) * bb;
    float d = __half2float(*(const __half *)b);
    if (q8) { out[r * DF_H + c] = d * (float)(int8_t)b[2 + i]; return; }
    uint8_t q = b[2 + (i % 16)];
    out[r * DF_H + c] = d * df_iq4nl[i < 16 ? (q & 0xF) : (q >> 4)];
}
static int df_embed_q8;
extern "C" void k_df_set_embed_q8(int q8) { df_embed_q8 = q8; }
extern "C" void k_df_embed(const uint8_t *table, const int *ids, float *out, int n, cudaStream_t st) {
    launch(df_embed_k, dim3(n, DF_H / 256), dim3(256), 0, st, table, ids, out, df_embed_q8);
}

// v = x (+ res); res_out = v (when given); out = v * rsqrt(mean(v^2) + eps) * w      (one block per row)
__global__ void df_rms_k(const float *x, int64_t ldx, const float *res, float *res_out, const float *w, float *out, int64_t ldo, QX xq) {
    PDL_ENTRY();
    int r = blockIdx.x;
    float v[DF_H / 256], ss = 0.f;
    for (int i = 0; i < DF_H / 256; i++) {
        int c = threadIdx.x + 256 * i;
        v[i] = x[r * ldx + c] + (res ? res[r * DF_H + c] : 0.f);
        ss += v[i] * v[i];
    }
    float rr = rsqrtf(block_sum(ss) / DF_H + DF_EPS);
    for (int i = 0; i < DF_H / 256; i++) {
        int c = threadIdx.x + 256 * i;
        if (res_out) res_out[r * DF_H + c] = v[i];
        out[r * ldo + c] = v[i] * rr * w[c];
        quant32(v[i] * rr * w[c], xq, r, DF_H, c);
    }
}
// xq: also write the int8 copy of out (rows of 2048) for the next GEMV, unless xq.q is NULL
extern "C" void k_df_rms(const float *x, int64_t ldx, const float *res, float *res_out, const float *w, float *out, int64_t ldo, int n,
                         QX xq, cudaStream_t st) {
    launch(df_rms_k, dim3(n), dim3(256), 0, st, x, ldx, res, res_out, w, out, ldo, xq);
}

// grouped dynamic causal conv over the 8 block rows (2 taps, groups of 16 channels):
// out[r,c] = (base[side,0,c] + d[r,side,0,g]) x[r,c] + [r % 8 >= 1] (base[side,1,c] + d[r,side,1,g]) x[r-1,c]
// one thread per element (block (row, 256 columns)): a latency-bound kernel, so as many loads in flight as possible
__global__ void df_conv_k(const float *x, const float *d, const float *base, int side, float *out, QX xq) {
    PDL_ENTRY();
    int r = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x, g = c / 16;
    float a = (base[side * 2 * DF_H + c] + d[r * 512 + side * 256 + g]) * x[r * DF_H + c];
    if (r % DF_BLOCK >= 1) a += (base[side * 2 * DF_H + DF_H + c] + d[r * 512 + side * 256 + 128 + g]) * x[(r - 1) * DF_H + c];
    out[r * DF_H + c] = a;
    quant32(a, xq, r, DF_H, c);
}
extern "C" void k_df_conv(const float *x, const float *d, const float *base, int side, float *out, int n, QX xq, cudaStream_t st) {
    launch(df_conv_k, dim3(n, DF_H / 256), dim3(256), 0, st, x, d, base, side, out, xq);
}

// output-side conv fused with the residual add and the next RMSNorm (one block per row):
// v = conv(x, d, base, side)[r] + res[r]; res_out[r] = v (when given); out[r] = rms(v) * w, int8 copy into xq
__global__ void df_conv_rms_k(const float *x, const float *d, const float *base, int side, const float *res, float *res_out, const float *w,
                              float *out, QX xq) {
    PDL_ENTRY();
    int r = blockIdx.x;
    float v[DF_H / 1024], ss = 0.f;
    for (int i = 0; i < DF_H / 1024; i++) {
        int c = threadIdx.x + 1024 * i, g = c / 16;
        float a = (base[side * 2 * DF_H + c] + d[r * 512 + side * 256 + g]) * x[r * DF_H + c];
        if (r % DF_BLOCK >= 1) a += (base[side * 2 * DF_H + DF_H + c] + d[r * 512 + side * 256 + 128 + g]) * x[(r - 1) * DF_H + c];
        v[i] = a + res[r * DF_H + c];
        ss += v[i] * v[i];
    }
    float rr = rsqrtf(block_sum(ss) / DF_H + DF_EPS);
    for (int i = 0; i < DF_H / 1024; i++) {
        int c = threadIdx.x + 1024 * i;
        if (res_out) res_out[r * DF_H + c] = v[i];
        out[r * DF_H + c] = v[i] * rr * w[c];
        quant32(v[i] * rr * w[c], xq, r, DF_H, c);
    }
}
extern "C" void k_df_conv_rms(const float *x, const float *d, const float *base, int side, const float *res, float *res_out, const float *w,
                              float *out, int n, QX xq, cudaStream_t st) {
    launch(df_conv_rms_k, dim3(n), dim3(1024), 0, st, x, d, base, side, res, res_out, w, out, xq);
}

// per-head RMSNorm and neox rope over the full 128 dims, then the K/V cache writes. Rows r = 0..n-1 sit at positions
// *pos + r. qkv rows: [q 16 x 128 | k 2 x 128 | v 2 x 128] (has_q) or [k | v]; q is normed + roped in place.
// Kc, Vc: bf16 [DF_RING][2][128] of this layer, by position mod DF_RING. One block per row, one warp per head (18 or 2 warps).
__global__ void df_qk_k(float *qkv, int ld, int has_q, const float *q_norm, const float *k_norm, const int *pos,
                        __nv_bfloat16 *Kc, __nv_bfloat16 *Vc) {
    PDL_ENTRY();
    int r = blockIdx.x, w = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int nh = has_q ? DF_NQ + DF_NKV : DF_NKV, p = *pos + r;
    if (w >= nh) return;
    int is_q = has_q && w < DF_NQ;
    float *x = qkv + (int64_t)r * ld + (has_q ? w * DF_HD : (w - (has_q ? DF_NQ : 0)) * DF_HD);
    const float *nw = is_q ? q_norm : k_norm;
    float v[4];
    for (int i = 0; i < 4; i++) v[i] = x[lane + 32 * i];
    float rr = rsqrtf(warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / DF_HD + DF_EPS);
    for (int i = 0; i < 4; i++) v[i] *= rr * nw[lane + 32 * i];
    // neox: dims j and j + 64 rotate by angle p * theta^(-2j/128), j < 64; lane holds j = lane, lane + 32 (and + 64)
    for (int i = 0; i < 2; i++) {
        int j = lane + 32 * i;
        float f = (float)p * powf(1e7f, -2.f * j / DF_HD), c = cosf(f), s = sinf(f);
        float a = v[i], b = v[i + 2];
        v[i] = a * c - b * s;
        v[i + 2] = b * c + a * s;
    }
    if (is_q) {
        for (int i = 0; i < 4; i++) x[lane + 32 * i] = v[i];
        return;
    }
    int kh = w - (has_q ? DF_NQ : 0);
    const float *vx = x + DF_NKV * DF_HD;   // v follows the k heads
    int64_t base = ((int64_t)(p % DF_RING) * DF_NKV + kh) * DF_HD + lane;
    for (int i = 0; i < 4; i++) {
        Kc[base + 32 * i] = __float2bfloat16(v[i]);
        Vc[base + 32 * i] = __float2bfloat16(vx[lane + 32 * i]);
    }
}
extern "C" void k_df_qk(float *qkv, int ld, int has_q, const float *q_norm, const float *k_norm, const int *pos, void *Kc, void *Vc, int n,
                        cudaStream_t st) {
    launch(df_qk_k, dim3(n), dim3((has_q ? DF_NQ + DF_NKV : DF_NKV) * WARP), 0, st, qkv, ld, has_q, q_norm, k_norm, pos,
           (__nv_bfloat16 *)Kc, (__nv_bfloat16 *)Vc);
}

// Block attention. Row r (position p + r) attends to keys max(0, p + r - 2047) .. p + r of the cache (the block's own
// K/V are written there by df_qk). Block (kv head, split of DF_SPLIT keys of the union window, row): K/V tiles of 32
// keys are staged in shared memory; warp = query head (the kv head's 8), lane = key for the scores, lane = dims for
// P.V. Partials (acc, max, sum) per (row, head, split) are merged by df_merge_k.
#define DF_SPLIT 64
#define DF_MAXSPLIT ((DF_WIN + DF_BLOCK) / DF_SPLIT + 2)
#define DF_KT 32
#define DF_ATT_SMEM ((8 * DF_HD + DF_KT * (DF_HD + 1) + DF_KT * DF_HD) * 4)
__device__ __forceinline__ int df_lo(int p) { return max(0, p - (DF_WIN - 1)); }
__global__ void __launch_bounds__(256) df_attn_k(const float *qkv, int ld, const __nv_bfloat16 *Kc, const __nv_bfloat16 *Vc,
                                                 const int *pos, float *part) {
    PDL_ENTRY();
    extern __shared__ float sm[];
    float *qs = sm, *ks = qs + 8 * DF_HD, *vs = ks + DF_KT * (DF_HD + 1);   // q [head][128], K/V tile
    int kh = blockIdx.x, sp = blockIdx.y, r = blockIdx.z, tid = threadIdx.x, w = tid / WARP, lane = tid % WARP;
    int p = *pos, lo = df_lo(p), k0 = lo + sp * DF_SPLIT;
    if (k0 >= p + DF_BLOCK) return;   // beyond the union window: df_merge_k does not read it
    int qp = p + r, rlo = max(0, qp - (DF_WIN - 1)), k1 = min(k0 + DF_SPLIT, qp + 1);
    for (int i = tid; i < 8 * DF_HD; i += 256) qs[i] = qkv[(int64_t)r * ld + (kh * 8 + i / DF_HD) * DF_HD + i % DF_HD] * rsqrtf((float)DF_HD);
    float mx = -1e30f, sum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    const float *q = qs + w * DF_HD;
    for (int kt = k0; kt < k1; kt += DF_KT) {
        __syncthreads();
        for (int i = tid; i < DF_KT * DF_HD / 8; i += 256) {   // coalesced 16 B (8 bf16) loads of the tile
            int key = i / (DF_HD / 8), c8 = i % (DF_HD / 8), k = kt + key;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = kk;
            if (k < k1) {
                int64_t base = ((int64_t)(k % DF_RING) * DF_NKV + kh) * (DF_HD / 8) + c8;
                kk = ((const uint4 *)Kc)[base];
                vv = ((const uint4 *)Vc)[base];
            }
            const __nv_bfloat162 *kb = (const __nv_bfloat162 *)&kk, *vb = (const __nv_bfloat162 *)&vv;
            float *kr = ks + key * (DF_HD + 1) + 8 * c8;
            float2 *vr = (float2 *)(vs + key * DF_HD + 8 * c8);
#pragma unroll
            for (int u = 0; u < 4; u++) {
                float2 kf = __bfloat1622float2(kb[u]);
                kr[2 * u] = kf.x; kr[2 * u + 1] = kf.y;
                vr[u] = __bfloat1622float2(vb[u]);
            }
        }
        __syncthreads();
        int k = kt + lane;
        bool ok = k < k1 && k >= rlo;
        const float *kr = ks + lane * (DF_HD + 1);
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll 8
        for (int d = 0; d < DF_HD; d += 4) { s0 += q[d] * kr[d]; s1 += q[d + 1] * kr[d + 1]; s2 += q[d + 2] * kr[d + 2]; s3 += q[d + 3] * kr[d + 3]; }
        float s = (s0 + s1) + (s2 + s3);
        float nm = fmaxf(mx, warp_max(ok ? s : -1e30f));
        float c = __expf(mx - nm), e = ok ? __expf(s - nm) : 0.f;
        sum = sum * c + warp_sum(e);
        mx = nm;
        for (int i = 0; i < 4; i++) acc[i] *= c;
#pragma unroll 8
        for (int key = 0; key < DF_KT; key++) {
            float pk = __shfl_sync(0xffffffff, e, key);
            for (int i = 0; i < 4; i++) acc[i] += pk * vs[key * DF_HD + lane + 32 * i];
        }
    }
    float *o = part + (((int64_t)r * DF_NQ + kh * 8 + w) * DF_MAXSPLIT + sp) * (DF_HD + 2);
    for (int i = 0; i < 4; i++) o[lane + 32 * i] = acc[i];
    if (lane == 0) { o[DF_HD] = mx; o[DF_HD + 1] = sum; }
}
// out[r][h*128 + d] = sum_s c_s acc_s[d] / sum_s c_s sum_s, c_s = exp(m_s - M), over the splits of the union window
__global__ void df_merge_k(const float *part, const int *pos, float *out, QX xq) {
    PDL_ENTRY();
    int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;   // 128 threads
    int p = *pos, lo = df_lo(p), S = (p + DF_BLOCK - lo + DF_SPLIT - 1) / DF_SPLIT;
    const float *pp = part + ((int64_t)r * DF_NQ + h) * DF_MAXSPLIT * (DF_HD + 2);
    float M = -1e30f;
    for (int s = 0; s < S; s++) M = fmaxf(M, pp[s * (DF_HD + 2) + DF_HD]);
    float num = 0.f, den = 0.f;
    for (int s = 0; s < S; s++) {
        float c = __expf(pp[s * (DF_HD + 2) + DF_HD] - M);
        num += c * pp[s * (DF_HD + 2) + d];
        den += c * pp[s * (DF_HD + 2) + DF_HD + 1];
    }
    out[(int64_t)r * DF_H + h * DF_HD + d] = num / den;
    quant32(num / den, xq, r, DF_H, h * DF_HD + d);
}
extern "C" void k_df_attention(const float *qkv, int ld, const void *Kc, const void *Vc, const int *pos, float *part, float *out, int n,
                               QX xq, cudaStream_t st) {
    static int init = 0;
    if (!init) { cudaFuncSetAttribute(df_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, DF_ATT_SMEM); init = 1; }
    launch(df_attn_k, dim3(dim3(DF_NKV, DF_MAXSPLIT, n)), dim3(256), DF_ATT_SMEM, st, qkv, ld,
           (const __nv_bfloat16 *)Kc, (const __nv_bfloat16 *)Vc, pos, part);
    launch(df_merge_k, dim3(dim3(n, DF_NQ)), dim3(DF_HD), 0, st, part, pos, out, xq);
}
extern "C" void k_df_attn_only(const float *qkv, int ld, const void *Kc, const void *Vc, const int *pos, float *part, int which, cudaStream_t st) {
    if (which == 1) launch(df_attn_k, dim3(dim3(DF_NKV, DF_MAXSPLIT, 8)), dim3(256), DF_ATT_SMEM, st, qkv, ld,
                           (const __nv_bfloat16 *)Kc, (const __nv_bfloat16 *)Vc, pos, part);
    else launch(df_merge_k, dim3(dim3(8, DF_NQ)), dim3(DF_HD), 0, st, part, pos, (float *)part + 1000000, QX{0, 0, 0});
}
extern "C" size_t df_part_floats(int n) { return (size_t)n * DF_NQ * DF_MAXSPLIT * (DF_HD + 2); }

// top-16 of each row of logits [n][vocab]: stage 1, per (row, chunk) the chunk's top-16 by 16 rounds of block argmax;
// stage 2 merges the chunks' candidates the same way. Ties -> lower id.
__device__ __forceinline__ void am(float &bv, int &bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}
__device__ void block_argmax(float &bv, int &bi) {   // result in every thread
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int o = 16; o; o >>= 1) am(bv, bi, __shfl_xor_sync(0xffffffff, bv, o), __shfl_xor_sync(0xffffffff, bi, o));
    int w = threadIdx.x / WARP, l = threadIdx.x % WARP;
    __syncthreads();
    if (l == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    bv = sv[0]; bi = si[0];
    for (int i = 1; i < (int)(blockDim.x / WARP); i++) am(bv, bi, sv[i], si[i]);
}
// stage 1: a thread keeps its (at most DF_PT) logits of the chunk sorted in registers; 16 rounds of block argmax over
// the threads' current heads, the winner pops its head (no rescans of memory)
#define DF_PT 8
__global__ void df_topk1_k(const float *logits, int vocab, const int *map, float *cv, int *ci) {
    PDL_ENTRY();
    int r = blockIdx.x, ch = blockIdx.y, per = (vocab + gridDim.y - 1) / gridDim.y, lo = ch * per, hi = min(vocab, lo + per);
    const float *l = logits + (int64_t)r * vocab;
    float v[DF_PT];
    int id[DF_PT], n = 0;
#pragma unroll
    for (int k = 0; k < DF_PT; k++) {
        int i = lo + threadIdx.x + k * blockDim.x;
        v[k] = -3e38f; id[k] = 0x7fffffff;
        if (i < hi && (!map || map[i] >= 0)) { v[k] = l[i]; id[k] = i; n++; }
    }
    // sort descending (value, then lower id first): small insertion sort in registers
#pragma unroll
    for (int a2 = 1; a2 < DF_PT; a2++)
#pragma unroll
        for (int b2 = a2; b2 > 0; b2--)
            if (v[b2] > v[b2 - 1] || (v[b2] == v[b2 - 1] && id[b2] < id[b2 - 1])) {
                float tv = v[b2]; v[b2] = v[b2 - 1]; v[b2 - 1] = tv;
                int ti = id[b2]; id[b2] = id[b2 - 1]; id[b2 - 1] = ti;
            }
    for (int k = 0; k < DF_TOPK; k++) {
        float bv = v[0];
        int bi = id[0];
        block_argmax(bv, bi);
        if (threadIdx.x == 0) { cv[((int64_t)r * gridDim.y + ch) * DF_TOPK + k] = bv; ci[((int64_t)r * gridDim.y + ch) * DF_TOPK + k] = bi; }
        if (id[0] == bi && bi != 0x7fffffff) {   // the winner pops its head
#pragma unroll
            for (int a2 = 0; a2 < DF_PT - 1; a2++) { v[a2] = v[a2 + 1]; id[a2] = id[a2 + 1]; }
            v[DF_PT - 1] = -3e38f; id[DF_PT - 1] = 0x7fffffff;
        }
        __syncthreads();
    }
}
// stage 2: the chunks' candidates (at most DF_PT2 per thread) the same way, kept sorted in registers
#define DF_PT2 4
__global__ void df_topk2_k(const float *cv, const int *ci, float *val, int *idx, const int *map, int nch) {
    PDL_ENTRY();
    int r = blockIdx.x;
    const float *cvr = cv + (int64_t)r * nch * DF_TOPK;
    const int *cir = ci + (int64_t)r * nch * DF_TOPK;
    float v[DF_PT2];
    int id[DF_PT2];
#pragma unroll
    for (int k = 0; k < DF_PT2; k++) {
        int i = threadIdx.x + k * blockDim.x;
        v[k] = -3e38f; id[k] = 0x7fffffff;
        if (i < nch * DF_TOPK && cir[i] != 0x7fffffff) { v[k] = cvr[i]; id[k] = cir[i]; }
    }
#pragma unroll
    for (int a2 = 1; a2 < DF_PT2; a2++)
#pragma unroll
        for (int b2 = a2; b2 > 0; b2--)
            if (v[b2] > v[b2 - 1] || (v[b2] == v[b2 - 1] && id[b2] < id[b2 - 1])) {
                float tv = v[b2]; v[b2] = v[b2 - 1]; v[b2 - 1] = tv;
                int ti = id[b2]; id[b2] = id[b2 - 1]; id[b2 - 1] = ti;
            }
    for (int k = 0; k < DF_TOPK; k++) {
        float bv = v[0];
        int bi = id[0];
        block_argmax(bv, bi);
        if (threadIdx.x == 0) { val[r * DF_TOPK + k] = bv; idx[r * DF_TOPK + k] = bi == 0x7fffffff ? 0 : map ? map[bi] : bi; }
        if (id[0] == bi && bi != 0x7fffffff) {
#pragma unroll
            for (int a2 = 0; a2 < DF_PT2 - 1; a2++) { v[a2] = v[a2 + 1]; id[a2] = id[a2 + 1]; }
            v[DF_PT2 - 1] = -3e38f; id[DF_PT2 - 1] = 0x7fffffff;
        }
        __syncthreads();
    }
}
// map: token id of each logits column (a draft vocabulary), or NULL for the full vocabulary
extern "C" void k_df_topk(const float *logits, int vocab, const int *map, float *cv, int *ci, float *val, int *idx, int n, cudaStream_t st) {
    int nch = (vocab + 256 * DF_PT - 1) / (256 * DF_PT);   // chunks of 2048 logits: one register list per thread
    launch(df_topk1_k, dim3(dim3(n, nch)), dim3(256), 0, st, logits, vocab, map, cv, ci);
    int t2 = (nch * DF_TOPK + DF_PT2 - 1) / DF_PT2;   // stage 2: DF_PT2 candidates per thread
    t2 = (t2 + 31) / 32 * 32;
    if (t2 > 1024) { fprintf(stderr, "df_topk: %d chunks exceed stage 2\n", nch); exit(1); }
    launch(df_topk2_k, dim3(n), dim3(t2 < 64 ? 64 : t2), 0, st, cv, ci, val, idx, map, nch);
}

// Candidate selector, greedy chain walk over the 7 slots: score[c] = unary[e][c] + <A[pred] * hid[e], B[cand[e][c]]>,
// pred = anchor for slot 0, else the previous slot's pick. out: 7 tokens and per slot the max softmax probability.
__global__ void df_select_k(const float *unary, const int *cand, const float *hid, const __nv_bfloat16 *A, const __nv_bfloat16 *B,
                            const int *anchor, int *out_tok, float *out_conf) {
    PDL_ENTRY();
    __shared__ float score[DF_TOPK];
    __shared__ int pick;
    int w = threadIdx.x / WARP, lane = threadIdx.x % WARP;   // 512 threads: warp = candidate
    int pred = *anchor;
    for (int e = 0; e < DF_BLOCK - 1; e++) {
        int c = cand[e * DF_TOPK + w];
        const __nv_bfloat16 *a = A + (int64_t)pred * 256, *b = B + (int64_t)c * 256;
        float s = 0.f;
        for (int i = lane; i < 256; i += WARP) s += __bfloat162float(a[i]) * hid[e * 256 + i] * __bfloat162float(b[i]);
        s = warp_sum(s);
        if (lane == 0) score[w] = unary[e * DF_TOPK + w] + s;
        __syncthreads();
        if (threadIdx.x == 0) {
            int bi = 0;
            for (int i = 1; i < DF_TOPK; i++) if (score[i] > score[bi]) bi = i;
            float z = 0.f;
            for (int i = 0; i < DF_TOPK; i++) z += __expf(score[i] - score[bi]);
            pick = bi;
            out_tok[e] = cand[e * DF_TOPK + bi];
            out_conf[e] = 1.f / z;
        }
        __syncthreads();
        pred = cand[e * DF_TOPK + pick];
        __syncthreads();
    }
}
extern "C" void k_df_select(const float *unary, const int *cand, const float *hid, const void *A, const void *B, const int *anchor,
                            int *out_tok, float *out_conf, cudaStream_t st) {
    launch(df_select_k, dim3(1), dim3(DF_TOPK * WARP), 0, st, unary, cand, hid, (const __nv_bfloat16 *)A, (const __nv_bfloat16 *)B, anchor, out_tok, out_conf);
}

// Drafter GEMV on 4-bit weights (QT_Q4D: symmetric, one fp16 scale per 32, code q in 0..15 for d * (q - 8)) for
// windows of up to 8 activation rows (int8, QX). The layout follows the int8 mma fragments, so that a warp reads a
// 16-row tile two 32-column chunks at a time in one 16-byte load per lane:
//   w: per (tile of 16 rows, pair p of chunks) 32 lanes x uint4 {row g chunk 2p, row g + 8 chunk 2p, row g chunk 2p + 1,
//      row g + 8 chunk 2p + 1} (g = lane / 4, t = lane % 4); a 32-bit word holds positions 8t .. 8t + 3 in the low
//      nibbles of its bytes and 8t + 4 .. 8t + 7 in the high nibbles (the k order of mma_body's Q8_0 fragments)
//   s: per (tile, pair) 16 rows x half2 {chunk 2p, chunk 2p + 1}
// A block = one tile; its 8 warps split the chunk pairs and reduce through shared memory.
__device__ __forceinline__ void df_mma(int *c, int a0, int a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
// Matrices of few tiles also split the chunk pairs over gridDim.y blocks: each writes its partial sums, the last to
// finish a tile (counter per tile, reset by it) adds them up.
#define DF_G4_TILES 8192
#define DF_G4_SCRATCH (1 << 20)
static float *df_g4_part;
static unsigned *df_g4_cnt;
__global__ void __launch_bounds__(256) df_gemv4_k(QW W, QX xq, int T, float *y, int64_t ldy, float *part, unsigned *cnt) {
    asm volatile("griddepcontrol.launch_dependents;");
    int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3;
    int tile = blockIdx.x, np2 = W.cols / 64, nch = W.cols / 32, S = gridDim.y, per = (np2 + S - 1) / S;
    int p0 = blockIdx.y * per, p1 = min(np2, p0 + per);
    const uint4 *cw = (const uint4 *)W.w + (int64_t)tile * np2 * 32 + lane;
    const __half2 *sc = (const __half2 *)W.s + (int64_t)tile * np2 * 16;
    uint4 q0 = make_uint4(0, 0, 0, 0);
    float2 sa0 = make_float2(0.f, 0.f), sb0 = sa0;
    if (p0 + w < p1) {
        int p = p0 + w;
        q0 = cw[(int64_t)p * 32];
        sa0 = __half22float2(sc[p * 16 + g]);
        sb0 = __half22float2(sc[p * 16 + g + 8]);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    bool vb = g < T, v0 = 2 * t < T, v1 = 2 * t + 1 < T;
    const int8_t *xb = xq.q + (int64_t)(vb ? g : 0) * W.cols + 8 * t;
    const float *d0p = xq.d + (int64_t)(v0 ? 2 * t : 0) * nch, *d1p = xq.d + (int64_t)(v1 ? 2 * t + 1 : 0) * nch;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int p = p0 + w; p < p1; p += 8) {
        uint4 q = p == p0 + w ? q0 : cw[(int64_t)p * 32];
        float2 sa = p == p0 + w ? sa0 : __half22float2(sc[p * 16 + g]);
        float2 sb = p == p0 + w ? sb0 : __half22float2(sc[p * 16 + g + 8]);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int c = 2 * p + h;
            uint32_t wa = h ? q.z : q.x, wb = h ? q.w : q.y;
            uint2 xv = vb ? *(const uint2 *)(xb + c * 32) : make_uint2(0, 0);
            int cc[4] = {0, 0, 0, 0};
            df_mma(cc, (int)__vsub4(wa & 0x0F0F0F0F, 0x08080808), (int)__vsub4(wb & 0x0F0F0F0F, 0x08080808), (int)xv.x);
            df_mma(cc, (int)__vsub4((wa >> 4) & 0x0F0F0F0F, 0x08080808), (int)__vsub4((wb >> 4) & 0x0F0F0F0F, 0x08080808), (int)xv.y);
            float dx0 = v0 ? d0p[c] : 0.f, dx1 = v1 ? d1p[c] : 0.f, da = h ? sa.y : sa.x, db = h ? sb.y : sb.x;
            acc[0] += dx0 * da * cc[0];
            acc[1] += dx1 * da * cc[1];
            acc[2] += dx0 * db * cc[2];
            acc[3] += dx1 * db * cc[3];
        }
    }
    __shared__ float red[8][16][8];   // [warp][row][token]
    red[w][g][2 * t] = acc[0];
    red[w][g][2 * t + 1] = acc[1];
    red[w][g + 8][2 * t] = acc[2];
    red[w][g + 8][2 * t + 1] = acc[3];
    __syncthreads();
    int rr = threadIdx.x / 8, tk = threadIdx.x % 8, r = tile * 16 + rr;
    float sum = 0.f;
    if (threadIdx.x < 128)
        for (int k = 0; k < 8; k++) sum += red[k][rr][tk];
    if (S > 1) {
        __shared__ unsigned last;
        if (threadIdx.x < 128) part[((int64_t)blockIdx.y * gridDim.x * 16 + tile * 16 + rr) * 8 + tk] = sum;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) last = atomicAdd(&cnt[tile], 1u) == (unsigned)S - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (threadIdx.x < 128) {
            sum = 0.f;
            for (int k = 0; k < S; k++) sum += __ldcg(&part[((int64_t)k * gridDim.x * 16 + tile * 16 + rr) * 8 + tk]);
        }
        if (threadIdx.x == 0) cnt[tile] = 0;
    }
    if (threadIdx.x < 128 && r < W.rows && tk < T) y[tk * ldy + r] = sum;
}
extern "C" void k_df_gemv4_init(void) {   // the split scratch (at load, before any capture)
    cudaMalloc((void **)&df_g4_part, DF_G4_SCRATCH * 4);
    cudaMalloc((void **)&df_g4_cnt, DF_G4_TILES * 4);
    cudaMemset(df_g4_cnt, 0, DF_G4_TILES * 4);
    cudaDeviceSynchronize();
}
extern "C" void k_df_gemv4(QW W, QX xq, int T, float *y, int64_t ldy, cudaStream_t st) {
    // split K (few tiles, or long rows) while there are fewer than ~2 blocks per SM and each slice keeps >= 8 chunk
    // pairs (one per warp)
    int tiles = (W.rows + 15) / 16, np2 = W.cols / 64, S = 1;
    static int nosplit = -1;
    if (nosplit < 0) nosplit = getenv("QWEN4_DF_NOSPLIT") != NULL;
    while (!nosplit && (tiles < 64 || np2 >= 64) && tiles * S < 2 * k_nsm() && np2 / (S + 1) >= 8) S++;
    if (tiles > DF_G4_TILES || (int64_t)S * tiles * 128 > DF_G4_SCRATCH) S = 1;
    launch(df_gemv4_k, dim3(tiles, S), dim3(256), 0, st, W, xq, T, y, ldy, df_g4_part, df_g4_cnt);
}
