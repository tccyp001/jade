// CUDA kernels for the Qwen4-35B-A3B decode engine.
//
// Everything works on a "window" of T rows (T = 1 for plain decode, T <= MAXT for speculative verification and for
// prompt chunks). Weights stay in GGUF quantization formats; every matrix-vector product is one fused
// dequantize-and-dot kernel (gemv) that reads each weight once for all T rows.
//
// Recurrent state (DeltaNet S matrices, conv histories) is only *read* by the window kernels when the window may be
// partially rejected; commit_* kernels then replay the accepted rows. See forward.c for the call sequence.
//
// Design rules that hold across this file (docs/ARCHITECTURE.md has the long form):
// - Latency, not bandwidth. A decode window is ~500 dependent kernels; at single concurrency what matters is how soon
//   each one starts. Every kernel is launched with programmatic dependent launch (PDL): it issues
//   griddepcontrol.launch_dependents first, so its successor is already resident when it finishes, then loads what does
//   not depend on its predecessor (weights, static plans, the shared expert's tiles) and only then griddepcontrol.wait.
//   A PDL boundary inside a graph costs ~0.5 us, less than a grid-wide sync, so a megakernel would not pay. Exception:
//   attn2_k is launched without PDL from T = 2 on (its big shared-memory blocks would sit on the SMs early and slow the
//   kernels before it).
// - One carveout for all. Every launch asks for the same L1 / shared-memory split, so no SM drains to switch it.
// - TMA pipelines. The tensor-core GEMVs (gemv_mmp_k, moe_gu_mmp_k, moe_dn_mmp_k) are persistent: one warp issues
//   cp.async.bulk copies of 8-row weight tiles into S shared-memory stages, completion is tracked by mbarriers, and the
//   other warps run mma.sync on the stage that landed while the next S - 1 are in flight. The cost of a verify window
//   then barely grows with its width (T = 8: 6.9 -> 5.2 ms).
// - Determinism. Every merge must give bit-identical logits on two runs. Cross-CTA reductions write partials into
//   their own slots and sum them in a fixed order (k_hc_step, split-K), never with float atomics into an output; the
//   counters that remain are integers (work queues, last-CTA-out). A float-atomic race in the hc step once moved
//   logits by up to 4.4 while PPL looked normal, which is why the check is on bits, not on PPL.
// - Window width changes rounding. Kernels pick paths by T (dp4a below MMA_MIN, tensor cores above), so the same row
//   can round differently in windows of different widths; output repeats exactly because the host makes the window
//   sequence depend only on the request (policy.c), not because all widths agree.
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>

#include "kernels.h"

#define WARP 32
// Programmatic dependent launch: let the next kernel in the stream launch now, then wait until the previous
// kernel's results are visible. Every kernel starts with this; every launch sets the PDL attribute.
#define PDL_ENTRY() do { asm volatile("griddepcontrol.launch_dependents;"); asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
static int carveout() {   // QWEN4_CARVE: percent of the unified L1 for shared memory (-1: the driver's choice)
    static int v = -2;
    if (v == -2) v = getenv("QWEN4_CARVE") ? atoi(getenv("QWEN4_CARVE")) : -1;   // (100 measured slower)
    return v;
}
template <typename... KA, typename... A>
static void launch(void (*k)(KA...), dim3 g, dim3 b, cudaStream_t st, A... a) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g; cfg.blockDim = b; cfg.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    // every kernel asks for the same L1 / shared memory split, so that no SM has to drain to change it between
    // kernels (a kernel with a large shared memory need would otherwise wait for its predecessors to leave)
    at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    at[1].val.sharedMemCarveout = carveout();
    cfg.attrs = at; cfg.numAttrs = carveout() >= 0 ? 2 : 1;
    cudaLaunchKernelEx(&cfg, k, (KA)a...);
}
template <typename... KA, typename... A>
static void launch_smem(void (*k)(KA...), dim3 g, dim3 b, size_t smem, cudaStream_t st, A... a) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g; cfg.blockDim = b; cfg.stream = st; cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    // every kernel asks for the same L1 / shared memory split, so that no SM has to drain to change it between
    // kernels (a kernel with a large shared memory need would otherwise wait for its predecessors to leave)
    at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    at[1].val.sharedMemCarveout = carveout();
    cfg.attrs = at; cfg.numAttrs = carveout() >= 0 ? 2 : 1;
    cudaLaunchKernelEx(&cfg, k, (KA)a...);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// sum over the whole block (blockDim.x a multiple of 32, <= 1024); every thread gets the result
__device__ float block_sum(float v) {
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
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float h2f(const void *p) { return __half2float(*(const __half *)p); }

// Quantize one value per lane into the int8 activation format (see QX): must be called by a full warp whose lanes
// hold the 32 consecutive columns c0..c0+31 (c = c0 + lane) of row r. No-op when q.q is NULL.
__device__ __forceinline__ void quant32(float v, QX q, int64_t r, int cols, int c) {
    if (!q.q) return;
    float d = warp_max(fabsf(v)) / 127.f;
    int x = d > 0.f ? __float2int_rn(v / d) : 0;
    q.q[r * cols + c] = (int8_t)x;
    for (int o = 8; o; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);   // sum over each half warp
    if ((c & 15) == 0) q.s[r * (cols / 16) + c / 16] = d * (float)x;
    if ((c & 31) == 0) q.d[r * (cols / 32) + c / 32] = d;
}

// ---------------------------------------------------------------------------------------------------------------
// Weight repacking at load time (lossless). Q8_0 and Q6_K blocks (34 / 210 bytes) are not 16-byte aligned, so they
// are split into aligned planes; Q4_K (144) and Q5_K (176) stay native.
// ---------------------------------------------------------------------------------------------------------------
__global__ void repack_q8_0_k(const uint8_t *src, int8_t *qs, __half *d, int64_t nblocks) {
    PDL_ENTRY();
    int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t *s = src + b * 34;
    d[b] = *(const __half *)s;
    for (int i = 0; i < 32; i++) qs[b * 32 + i] = (int8_t)s[2 + i];
}
__global__ void repack_q6_k_k(const uint8_t *src, uint8_t *ql, uint8_t *qh, int8_t *sc, __half *d, int64_t nblocks) {
    PDL_ENTRY();
    int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t *s = src + b * 210;
    for (int i = 0; i < 128; i++) ql[b * 128 + i] = s[i];
    for (int i = 0; i < 64; i++) qh[b * 64 + i] = s[128 + i];
    for (int i = 0; i < 16; i++) sc[b * 16 + i] = (int8_t)s[192 + i];
    d[b] = *(const __half *)(s + 208);
}
extern "C" void k_repack_q8_0(const uint8_t *src, int8_t *qs, void *d, int64_t nblocks, cudaStream_t st) {
    launch(repack_q8_0_k, dim3((unsigned)((nblocks + 255) / 256)), dim3(256), st, src, qs, (__half *)d, nblocks);
}
extern "C" void k_repack_q6_k(const uint8_t *src, uint8_t *ql, uint8_t *qh, int8_t *sc, void *d, int64_t nblocks, cudaStream_t st) {
    launch(repack_q6_k_k, dim3((unsigned)((nblocks + 255) / 256)), dim3(256), st, src, ql, qh, sc, (__half *)d, nblocks);
}

// ---------------------------------------------------------------------------------------------------------------
// GEMV. A row is processed by one warp; the row is cut into "parts" of 16 consecutive weights, lane i takes parts
// i, i+32, ... A part is dequantized once into registers and dotted with up to NP activation rows.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void unpack8(uint32_t v, float *o, int shift) {   // 4 bytes -> 4 nibbles (low or high)
    for (int i = 0; i < 4; i++) o[i] = (float)((v >> (8 * i + shift)) & 0xF);
}
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t *q, int &sc, int &m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int TYPE>
__device__ __forceinline__ void load_part(const QW &W, int64_t row, int p, float *w) {
    if (TYPE == QT_Q8_0) {
        int4 q = *(const int4 *)((const int8_t *)W.w + row * W.cols + p * 16);
        float d = h2f((const __half *)W.s + row * (W.cols / 32) + p / 2);
        const int8_t *qb = (const int8_t *)&q;
        for (int i = 0; i < 16; i++) w[i] = d * qb[i];
    } else if (TYPE == QT_Q4_K || TYPE == QT_Q5_K) {
        const int NB = TYPE == QT_Q4_K ? 144 : 176;
        const uint8_t *b = W.w + row * (W.cols / 256 * NB) + (p / 16) * NB;
        int lp = p % 16, j64 = lp >> 2, half = (lp >> 1) & 1, l0 = (lp & 1) * 16, is = 2 * j64 + half;
        int sc, m;
        scale_min_k4(is, b + 4, sc, m);
        float d = h2f(b) * sc, mn = h2f(b + 2) * m;
        uint4 q = *(const uint4 *)(b + (TYPE == QT_Q4_K ? 16 : 48) + 32 * j64 + l0);
        unpack8(q.x, w, 4 * half); unpack8(q.y, w + 4, 4 * half); unpack8(q.z, w + 8, 4 * half); unpack8(q.w, w + 12, 4 * half);
        if (TYPE == QT_Q5_K) {
            uint4 h = *(const uint4 *)(b + 16 + l0);
            const uint8_t *hb = (const uint8_t *)&h;
            for (int i = 0; i < 16; i++) w[i] += (float)(((hb[i] >> is) & 1) << 4);
        }
        for (int i = 0; i < 16; i++) w[i] = d * w[i] - mn;
    } else if (TYPE == QT_Q6_K) {
        int sb = p / 16, lp = p % 16, n = lp >> 3, qd = (lp >> 1) & 3, l0 = (lp & 1) * 16;
        int64_t cb = W.cols / 256;
        uint4 lo = *(const uint4 *)(W.w + (row * cb + sb) * 128 + 64 * n + (qd & 1) * 32 + l0);
        uint4 hi = *(const uint4 *)(W.s + (row * cb + sb) * 64 + 32 * n + l0);
        float d = h2f((const __half *)W.s3 + row * cb + sb) * (float)((const int8_t *)W.s2)[(row * cb + sb) * 16 + 8 * n + (l0 >> 4) + 2 * qd];
        const uint8_t *lb = (const uint8_t *)&lo, *hb = (const uint8_t *)&hi;
        for (int i = 0; i < 16; i++) {
            int q = ((qd < 2 ? (lb[i] & 0xF) : (lb[i] >> 4)) | (((hb[i] >> (2 * qd)) & 3) << 4)) - 32;
            w[i] = d * q;
        }
    } else if (TYPE == QT_BF16) {
        const uint4 *s = (const uint4 *)((const __nv_bfloat16 *)W.w + row * W.cols + p * 16);
        uint4 a = s[0], b = s[1];
        const __nv_bfloat16 *x = (const __nv_bfloat16 *)&a, *y = (const __nv_bfloat16 *)&b;
        for (int i = 0; i < 8; i++) { w[i] = __bfloat162float(x[i]); w[8 + i] = __bfloat162float(y[i]); }
    } else {   // F32
        const float4 *s = (const float4 *)((const float *)W.w + row * W.cols + p * 16);
        for (int i = 0; i < 4; i++) { float4 v = s[i]; w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w; }
    }
}

// activation part: 16 inputs starting at column c of row r, with the input transform MODE
template <int MODE>
__device__ __forceinline__ void load_x(const float *x, int64_t ldx, int r, int cols, int c, float *v) {
    const float4 *a = (const float4 *)(x + r * ldx + c);
    for (int i = 0; i < 4; i++) { float4 t = a[i]; v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w; }
    if (MODE == XM_SWIGLU) {          // x holds [gate | up]: use silu(gate) * up
        const float4 *b = (const float4 *)(x + r * ldx + cols + c);
        for (int i = 0; i < 4; i++) {
            float4 t = b[i];
            v[4 * i] = silu(v[4 * i]) * t.x; v[4 * i + 1] = silu(v[4 * i + 1]) * t.y;
            v[4 * i + 2] = silu(v[4 * i + 2]) * t.z; v[4 * i + 3] = silu(v[4 * i + 3]) * t.w;
        }
    } else if (MODE == XM_SILU4) {    // hyper-connection low rank: silu(x / hc_count)
        for (int i = 0; i < 16; i++) v[i] = silu(v[i] * 0.25f);
    }
}

// int8 path: a part becomes 4 packed int8 words (16 weights in column order), a scale dw and, for Q4_K/Q5_K, a min
// mw, so that sum_i w_i x_i = dw * dx * dot(qw, qx) - mw * (dx * sum qx) with x quantized by quant_x_k.
template <int TYPE>
__device__ __forceinline__ void load_part_q(const QW &W, int64_t row, int p, int *w, float &dw, float &mw) {
    if (TYPE == QT_Q8_0) {
        int4 q = *(const int4 *)((const int8_t *)W.w + row * W.cols + p * 16);
        w[0] = q.x; w[1] = q.y; w[2] = q.z; w[3] = q.w;
        dw = h2f((const __half *)W.s + row * (W.cols / 32) + p / 2);
        mw = 0.f;
    } else if (TYPE == QT_Q4_K || TYPE == QT_Q5_K) {
        const int NB = TYPE == QT_Q4_K ? 144 : 176;
        const uint8_t *b = W.w + row * (W.cols / 256 * NB) + (p / 16) * NB;
        int lp = p % 16, j64 = lp >> 2, half = (lp >> 1) & 1, l0 = (lp & 1) * 16, is = 2 * j64 + half;
        int sc, m;
        scale_min_k4(is, b + 4, sc, m);
        dw = h2f(b) * sc; mw = h2f(b + 2) * m;
        uint4 q = *(const uint4 *)(b + (TYPE == QT_Q4_K ? 16 : 48) + 32 * j64 + l0);
        const uint32_t *qv = (const uint32_t *)&q;
#pragma unroll
        for (int k = 0; k < 4; k++) w[k] = (qv[k] >> (4 * half)) & 0x0F0F0F0F;
        if (TYPE == QT_Q5_K) {
            uint4 h = *(const uint4 *)(b + 16 + l0);
            const uint32_t *hv = (const uint32_t *)&h;
#pragma unroll
            for (int k = 0; k < 4; k++) w[k] |= ((hv[k] >> is) & 0x01010101) << 4;
        }
    } else {   // Q6_K
        int sb = p / 16, lp = p % 16, n = lp >> 3, qd = (lp >> 1) & 3, l0 = (lp & 1) * 16;
        int64_t cb = W.cols / 256;
        uint4 lo = *(const uint4 *)(W.w + (row * cb + sb) * 128 + 64 * n + (qd & 1) * 32 + l0);
        uint4 hi = *(const uint4 *)(W.s + (row * cb + sb) * 64 + 32 * n + l0);
        dw = h2f((const __half *)W.s3 + row * cb + sb) * (float)((const int8_t *)W.s2)[(row * cb + sb) * 16 + 8 * n + (l0 >> 4) + 2 * qd];
        mw = 0.f;
        const uint32_t *lv = (const uint32_t *)&lo, *hv = (const uint32_t *)&hi;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t l = (qd < 2 ? lv[k] : lv[k] >> 4) & 0x0F0F0F0F;
            uint32_t h = ((hv[k] >> (2 * qd)) & 0x03030303) << 4;
            w[k] = (int)__vsub4(l | h, 0x20202020);   // bytewise q - 32, read back as signed int8
        }
    }
}

#define GEMV_WARPS 8
// MoE routing (softmax, top-8, renormalize, expert dedup plan); see moe_route_k
// needs a block of 256 threads; reads the logits with ld.global.cg (they may come from other blocks of the same grid)
__device__ void route_body(const float *logits, int T, Plan *plan_gu, Plan *plan_down, float *wts) {
    __shared__ int top[MAXT][8];
    __shared__ int gid[8], egrp[256];
    __shared__ unsigned emask[256];
    int e = threadIdx.x, lane = e % WARP, w = e / WARP;   // 256 threads
    emask[e] = 0;
    // one warp per token: lane holds experts lane, lane+32, ...; 8 rounds of warp argmax (ties -> lower index).
    // softmax is monotonic: select on logits, normalize the 8 winners afterwards.
    for (int t = w; t < T; t += 8) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __ldcg(logits + t * 257 + lane + 32 * i);
        float lw[8];
        int iw[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float bv = v[0];
            int bi = lane;
#pragma unroll
            for (int i = 1; i < 8; i++) if (v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
            for (int o = 16; o; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, o);
                int oi = __shfl_xor_sync(0xffffffff, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            lw[k] = bv; iw[k] = bi;
            if ((bi & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; i++) if (i == bi / 32) v[i] = -1e30f;
            }
        }
        float z = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) z += __expf(lw[k] - lw[0]);
        if (lane < 8) {
            float x = 0.f;
            int id = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) if (k == lane) { x = lw[k]; id = iw[k]; }
            wts[t * 8 + lane] = __expf(x - lw[0]) / z;
            top[t][lane] = id;
        }
    }
    __syncthreads();
    // dedup in parallel: slot (t, k) marks token t in its expert's mask, a block-wide prefix count over the chosen
    // experts numbers the groups (in expert order: every pair has its own output row, so the order is free), and each
    // slot writes its own pair at its token's rank in the mask
    if (e < T * 8) atomicOr(&emask[(&top[0][0])[e]], 1u << (e / 8));
    __syncthreads();
    unsigned em = emask[e], m = __ballot_sync(0xffffffff, em != 0);
    if (lane == 0) gid[w] = __popc(m);
    __syncthreads();
    int g = __popc(m & ((1u << lane) - 1)), ng = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) { g += i < w ? gid[i] : 0; ng += gid[i]; }
    egrp[e] = g;
    if (e == 0) { plan_gu->n_groups = ng; plan_down->n_groups = ng; }
    if (em) {
        plan_gu->expert[g] = plan_down->expert[g] = e;
        plan_gu->np[g] = plan_down->np[g] = __popc(em);
    }
    __syncthreads();
    if (e < T * 8) {   // down projection: same groups, input row = the gate/up output row
        int x = (&top[0][0])[e], t = e / 8, gx = egrp[x], n = __popc(emask[x] & ((1u << t) - 1));
        plan_gu->in_row[gx][n] = (short)t;
        plan_gu->out_row[gx][n] = plan_down->in_row[gx][n] = plan_down->out_row[gx][n] = (short)e;
    }
}

// One GEMV work unit: rows of group g of the plan. WPR warps share one row (split over K) so that short-wide matrices
// still fill the GPU; a CTA has 8 warps and covers 8 / WPR rows. Q8X: activations come pre-quantized (int8 path),
// otherwise fp32 with transform MODE. All threads return together (callers may add a block-wide epilogue).
template <int TYPE, int NP, int MODE, int WPR, bool Q8X>
__device__ __forceinline__ void gemv_body(const QW &W, const Plan *plan, int g, const float *x, int64_t ldx, const QX &xq,
                                          float *y, int64_t ldy, int accumulate) {
    int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int r = blockIdx.x * (GEMV_WARPS / WPR) + warp / WPR, ks = warp % WPR;
    bool live = r < W.rows;
    int np = plan->np[g];
    int64_t row = (int64_t)plan->expert[g] * W.rows + (live ? r : 0);
    float acc[NP];
#pragma unroll
    for (int i = 0; i < NP; i++) acc[i] = 0.f;
    int nparts = W.cols / 16;
    if (live) {
#pragma unroll 2
        for (int p = ks * WARP + lane; p < nparts; p += WARP * WPR) {
            if constexpr (Q8X) {
                int w[4];
                float dw, mw;
                load_part_q<TYPE>(W, row, p, w, dw, mw);
#pragma unroll
                for (int i = 0; i < NP; i++) {
                    if (i < np) {
                        int xr = plan->in_row[g][i];
                        int4 q = *(const int4 *)(xq.q + (int64_t)xr * W.cols + p * 16);
                        int dot = __dp4a(w[0], q.x, 0);
                        dot = __dp4a(w[1], q.y, dot);
                        dot = __dp4a(w[2], q.z, dot);
                        dot = __dp4a(w[3], q.w, dot);
                        float a = dw * xq.d[(int64_t)xr * (W.cols / 32) + p / 2] * (float)dot;
                        if (TYPE == QT_Q4_K || TYPE == QT_Q5_K) a -= mw * xq.s[(int64_t)xr * (W.cols / 16) + p];
                        acc[i] += a;
                    }
                }
            } else {
                float w[16];
                load_part<TYPE>(W, row, p, w);
#pragma unroll
                for (int i = 0; i < NP; i++) {
                    if (i < np) {
                        float xv[16];
                        load_x<MODE>(x, ldx, plan->in_row[g][i], W.cols, p * 16, xv);
                        float s = 0.f;
#pragma unroll
                        for (int k = 0; k < 16; k++) s += w[k] * xv[k];
                        acc[i] += s;
                    }
                }
            }
        }
    }
    __shared__ float red[GEMV_WARPS][NP];
#pragma unroll
    for (int i = 0; i < NP; i++) {
        float s = warp_sum(acc[i]);
        if (WPR > 1 && lane == 0) red[warp][i] = s;
        acc[i] = s;
    }
    if (WPR > 1) __syncthreads();
    if (live && ks == 0 && lane < np) {
        // lane i of the row's first warp writes output i
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < NP; i++)
            if (i == lane) s = acc[i];
        if (WPR > 1) {
            s = 0.f;
            for (int k = 0; k < WPR; k++) s += red[warp + k][lane];
        }
        float *o = y + plan->out_row[g][lane] * ldy + r;
        *o = accumulate ? *o + s : s;
    }
}

// Prefetch into L2 the weight bytes that this warp will read for row r of expert e (all planes but the small scales).
// Weights never change, so this may run before griddepcontrol.wait, overlapping the previous kernel's tail.
template <int TYPE, int WPR>
__device__ __forceinline__ void prefetch_row(const QW &W, int e) {
    int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int r = blockIdx.x * (GEMV_WARPS / WPR) + warp / WPR, ks = warp % WPR;
    if (r >= W.rows) return;
    int64_t row = (int64_t)e * W.rows + r, n = TYPE == QT_Q8_0 ? W.cols : TYPE == QT_Q4_K ? W.cols / 256 * 144
                                              : TYPE == QT_Q5_K ? W.cols / 256 * 176 : TYPE == QT_Q6_K ? W.cols / 2
                                              : TYPE == QT_BF16 ? W.cols * 2 : W.cols * 4;
    const uint8_t *p = W.w + row * n;
    for (int64_t off = (int64_t)(ks * WARP + lane) * 128; off < n; off += WARP * WPR * 128)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + off));
    if (TYPE == QT_Q6_K) {   // high-bit plane
        const uint8_t *h = W.s + row * (W.cols / 4);
        for (int64_t off = (int64_t)(ks * WARP + lane) * 128; off < W.cols / 4; off += WARP * WPR * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(h + off));
    }
}

template <int TYPE, int NP, int MODE, int WPR, bool Q8X>
__global__ void __launch_bounds__(GEMV_WARPS * WARP) gemv_k(QW W, const Plan *plan, const float *x, int64_t ldx, QX xq,
                                                           float *y, int64_t ldy, int accumulate, GemvOpt ep) {
    asm volatile("griddepcontrol.launch_dependents;");
    if (ep.static_plan) prefetch_row<TYPE, WPR>(W, 0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int g = blockIdx.y;
    if (g < plan->n_groups) gemv_body<TYPE, NP, MODE, WPR, Q8X>(W, plan, g, x, ldx, xq, y, ldy, accumulate);
    if constexpr (TYPE == QT_F32 || TYPE == QT_BF16 || (TYPE == QT_Q8_0 && NP <= 4)) {
        // router epilogue: the last CTA to finish routes the tokens (y = logits [T][257], T = rows of group 0)
        if (!ep.counter) return;
        __shared__ int last;
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            last = atomicAdd(ep.counter, 1) == gridDim.x * gridDim.y - 1;
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        route_body(y, plan->np[0], ep.gu, ep.down, ep.wts);
        if (threadIdx.x == 0) *ep.counter = 0;
    }
}

// Two GEMVs with the same (int8) input in one launch: groups [0, nga) of plan pa on A, then the groups of pb on B.
template <int TA, int TB, int NP, int WPR>
__global__ void __launch_bounds__(GEMV_WARPS * WARP) gemv2_k(QW A, const Plan *pa, int nga, float *ya, int64_t ldya,
                                                            QW B, const Plan *pb, float *yb, int64_t ldyb, QX xq) {
    asm volatile("griddepcontrol.launch_dependents;");
    if (blockIdx.y >= nga) prefetch_row<TB, WPR>(B, 0);   // B (shared expert) has a static plan
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int g = blockIdx.y;
    if (g < nga) {
        if (g < pa->n_groups) gemv_body<TA, NP, XM_NONE, WPR, true>(A, pa, g, NULL, 0, xq, ya, ldya, 0);
    } else if (g - nga < pb->n_groups)
        gemv_body<TB, NP, XM_NONE, WPR, true>(B, pb, g - nga, NULL, 0, xq, yb, ldyb, 0);
}

static int pick_wpr(int64_t warps, int cols) { return warps >= 8192 || cols <= 512 ? 1 : warps >= 2048 || cols <= 1024 ? 4 : 8; }

template <int TYPE, int NP, int MODE, bool Q8X>
static void gemv_wpr(const QW &W, const Plan *plan, int ngroups, const float *x, int64_t ldx, QX xq, float *y, int64_t ldy,
                     int acc, GemvOpt ep, cudaStream_t st) {
    // enough warps in flight: aim for >= ~8k warps per launch
    int wpr = pick_wpr((int64_t)W.rows * ngroups, W.cols), th = GEMV_WARPS * WARP;
    dim3 grid((W.rows + GEMV_WARPS / wpr - 1) / (GEMV_WARPS / wpr), ngroups);
    if (wpr == 1) launch(gemv_k<TYPE, NP, MODE, 1, Q8X>, grid, dim3(th), st, W, plan, x, ldx, xq, y, ldy, acc, ep);
    else if (wpr == 4) launch(gemv_k<TYPE, NP, MODE, 4, Q8X>, grid, dim3(th), st, W, plan, x, ldx, xq, y, ldy, acc, ep);
    else launch(gemv_k<TYPE, NP, MODE, 8, Q8X>, grid, dim3(th), st, W, plan, x, ldx, xq, y, ldy, acc, ep);
}
template <int TYPE, int MODE, bool Q8X>
static void gemv_np(const QW &W, const Plan *plan, int ngroups, int np, const float *x, int64_t ldx, QX xq, float *y, int64_t ldy,
                    int acc, GemvOpt ep, cudaStream_t st) {
    if (np <= 1) gemv_wpr<TYPE, 1, MODE, Q8X>(W, plan, ngroups, x, ldx, xq, y, ldy, acc, ep, st);
    else if (np <= 2) gemv_wpr<TYPE, 2, MODE, Q8X>(W, plan, ngroups, x, ldx, xq, y, ldy, acc, ep, st);
    else if (np <= 4) gemv_wpr<TYPE, 4, MODE, Q8X>(W, plan, ngroups, x, ldx, xq, y, ldy, acc, ep, st);
    else if (np <= 8) gemv_wpr<TYPE, 8, MODE, Q8X>(W, plan, ngroups, x, ldx, xq, y, ldy, acc, ep, st);
    else gemv_wpr<TYPE, 16, MODE, Q8X>(W, plan, ngroups, x, ldx, xq, y, ldy, acc, ep, st);
}
template <int MODE>
static void gemv_type(const QW &W, const Plan *plan, int ngroups, int np, const float *x, int64_t ldx, QX xq, float *y, int64_t ldy,
                      int acc, GemvOpt ep, cudaStream_t st) {
    switch (W.type) {
    case QT_Q8_0: gemv_np<QT_Q8_0, MODE, false>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
    case QT_Q4_K: gemv_np<QT_Q4_K, MODE, false>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
    case QT_Q5_K: gemv_np<QT_Q5_K, MODE, false>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
    case QT_Q6_K: gemv_np<QT_Q6_K, MODE, false>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
    case QT_BF16: gemv_np<QT_BF16, MODE, false>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
    case QT_F32: gemv_np<QT_F32, MODE, false>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
    }
}
// ---------------------------------------------------------------------------------------------------------------
// int8 tensor-core GEMV for windows of MMA_MIN..16 rows (mma.sync m16n8k16 s8): a warp multiplies 16 weight rows by
// 8 (or 16) activation rows over K in chunks of 32 (two k16 steps, so Q6_K's per-16 scales apply per step). A block =
// 16 weight rows; its 8 warps split K and reduce through shared memory. The dp4a kernel stays for narrow windows.
// ---------------------------------------------------------------------------------------------------------------
static int mma_min() {   // narrowest window that uses the tensor-core GEMV (QWEN4_MMA_MIN, default 5)
    static int v = -1;
    if (v < 0) v = getenv("QWEN4_MMA_MIN") ? atoi(getenv("QWEN4_MMA_MIN")) : 5;
    return v;
}
#define MMA_MIN mma_min()
// A fragment of one weight row for chunk c (k = 32c ..), with the scales of the two k16 steps and (Q4_K / Q5_K) the
// min of the chunk. The order of k inside a chunk is free as long as A and B agree: Q8_0 / Q4_K / Q5_K take lo, hi =
// bytes 8t .. 8t+7 (one 8-byte load, whole sectors per warp); Q6_K, whose scales change every 16, takes lo = 4t ..,
// hi = 16 + 4t .. so that each k16 step stays inside one scale group.
template <int TYPE>
__device__ __forceinline__ void mma_a(const QW &W, int64_t row, int c, int t, int &lo, int &hi, float &d0, float &d1, float &mw) {
    if (TYPE == QT_Q8_0) {
        uint2 v = *(const uint2 *)((const int8_t *)W.w + row * W.cols + c * 32 + 8 * t);
        lo = (int)v.x;
        hi = (int)v.y;
        d0 = d1 = h2f((const __half *)W.s + row * (W.cols / 32) + c);
        mw = 0.f;
    } else if (TYPE == QT_Q4_K || TYPE == QT_Q5_K) {
        const int NB = TYPE == QT_Q4_K ? 144 : 176;
        const uint8_t *b = W.w + row * (W.cols / 256 * NB) + (c / 8) * NB;
        int is = c % 8, j64 = is / 2, half = is % 2, sc, m;
        scale_min_k4(is, b + 4, sc, m);
        d0 = d1 = h2f(b) * sc;
        mw = h2f(b + 2) * m;
        const uint8_t *qs = b + (TYPE == QT_Q4_K ? 16 : 48) + 32 * j64;
        uint2 v = *(const uint2 *)(qs + 8 * t);
        lo = (int)((v.x >> (4 * half)) & 0x0F0F0F0F);
        hi = (int)((v.y >> (4 * half)) & 0x0F0F0F0F);
        if (TYPE == QT_Q5_K) {
            uint2 h = *(const uint2 *)(b + 16 + 8 * t);
            lo |= (int)(((h.x >> is) & 0x01010101) << 4);
            hi |= (int)(((h.y >> is) & 0x01010101) << 4);
        }
    } else {   // Q6_K
        int64_t cb = W.cols / 256, blk = row * cb + c / 8;
        int c8 = c % 8, n = c8 / 4, qd = c8 % 4;
        const uint8_t *ql = W.w + blk * 128 + 64 * n + (qd & 1) * 32, *qh = W.s + blk * 64 + 32 * n;
        float d = h2f((const __half *)W.s3 + blk);
        const int8_t *sc = (const int8_t *)W.s2 + blk * 16 + 8 * n + 2 * qd;
        d0 = d * sc[0];
        d1 = d * sc[1];
        mw = 0.f;
        uint32_t l0 = *(const uint32_t *)(ql + 4 * t), l1 = *(const uint32_t *)(ql + 16 + 4 * t);
        uint32_t h0 = *(const uint32_t *)(qh + 4 * t), h1 = *(const uint32_t *)(qh + 16 + 4 * t);
        l0 = (qd < 2 ? l0 : l0 >> 4) & 0x0F0F0F0F;
        l1 = (qd < 2 ? l1 : l1 >> 4) & 0x0F0F0F0F;
        lo = (int)__vsub4(l0 | (((h0 >> (2 * qd)) & 0x03030303) << 4), 0x20202020);
        hi = (int)__vsub4(l1 | (((h1 >> (2 * qd)) & 0x03030303) << 4), 0x20202020);
    }
}
__device__ __forceinline__ void mma16816(int *c, int a0, int a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
template <int TYPE, int NT>   // NT groups of 8 activation rows; group gp of the plan, row tile blockIdx.x
__device__ __forceinline__ void mma_body(const QW &W, const Plan *plan, int gp, const QX &xq, float *y, int64_t ldy, int accumulate) {
    if (gp >= plan->n_groups || (int)blockIdx.x * 16 >= W.rows) return;   // whole block
    int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3;
    int r0 = blockIdx.x * 16, np = plan->np[gp], nch = W.cols / 32;
    int64_t e = (int64_t)plan->expert[gp] * W.rows;
    int64_t rowA = e + min(r0 + g, W.rows - 1), rowB = e + min(r0 + g + 8, W.rows - 1);
    // activation rows: B fragments use token g (+8j); the C fragment's tokens are 2t, 2t+1 (+8j)
    int xb[NT], xc[NT][2];
    bool vb[NT], vc[NT][2];
    for (int j = 0; j < NT; j++) {
        vb[j] = 8 * j + g < np;
        xb[j] = vb[j] ? plan->in_row[gp][8 * j + g] : 0;
        for (int u = 0; u < 2; u++) {
            vc[j][u] = 8 * j + 2 * t + u < np;
            xc[j][u] = vc[j][u] ? plan->in_row[gp][8 * j + 2 * t + u] : 0;
        }
    }
    float acc[NT][4];
    for (int j = 0; j < NT; j++) for (int i = 0; i < 4; i++) acc[j][i] = 0.f;
#pragma unroll(NT == 1 ? 4 : 1)   // several chunks' loads in flight (with 16 rows the registers do not allow it)
    for (int c = w; c < nch; c += 8) {
        int alo, ahi, blo, bhi;
        float d0A, d1A, mA, d0B, d1B, mB;
        mma_a<TYPE>(W, rowA, c, t, alo, ahi, d0A, d1A, mA);
        int alo2, ahi2;
        mma_a<TYPE>(W, rowB, c, t, alo2, ahi2, d0B, d1B, mB);
        for (int j = 0; j < NT; j++) {
            const int8_t *xp = xq.q + (int64_t)xb[j] * W.cols + c * 32;
            if (TYPE == QT_Q6_K) {
                blo = vb[j] ? *(const int *)(xp + 4 * t) : 0;
                bhi = vb[j] ? *(const int *)(xp + 16 + 4 * t) : 0;
            } else {
                uint2 v = vb[j] ? *(const uint2 *)(xp + 8 * t) : make_uint2(0, 0);
                blo = (int)v.x;
                bhi = (int)v.y;
            }
            int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
            mma16816(c0, alo, alo2, blo);   // k 0..15: rows g / g + 8
            mma16816(c1, ahi, ahi2, bhi);   // k 16..31
            for (int u = 0; u < 2; u++) {   // token 2t + u
                float dx = xq.d[(int64_t)xc[j][u] * nch + c];
                float sx = (TYPE == QT_Q4_K || TYPE == QT_Q5_K) ? xq.s[(int64_t)xc[j][u] * (W.cols / 16) + 2 * c] + xq.s[(int64_t)xc[j][u] * (W.cols / 16) + 2 * c + 1] : 0.f;
                acc[j][u] += dx * (d0A * c0[u] + d1A * c1[u]) - mA * sx;
                acc[j][2 + u] += dx * (d0B * c0[2 + u] + d1B * c1[2 + u]) - mB * sx;
            }
        }
    }
    // reduce the 8 warps: red[warp][row 0..15][token]
    __shared__ float red[8][16][8 * NT];
    for (int j = 0; j < NT; j++)
        for (int u = 0; u < 2; u++) {
            red[w][g][8 * j + 2 * t + u] = acc[j][u];
            red[w][g + 8][8 * j + 2 * t + u] = acc[j][2 + u];
        }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * 8 * NT; i += blockDim.x) {
        int rr = i / (8 * NT), tk = i % (8 * NT), r = r0 + rr;
        if (r >= W.rows || tk >= np) continue;
        float sum = 0.f;
        for (int k = 0; k < 8; k++) sum += red[k][rr][tk];
        float *o = y + plan->out_row[gp][tk] * ldy + r;
        *o = accumulate ? *o + sum : sum;
    }
}
template <int TYPE, int NT>
__global__ void __launch_bounds__(256) gemv_mma_k(QW W, const Plan *plan, QX xq, float *y, int64_t ldy, int accumulate) {
    PDL_ENTRY();
    mma_body<TYPE, NT>(W, plan, blockIdx.y, xq, y, ldy, accumulate);
}
// two matrices with the same input in one launch: groups [0, nga) of plan pa on A, then plan pb's on B
template <int TA, int TB, int NT>
__global__ void __launch_bounds__(256) gemv2_mma_k(QW A, const Plan *pa, int nga, float *ya, int64_t ldya, QW B, const Plan *pb,
                                                   float *yb, int64_t ldyb, QX xq) {
    PDL_ENTRY();
    if ((int)blockIdx.y < nga) mma_body<TA, NT>(A, pa, blockIdx.y, xq, ya, ldya, 0);
    else mma_body<TB, NT>(B, pb, blockIdx.y - nga, xq, yb, ldyb, 0);
}
template <int TYPE>
static void gemv_mma(const QW &W, const Plan *plan, int ngroups, int np, QX xq, float *y, int64_t ldy, int acc, cudaStream_t st) {
    dim3 grid((W.rows + 15) / 16, ngroups);
    if (np <= 8) launch(gemv_mma_k<TYPE, 1>, grid, dim3(256), st, W, plan, xq, y, ldy, acc);
    else launch(gemv_mma_k<TYPE, 2>, grid, dim3(256), st, W, plan, xq, y, ldy, acc);
}
static int use_mma = -1;   // QWEN4_NOMMA=1 keeps dp4a for every width

// ---------------------------------------------------------------------------------------------------------------
// Tensor-core GEMV for dense matrices and windows of 1..16 rows (Q8_0 / Q6_K, K = 2048 or 4096), tokens in M:
// mma m16n8k32 (Q8_0) / two m16n8k16 (Q6_K, per-16 scales) with A = 16 activation rows (rows >= T are zero) and
// B = 8 weight rows, so a tile is 8 weight rows and nothing on the weight side depends on T. The dp4a kernel's cost
// grew with T because every activation row is another set of load instructions per weight part (T=4: 16 -> 23 us
// on qkvz from DRAM, 7.5 -> 16 us from L2); here a chunk costs one mma whatever the width.
// Persistent: block b takes the 8-row tiles b, b + grid, ...; a tile lands in shared memory by bulk copies (issued
// S tiles ahead, the first S before the grid dependency wait: weights are constant), so a weight byte costs no load
// instruction until it is read in fragment order. Plain fragment loads from global memory instead touch 8 rows x 32
// bytes per instruction and choke L1 (first try: slower than dp4a at T=8). A block has K / 256 warps; warp w owns the
// chunks of 32 [8w, 8w + 8) (one Q6_K super-block) for every tile, so its activation fragments (rows g and g + 8)
// are loaded into registers once per block. The k order inside a chunk is free as long as A and B agree: lane t
// takes bytes 8t .. 8t + 7 (Q8_0), or 4t .. and 16 + 4t .. as the two k16 steps (Q6_K).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void mma16832(int *c, int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t mmp_s32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <int TYPE, int K>
struct MmpLay {   // one stage = one 8-row tile: planes at byte offsets o[i], row strides rs[i]
    static constexpr int NP = TYPE == QT_Q8_0 ? 2 : 4;
    static constexpr int rb0 = TYPE == QT_Q8_0 ? K : K / 2, rb1 = TYPE == QT_Q8_0 ? K / 16 : K / 4, rb2 = K / 16, rb3 = K / 128;
    // planes copied row by row into padded rows (bit i: plane i); the rest land with one copy per tile, unpadded:
    // many small copies cost more than the bank conflicts of the few scale reads (Q6_K: 272 -> 251 us on lm_head)
    static constexpr int P = TYPE == QT_Q8_0 ? 3 : 1;
    static constexpr int rs0 = rb0 + (P & 1 ? 16 : 0), rs1 = rb1 + (P & 2 ? 16 : 0), rs2 = rb2 + (P & 4 ? 16 : 0), rs3 = rb3;
    static constexpr int o1 = 8 * rs0, o2 = o1 + 8 * rs1, o3 = o2 + 8 * rs2, size = TYPE == QT_Q8_0 ? o2 : o3 + 8 * rs3;
};
template <int TYPE, int NW, int S, bool WIDE>
__global__ void __launch_bounds__(NW * WARP) gemv_mmp_k(QW W, const Plan *plan, QX xq, float *y, int64_t ldy, int accumulate, GemvOpt ep) {
    constexpr int K = NW * 256, NT = WIDE ? 16 : 8;
    using L = MmpLay<TYPE, K>;
    extern __shared__ __align__(128) uint8_t sm[];
    unsigned long long *bar = (unsigned long long *)sm;
    float (*red)[NW][NT][8] = (float (*)[NW][NT][8])(sm + 128);
    uint8_t *stages = sm + 128 + 2 * NW * NT * 8 * 4;
    asm volatile("griddepcontrol.launch_dependents;");
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3;
    if (!ep.static_plan) asm volatile("griddepcontrol.wait;" ::: "memory");
    const int64_t e = (int64_t)plan->expert[0] * W.rows;
    const int ntiles = (W.rows + 7) / 8, mine = (int)blockIdx.x < ntiles ? (ntiles - 1 - blockIdx.x) / gridDim.x + 1 : 0;
    auto issue = [&](int i) {   // warp 0: tile i of this block into stage i % S
        int r0 = (blockIdx.x + i * gridDim.x) * 8, nr = min(8, W.rows - r0);
        uint8_t *st = stages + (i % S) * L::size;
        uint32_t b = mmp_s32(bar + i % S);
        if (lane == 0) {
            uint32_t bytes = nr * (L::rb0 + L::rb1 + (L::NP > 2 ? L::rb2 + L::rb3 : 0));
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
        }
        __syncwarp();
        const int64_t row = e + r0;
        auto cp = [&](uint8_t *dst, const uint8_t *src, int n) {
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(mmp_s32(dst)), "l"(src), "r"(n), "r"(b) : "memory");
        };
        if (lane < nr) {   // padded planes: one copy per row
            if (L::P & 1) cp(st + lane * L::rs0, W.w + (row + lane) * L::rb0, L::rb0);
            if (L::P & 2) cp(st + L::o1 + lane * L::rs1, W.s + (row + lane) * L::rb1, L::rb1);
            if (L::NP > 2 && (L::P & 4)) cp(st + L::o2 + lane * L::rs2, W.s2 + (row + lane) * L::rb2, L::rb2);
        }
        if (lane == 0) {   // the others: one copy per tile
            if (!(L::P & 1)) cp(st, W.w + row * L::rb0, nr * L::rb0);
            if (!(L::P & 2)) cp(st + L::o1, W.s + row * L::rb1, nr * L::rb1);
            if (L::NP > 2 && !(L::P & 4)) cp(st + L::o2, W.s2 + row * L::rb2, nr * L::rb2);
        }
        if (L::NP > 2 && lane == 0) cp(st + L::o3, W.s3 + row * L::rb3, nr * L::rb3);
    };
    if (threadIdx.x == 0) {
        for (int i = 0; i < S; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mmp_s32(bar + i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (w == 0)
        for (int i = 0; i < S && i < mine; i++) issue(i);
    if (ep.static_plan) asm volatile("griddepcontrol.wait;" ::: "memory");
    // activation fragments of the warp's chunks c = 8w + i: rows g (a0 / a2) and g + 8 (a1 / a3)
    const int np = plan->np[0];
    const bool va = g < np, vb = WIDE && g + 8 < np;
    const int64_t xa = va ? plan->in_row[0][g] : 0, xb = vb ? plan->in_row[0][g + 8] : 0;
    uint32_t a0[8], a1[8], a2[8], a3[8];
    float da[8], db[8];
    auto load_a = [&](int64_t xr, uint32_t *lo, uint32_t *hi, float *dx) {
        const int8_t *xp = xq.q + xr * K + w * 256;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (TYPE == QT_Q8_0) { uint2 v = *(const uint2 *)(xp + 32 * i + 8 * t); lo[i] = v.x; hi[i] = v.y; }
            else { lo[i] = *(const uint32_t *)(xp + 32 * i + 4 * t); hi[i] = *(const uint32_t *)(xp + 32 * i + 16 + 4 * t); }
        }
        const float4 *dp = (const float4 *)(xq.d + xr * (K / 32) + 8 * w);
        float4 u = dp[0], v = dp[1];
        dx[0] = u.x; dx[1] = u.y; dx[2] = u.z; dx[3] = u.w; dx[4] = v.x; dx[5] = v.y; dx[6] = v.z; dx[7] = v.w;
    };
#pragma unroll
    for (int i = 0; i < 8; i++) { a0[i] = a1[i] = a2[i] = a3[i] = 0; da[i] = db[i] = 0.f; }
    if (va) load_a(xa, a0, a2, da);
    if (vb) load_a(xb, a1, a3, db);
    for (int i = 0; i < mine; i++) {
        {   // wait for the tile
            uint32_t ok = 0, b = mmp_s32(bar + i % S), par = (i / S) & 1;
            while (!ok)
                asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                             : "=r"(ok) : "r"(b), "r"(par) : "memory");
        }
        const uint8_t *st = stages + (i % S) * L::size;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        if (TYPE == QT_Q8_0) {
            const uint8_t *wr = st + g * L::rs0 + w * 256 + 8 * t;
            uint4 h0 = *(const uint4 *)(st + L::o1 + 2 * t * L::rs1 + w * 16), h1 = *(const uint4 *)(st + L::o1 + (2 * t + 1) * L::rs1 + w * 16);
            const __half *s0 = (const __half *)&h0, *s1 = (const __half *)&h1;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint2 bv = *(const uint2 *)(wr + 32 * k);
                int d[4] = {0, 0, 0, 0};
                mma16832(d, a0[k], a1[k], a2[k], a3[k], bv.x, bv.y);
                float w0 = __half2float(s0[k]), w1 = __half2float(s1[k]);
                acc[0] += da[k] * w0 * (float)d[0];
                acc[1] += da[k] * w1 * (float)d[1];
                if (WIDE) { acc[2] += db[k] * w0 * (float)d[2]; acc[3] += db[k] * w1 * (float)d[3]; }
            }
        } else {   // Q6_K: the warp's chunks are super-block w
            const uint8_t *ql = st + g * L::rs0 + w * 128, *qh = st + L::o1 + g * L::rs1 + w * 64;
            uint4 q0 = *(const uint4 *)(st + L::o2 + 2 * t * L::rs2 + w * 16), q1 = *(const uint4 *)(st + L::o2 + (2 * t + 1) * L::rs2 + w * 16);
            const int8_t *c0 = (const int8_t *)&q0, *c1 = (const int8_t *)&q1;
            const float dd0 = __half2float(((const __half *)(st + L::o3))[2 * t * (K / 256) + w]);
            const float dd1 = __half2float(((const __half *)(st + L::o3))[(2 * t + 1) * (K / 256) + w]);
#pragma unroll
            for (int n = 0; n < 2; n++) {
                uint32_t h0 = *(const uint32_t *)(qh + 32 * n + 4 * t), h1 = *(const uint32_t *)(qh + 32 * n + 16 + 4 * t);
                uint32_t l[2][2];
#pragma unroll
                for (int j = 0; j < 2; j++) { l[j][0] = *(const uint32_t *)(ql + 64 * n + 32 * j + 4 * t); l[j][1] = *(const uint32_t *)(ql + 64 * n + 32 * j + 16 + 4 * t); }
#pragma unroll
                for (int qd = 0; qd < 4; qd++) {
                    const int k = 4 * n + qd;
                    uint32_t lo = (qd < 2 ? l[qd & 1][0] : l[qd & 1][0] >> 4) & 0x0F0F0F0F, hi = (qd < 2 ? l[qd & 1][1] : l[qd & 1][1] >> 4) & 0x0F0F0F0F;
                    uint32_t b0 = __vsub4(lo | (((h0 >> (2 * qd)) & 0x03030303) << 4), 0x20202020);
                    uint32_t b1 = __vsub4(hi | (((h1 >> (2 * qd)) & 0x03030303) << 4), 0x20202020);
                    int d[4] = {0, 0, 0, 0}, f[4] = {0, 0, 0, 0};
                    mma16816(d, a0[k], a1[k], b0);
                    mma16816(f, a2[k], a3[k], b1);
                    float p0 = (float)(c0[2 * k] * d[0] + c0[2 * k + 1] * f[0]), p1 = (float)(c1[2 * k] * d[1] + c1[2 * k + 1] * f[1]);
                    acc[0] += da[k] * p0;
                    acc[1] += da[k] * p1;
                    if (WIDE) {
                        acc[2] += db[k] * (float)(c0[2 * k] * d[2] + c0[2 * k + 1] * f[2]);
                        acc[3] += db[k] * (float)(c1[2 * k] * d[3] + c1[2 * k + 1] * f[3]);
                    }
                }
            }
            acc[0] *= dd0; acc[1] *= dd1; acc[2] *= dd0; acc[3] *= dd1;
        }
        float (*rd)[NT][8] = red[i & 1];
        rd[w][g][2 * t] = acc[0];
        rd[w][g][2 * t + 1] = acc[1];
        if (WIDE) { rd[w][g + 8][2 * t] = acc[2]; rd[w][g + 8][2 * t + 1] = acc[3]; }
        __syncthreads();   // the stage is read, the warp sums are in
        if (w == 0 && i + S < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
        if ((int)threadIdx.x < NT * 8) {
            int tk = threadIdx.x / 8, rr = threadIdx.x % 8, r = (blockIdx.x + i * gridDim.x) * 8 + rr;
            if (tk < np && r < W.rows) {
                float sum = 0.f;
#pragma unroll
                for (int k = 0; k < NW; k++) sum += rd[k][tk][rr];
                float *o = y + plan->out_row[0][tk] * ldy + r;
                *o = accumulate ? *o + sum : sum;
            }
        }
    }
    if (NW == 8 && ep.counter) {   // router epilogue (as in gemv_k): the last CTA routes the tokens
        __shared__ int last;
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            last = atomicAdd(ep.counter, 1) == gridDim.x - 1;
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        route_body(y, np, ep.gu, ep.down, ep.wts);
        if (threadIdx.x == 0) *ep.counter = 0;
    }
}
// MoE gate/up on the tensor cores, as gemv_mmp_k (tokens in M, 8 weight rows a tile, tiles bulk-copied into shared
// memory S ahead), for windows of up to 8 rows: the shared expert's 128 tiles (Q8_0) first, then 128 tiles of each
// routed expert's [gate; up] (Q4_K), one contiguous run of tiles a block, so a block reloads its activation fragments
// only where the run crosses into another expert. Q4_K chunk k of super-block w is sub-block k: nibbles (k & 1) of
// bytes 32 (k / 2) .., with scale d * sc[k] and min dmin * m[k] (the activations' per-chunk sums take the min).
#define MGU_S 3
#define MGU_RS4 (1152 + 32)                       // padded Q4_K row in shared memory (8 B reads: 2 wavefronts)
#define MGU_RS8 (2048 + 16)                       // padded Q8_0 row
#define MGU_STAGE (8 * MGU_RS8 + 8 * (64 * 2 + 16))
__global__ void __launch_bounds__(256) moe_gu_mmp_k(QW A, QW B, const Plan *plan, QX xq, float *gu, int T) {
    extern __shared__ __align__(128) uint8_t sm[];
    unsigned long long *bar = (unsigned long long *)sm;
    float (*red)[8][8][8] = (float (*)[8][8][8])(sm + 128);
    uint8_t *stages = sm + 128 + 2 * 8 * 8 * 8 * 4;
    asm volatile("griddepcontrol.launch_dependents;");
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3;
    if (threadIdx.x == 0) {
        for (int i = 0; i < MGU_S; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mmp_s32(bar + i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // block b's tiles: the shared expert's tile b (b < 128; static, so issued before the grid dependency wait), then
    // its run of the routed tiles [b * per, ...) (tile numbers 128 + routed index)
    const int hs = blockIdx.x < 128;
    int ng = 0, per = 0, r0 = 0, mine = hs;
    auto tile_of = [&](int i) { return i < hs ? (int)blockIdx.x : 128 + r0 + i - hs; };
    auto issue = [&](int i) {   // warp 0: the block's tile i into stage i % S
        int tile = tile_of(i);
        uint8_t *st = stages + (i % MGU_S) * MGU_STAGE;
        uint32_t b = mmp_s32(bar + i % MGU_S);
        bool sh = tile < 128;
        if (lane == 0) {
            uint32_t bytes = sh ? 8 * (2048 + 128) : 8 * 1152;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
        }
        __syncwarp();
        auto cp = [&](uint8_t *dst, const uint8_t *src, int n) {
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(mmp_s32(dst)), "l"(src), "r"(n), "r"(b) : "memory");
        };
        if (lane < 8) {
            if (sh) {
                int64_t row = (int64_t)tile * 8 + lane;
                cp(st + lane * MGU_RS8, B.w + row * 2048, 2048);
                cp(st + 8 * MGU_RS8 + lane * 144, B.s + row * 128, 128);
            } else {
                int j = tile - 128;
                int64_t row = (int64_t)plan->expert[j / 128] * 1024 + (j % 128) * 8 + lane;
                cp(st + lane * MGU_RS4, A.w + row * 1152, 1152);
            }
        }
    };
    if (w == 0 && hs) issue(0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    ng = plan->n_groups;
    per = (ng * 128 + gridDim.x - 1) / gridDim.x;
    r0 = blockIdx.x * per;
    mine = hs + max(0, min(per, ng * 128 - r0));
    if (w == 0)
        for (int i = hs; i < MGU_S && i < mine; i++) issue(i);
    uint32_t a0[8], a2[8];
    float da[8], sa[8];
    int cur = -2;   // the group whose fragments are loaded (-1: the shared expert)
    for (int i = 0; i < mine; i++) {
        const int tile = tile_of(i), gi = tile < 128 ? -1 : (tile - 128) / 128;
        const int np = gi < 0 ? T : plan->np[gi];
        if (gi != cur) {   // activation fragments of token g (rows g + 8 are zero): chunks 8w .. 8w + 7
            cur = gi;
#pragma unroll
            for (int k = 0; k < 8; k++) { a0[k] = a2[k] = 0; da[k] = sa[k] = 0.f; }
            if (g < np) {
                const int64_t xr = gi < 0 ? g : plan->in_row[gi][g];
                const int8_t *xp = xq.q + xr * 2048 + w * 256;
#pragma unroll
                for (int k = 0; k < 8; k++) { uint2 v = *(const uint2 *)(xp + 32 * k + 8 * t); a0[k] = v.x; a2[k] = v.y; }
                const float4 *dp = (const float4 *)(xq.d + xr * 64 + 8 * w);
                float4 u = dp[0], v = dp[1];
                da[0] = u.x; da[1] = u.y; da[2] = u.z; da[3] = u.w; da[4] = v.x; da[5] = v.y; da[6] = v.z; da[7] = v.w;
                const float4 *spp = (const float4 *)(xq.s + xr * 128 + 16 * w);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float4 z = spp[q];
                    sa[2 * q] = z.x + z.y;
                    sa[2 * q + 1] = z.z + z.w;
                }
            }
        }
        {
            uint32_t ok = 0, b = mmp_s32(bar + i % MGU_S), par = (i / MGU_S) & 1;
            while (!ok)
                asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                             : "=r"(ok) : "r"(b), "r"(par) : "memory");
        }
        const uint8_t *st = stages + (i % MGU_S) * MGU_STAGE;
        float acc0 = 0.f, acc1 = 0.f;
        if (gi < 0) {   // Q8_0: chunk k = bytes 32k .. of the warp's 256
            const uint8_t *wr = st + g * MGU_RS8 + w * 256 + 8 * t;
            uint4 h0 = *(const uint4 *)(st + 8 * MGU_RS8 + 2 * t * 144 + w * 16), h1 = *(const uint4 *)(st + 8 * MGU_RS8 + (2 * t + 1) * 144 + w * 16);
            const __half *s0 = (const __half *)&h0, *s1 = (const __half *)&h1;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint2 bv = *(const uint2 *)(wr + 32 * k);
                int d[4] = {0, 0, 0, 0};
                mma16832(d, a0[k], 0, a2[k], 0, bv.x, bv.y);
                acc0 += da[k] * __half2float(s0[k]) * (float)d[0];
                acc1 += da[k] * __half2float(s1[k]) * (float)d[1];
            }
        } else {   // Q4_K super-block w: header of weight rows 2t, 2t + 1
            const uint8_t *wr = st + g * MGU_RS4 + w * 144 + 16 + 8 * t;
            const uint8_t *h0 = st + 2 * t * MGU_RS4 + w * 144, *h1 = h0 + MGU_RS4;
            const float D0 = h2f(h0), M0 = h2f(h0 + 2), D1 = h2f(h1), M1 = h2f(h1 + 2);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint2 bv = *(const uint2 *)(wr + 32 * (k / 2));
                uint32_t b0 = (bv.x >> (4 * (k & 1))) & 0x0F0F0F0F, b1 = (bv.y >> (4 * (k & 1))) & 0x0F0F0F0F;
                int d[4] = {0, 0, 0, 0};
                mma16832(d, a0[k], 0, a2[k], 0, b0, b1);
                int sc0, m0, sc1, m1;
                scale_min_k4(k, h0 + 4, sc0, m0);
                scale_min_k4(k, h1 + 4, sc1, m1);
                acc0 += D0 * sc0 * da[k] * (float)d[0] - M0 * m0 * sa[k];
                acc1 += D1 * sc1 * da[k] * (float)d[1] - M1 * m1 * sa[k];
            }
        }
        float (*rd)[8][8] = red[i & 1];
        rd[w][g][2 * t] = acc0;
        rd[w][g][2 * t + 1] = acc1;
        __syncthreads();   // the stage is read, the warp sums are in
        if (w == 0 && i + MGU_S < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + MGU_S);
        }
        if ((int)threadIdx.x < 64) {
            int tk = threadIdx.x / 8, rr = threadIdx.x % 8;
            if (tk < np) {
                float sum = 0.f;
#pragma unroll
                for (int k = 0; k < 8; k++) sum += rd[k][tk][rr];
                int r = (gi < 0 ? tile : (tile - 128) % 128) * 8 + rr;
                int orow = gi < 0 ? T * 8 + tk : plan->out_row[gi][tk];
                gu[(int64_t)orow * 1024 + r] = sum;
            }
        }
    }
}
// MoE down on the tensor cores, as moe_gu_mmp_k: K = 512 is two super-blocks, so a tile is 32 weight rows and warp w
// takes rows 8 (w / 2) .. + 8 and super-block w % 2. The input is the SwiGLU rows (int8, 512 wide, one per gu row):
// the shared expert's (Q8_0) 64 tiles first, then 64 of each routed expert's (Q4_K).
#define MDN_RS4 (288 + 32)
#define MDN_RS8 (512 + 16)
#define MDN_STAGE (32 * MDN_RS8 + 32 * (16 * 2 + 16))
__global__ void __launch_bounds__(256) moe_dn_mmp_k(QW A, QW B, const Plan *plan, QX xq, float *ye, float *sh, int T) {
    extern __shared__ __align__(128) uint8_t sm[];
    unsigned long long *bar = (unsigned long long *)sm;
    float (*red)[8][8][8] = (float (*)[8][8][8])(sm + 128);
    uint8_t *stages = sm + 128 + 2 * 8 * 8 * 8 * 4;
    asm volatile("griddepcontrol.launch_dependents;");
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3, rg = w >> 1, sb = w & 1;
    if (threadIdx.x == 0) {
        for (int i = 0; i < MGU_S; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mmp_s32(bar + i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int hs = blockIdx.x < 64;
    int ng = 0, per = 0, r0 = 0, mine = hs;
    auto tile_of = [&](int i) { return i < hs ? (int)blockIdx.x : 64 + r0 + i - hs; };
    auto issue = [&](int i) {
        int tile = tile_of(i);
        uint8_t *st = stages + (i % MGU_S) * MDN_STAGE;
        uint32_t b = mmp_s32(bar + i % MGU_S);
        bool shd = tile < 64;
        if (lane == 0) {
            uint32_t bytes = shd ? 32 * (512 + 32) : 32 * 288;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
        }
        __syncwarp();
        auto cp = [&](uint8_t *dst, const uint8_t *src, int n) {
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(mmp_s32(dst)), "l"(src), "r"(n), "r"(b) : "memory");
        };
        if (shd) {
            int64_t row = (int64_t)tile * 32 + lane;
            cp(st + lane * MDN_RS8, B.w + row * 512, 512);
            cp(st + 32 * MDN_RS8 + lane * 48, B.s + row * 32, 32);
        } else {
            int j = tile - 64;
            int64_t row = (int64_t)plan->expert[j / 64] * 2048 + (j % 64) * 32 + lane;
            cp(st + lane * MDN_RS4, A.w + row * 288, 288);
        }
    };
    if (w == 0 && hs) issue(0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    ng = plan->n_groups;
    per = (ng * 64 + gridDim.x - 1) / gridDim.x;
    r0 = blockIdx.x * per;
    mine = hs + max(0, min(per, ng * 64 - r0));
    if (w == 0)
        for (int i = hs; i < MGU_S && i < mine; i++) issue(i);
    uint32_t a0[8], a2[8];
    float da[8], sa[8];
    int cur = -2;
    for (int i = 0; i < mine; i++) {
        const int tile = tile_of(i), gi = tile < 64 ? -1 : (tile - 64) / 64;
        const int np = gi < 0 ? T : plan->np[gi];
        if (gi != cur) {   // token g's SwiGLU row, chunks 8 sb .. 8 sb + 7
            cur = gi;
#pragma unroll
            for (int k = 0; k < 8; k++) { a0[k] = a2[k] = 0; da[k] = sa[k] = 0.f; }
            if (g < np) {
                const int64_t xr = gi < 0 ? T * 8 + g : plan->in_row[gi][g];
                const int8_t *xp = xq.q + xr * 512 + sb * 256;
#pragma unroll
                for (int k = 0; k < 8; k++) { uint2 v = *(const uint2 *)(xp + 32 * k + 8 * t); a0[k] = v.x; a2[k] = v.y; }
                const float4 *dp = (const float4 *)(xq.d + xr * 16 + 8 * sb);
                float4 u = dp[0], v = dp[1];
                da[0] = u.x; da[1] = u.y; da[2] = u.z; da[3] = u.w; da[4] = v.x; da[5] = v.y; da[6] = v.z; da[7] = v.w;
                const float4 *spp = (const float4 *)(xq.s + xr * 32 + 16 * sb);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float4 z = spp[q];
                    sa[2 * q] = z.x + z.y;
                    sa[2 * q + 1] = z.z + z.w;
                }
            }
        }
        {
            uint32_t ok = 0, b = mmp_s32(bar + i % MGU_S), par = (i / MGU_S) & 1;
            while (!ok)
                asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                             : "=r"(ok) : "r"(b), "r"(par) : "memory");
        }
        const uint8_t *st = stages + (i % MGU_S) * MDN_STAGE;
        float acc0 = 0.f, acc1 = 0.f;
        if (gi < 0) {
            const uint8_t *wr = st + (8 * rg + g) * MDN_RS8 + sb * 256 + 8 * t;
            uint4 h0 = *(const uint4 *)(st + 32 * MDN_RS8 + (8 * rg + 2 * t) * 48 + sb * 16), h1 = *(const uint4 *)(st + 32 * MDN_RS8 + (8 * rg + 2 * t + 1) * 48 + sb * 16);
            const __half *s0 = (const __half *)&h0, *s1 = (const __half *)&h1;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint2 bv = *(const uint2 *)(wr + 32 * k);
                int d[4] = {0, 0, 0, 0};
                mma16832(d, a0[k], 0, a2[k], 0, bv.x, bv.y);
                acc0 += da[k] * __half2float(s0[k]) * (float)d[0];
                acc1 += da[k] * __half2float(s1[k]) * (float)d[1];
            }
        } else {
            const uint8_t *wr = st + (8 * rg + g) * MDN_RS4 + sb * 144 + 16 + 8 * t;
            const uint8_t *h0 = st + (8 * rg + 2 * t) * MDN_RS4 + sb * 144, *h1 = h0 + MDN_RS4;
            const float D0 = h2f(h0), M0 = h2f(h0 + 2), D1 = h2f(h1), M1 = h2f(h1 + 2);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint2 bv = *(const uint2 *)(wr + 32 * (k / 2));
                uint32_t b0 = (bv.x >> (4 * (k & 1))) & 0x0F0F0F0F, b1 = (bv.y >> (4 * (k & 1))) & 0x0F0F0F0F;
                int d[4] = {0, 0, 0, 0};
                mma16832(d, a0[k], 0, a2[k], 0, b0, b1);
                int sc0, m0, sc1, m1;
                scale_min_k4(k, h0 + 4, sc0, m0);
                scale_min_k4(k, h1 + 4, sc1, m1);
                acc0 += D0 * sc0 * da[k] * (float)d[0] - M0 * m0 * sa[k];
                acc1 += D1 * sc1 * da[k] * (float)d[1] - M1 * m1 * sa[k];
            }
        }
        float (*rd)[8][8] = red[i & 1];   // [warp][token][row of the warp's 8]
        rd[w][g][2 * t] = acc0;
        rd[w][g][2 * t + 1] = acc1;
        __syncthreads();
        if (w == 0 && i + MGU_S < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + MGU_S);
        }
        {   // 4 row groups x 8 tokens x 8 rows: one thread each
            int q = threadIdx.x, rgq = q / 64, tk = (q / 8) % 8, rr = q % 8;
            if (tk < np) {
                float sum = rd[2 * rgq][tk][rr] + rd[2 * rgq + 1][tk][rr];
                int r = (gi < 0 ? tile : (tile - 64) % 64) * 32 + 8 * rgq + rr;
                if (gi < 0) sh[(int64_t)tk * 2048 + r] = sum;
                else ye[(int64_t)plan->out_row[gi][tk] * 2048 + r] = sum;
            }
        }
    }
}
// MoE gate/up or down for windows of 1..4 rows, dp4a: weight row K is K / 512 16-weight parts per lane, so a warp
// takes R rows of one group at once (all R x K / 512 weight loads in flight together; the shared expert's, whose plan
// is static, before the grid dependency wait) and reduce-scatters its R x NP sums. blockIdx.y: groups [0, T * 8) of
// the routed plan (A, Q4_K), then the shared expert (B, Q8_0: input rows xs0 + i, output rows ys[i]).
template <int R, int NP, int K>
__global__ void __launch_bounds__(256) moe_small_k(QW A, QW B, const Plan *plan, QX xq, float *y, int64_t ldy, int xs0, float *ys,
                                                  int T) {
    asm volatile("griddepcontrol.launch_dependents;");
    constexpr int N = R * NP, KP = K / 512;   // sums per warp (a power of two <= 32), parts per lane
    const int lane = threadIdx.x % WARP, r0 = (blockIdx.x * 8 + threadIdx.x / WARP) * R;
    const bool shd = blockIdx.y == T * 8;
    int w[R][KP][4];
    float dw[R][KP], mw[R][KP];
    if (shd)
#pragma unroll
        for (int j = 0; j < R; j++)
#pragma unroll
            for (int k = 0; k < KP; k++) load_part_q<QT_Q8_0>(B, r0 + j, lane + 32 * k, w[j][k], dw[j][k], mw[j][k]);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int np = T;
    if (!shd) {
        const int g = blockIdx.y;
        if (g >= plan->n_groups) return;
        np = plan->np[g];
        const int64_t e = (int64_t)plan->expert[g] * A.rows;
#pragma unroll
        for (int j = 0; j < R; j++)
#pragma unroll
            for (int k = 0; k < KP; k++) load_part_q<QT_Q4_K>(A, e + r0 + j, lane + 32 * k, w[j][k], dw[j][k], mw[j][k]);
    }
    float v[N];
#pragma unroll
    for (int i = 0; i < N; i++) v[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NP; i++) {
        if (i >= np) break;
        const int64_t xr = shd ? xs0 + i : plan->in_row[blockIdx.y][i];
#pragma unroll
        for (int k = 0; k < KP; k++) {
            const int p = lane + 32 * k;
            const int4 q = *(const int4 *)(xq.q + xr * K + p * 16);
            const float xd = xq.d[xr * (K / 32) + p / 2], xs = xq.s[xr * (K / 16) + p];
#pragma unroll
            for (int j = 0; j < R; j++) {
                int dot = __dp4a(w[j][k][0], q.x, 0);
                dot = __dp4a(w[j][k][1], q.y, dot);
                dot = __dp4a(w[j][k][2], q.z, dot);
                dot = __dp4a(w[j][k][3], q.w, dot);
                v[j * NP + i] += dw[j][k] * xd * (float)dot - mw[j][k] * xs;
            }
        }
    }
    // reduce-scatter: halving the value set per lane bit (16, 8, ..) leaves sum `lane >> LB` partial on each lane, the
    // remaining LB lane bits are summed
#pragma unroll
    for (int n = N / 2, b = 16; n >= 1; n /= 2, b /= 2) {
        const bool hi = lane & b;
#pragma unroll
        for (int k = 0; k < n; k++) v[k] = (hi ? v[k + n] : v[k]) + __shfl_xor_sync(0xffffffff, hi ? v[k] : v[k + n], b);
    }
    constexpr int LB = N >= 32 ? 0 : N >= 16 ? 1 : N >= 8 ? 2 : N >= 4 ? 3 : N >= 2 ? 4 : 5;
#pragma unroll
    for (int b = 1; b < (1 << LB); b *= 2) v[0] += __shfl_xor_sync(0xffffffff, v[0], b);
    const int k = lane >> LB, j = k / NP, i = k % NP;
    if ((lane & ((1 << LB) - 1)) == 0 && i < np) {
        if (shd) ys[(int64_t)i * ldy + r0 + j] = v[0];
        else y[(int64_t)plan->out_row[blockIdx.y][i] * ldy + r0 + j] = v[0];
    }
}
template <int R, int K>
static void moe_small(const QW &A, const QW &B, const Plan *plan, QX xq, float *y, int64_t ldy, int xs0, float *ys, int T, cudaStream_t st) {
    dim3 grid(A.rows / (8 * R), T * 8 + 1);
    if (T == 1) launch(moe_small_k<R, 1, K>, grid, dim3(256), st, A, B, plan, xq, y, ldy, xs0, ys, T);
    else if (T == 2) launch(moe_small_k<R, 2, K>, grid, dim3(256), st, A, B, plan, xq, y, ldy, xs0, ys, T);
    else launch(moe_small_k<R, 4, K>, grid, dim3(256), st, A, B, plan, xq, y, ldy, xs0, ys, T);
}
extern "C" int k_moe_dn(QW A, QW B, const Plan *plan, QX xq, float *ye, float *sh, int T, cudaStream_t st) {
    static int off = getenv("QWEN4_NOMDN") != NULL;
    static int nosmall = getenv("QWEN4_NOMOE_SMALL") != NULL;   // A/B: below T = 4 the dp4a pair, T = 4 the kernel below
    if (off || T > 8 || A.type != QT_Q4_K || B.type != QT_Q8_0 || A.cols != 512 || A.rows != 2048 || B.rows != 2048 || B.cols != 512) return 0;
    // up to 4 rows the row-batched dp4a kernel (TBENCH T=2 / 3 / 4: -50 / -200 / -180 us against the dp4a pair and the
    // tensor-core kernel below); from 5 rows the tensor-core kernel (T=6 / 8: 50 / 115 us faster)
    if (T <= 4 && !nosmall) {
        moe_small<4, 512>(A, B, plan, xq, ye, 2048, T * 8, sh, T, st);
        return 1;
    }
    if (T < 4) return 0;
    const int smem = 128 + 2 * 8 * 8 * 8 * 4 + MGU_S * MDN_STAGE;
    static int grid = 0;
    if (!grid) {
        cudaFuncSetAttribute(moe_dn_mmp_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        int occ = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, moe_dn_mmp_k, 256, smem);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
        grid = (occ < 1 ? 1 : occ) * nsm;
    }
    launch_smem(moe_dn_mmp_k, dim3(grid), dim3(256), smem, st, A, B, plan, xq, ye, sh, T);
    return 1;
}
extern "C" int k_moe_gu(QW A, QW B, const Plan *plan, QX xq, float *gu, int T, cudaStream_t st) {
    static int off = getenv("QWEN4_NOMGU") != NULL;
    if (off || T > 8 || A.type != QT_Q4_K || B.type != QT_Q8_0 || A.cols != 2048 || A.rows != 1024 || B.rows != 1024 || B.cols != 2048) return 0;
    static int nosmall = getenv("QWEN4_NOMOE_SMALL") != NULL;
    // 1-2 rows: the row-batched dp4a kernel (TBENCH T=1 / 2: -30 us each; T=3 / 4: +55 / +80 us); the shared expert's
    // rows are gu rows T * 8 + i
    if (T <= 2 && !nosmall) {
        moe_small<2, 2048>(A, B, plan, xq, gu, 1024, 0, gu + (int64_t)T * 8 * 1024, T, st);
        return 1;
    }
    const int smem = 128 + 2 * 8 * 8 * 8 * 4 + MGU_S * MGU_STAGE;
    static int grid = 0;
    if (!grid) {
        cudaFuncSetAttribute(moe_gu_mmp_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        int occ = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, moe_gu_mmp_k, 256, smem);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
        grid = (occ < 1 ? 1 : occ) * nsm;
    }
    launch_smem(moe_gu_mmp_k, dim3(grid), dim3(256), smem, st, A, B, plan, xq, gu, T);
    return 1;
}
template <int TYPE, int NW, int S, bool WIDE>
static void gemv_mmp(const QW &W, const Plan *plan, QX xq, float *y, int64_t ldy, int acc, GemvOpt sp, cudaStream_t st) {
    constexpr int NT = WIDE ? 16 : 8;
    const int smem = 128 + 2 * NW * NT * 8 * 4 + S * MmpLay<TYPE, NW * 256>::size;
    static int grid = 0;
    if (!grid) {
        cudaFuncSetAttribute(gemv_mmp_k<TYPE, NW, S, WIDE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        int occ = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemv_mmp_k<TYPE, NW, S, WIDE>, NW * WARP, smem);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
        grid = (occ < 1 ? 1 : occ) * nsm;
    }
    // as few blocks as give the same number of tiles per block: every block reads all of x once
    int ntiles = (W.rows + 7) / 8, per = (ntiles + grid - 1) / grid;
    launch_smem(gemv_mmp_k<TYPE, NW, S, WIDE>, dim3((ntiles + per - 1) / per), dim3(NW * WARP), smem, st, W, plan, xq, y, ldy, acc, sp);
}
template <int TYPE, bool WIDE>
static void gemv_mmp_w(const QW &W, const Plan *plan, QX xq, float *y, int64_t ldy, int acc, GemvOpt ep, cudaStream_t st) {
    if (W.cols == 4096) gemv_mmp<TYPE, 16, 2, WIDE>(W, plan, xq, y, ldy, acc, ep, st);
    else gemv_mmp<TYPE, 8, 2, WIDE>(W, plan, xq, y, ldy, acc, ep, st);
}
static int mmp_range(int which) {   // QWEN4_MMP=lo,hi: window widths on the tensor-core dense GEMV (0,0 = off)
    static int lo = -1, hi = -1;
    if (lo < 0) {
        lo = 1; hi = 16;
        if (getenv("QWEN4_MMP")) sscanf(getenv("QWEN4_MMP"), "%d,%d", &lo, &hi);
    }
    return which ? hi : lo;
}

// y[out_row] (+)= W[expert] . f(x[in_row]) for every (group, pair) of the plan.
// ngroups: grid size (groups beyond plan->n_groups exit at once); np: max pairs per group.
// If xq.q is set and W is an integer-quantized type, the int8 path is used and x / mode are ignored.
// ep.counter set (the router: F32 / BF16, or Q8_0): route the tokens in the same launch (Q8_0 beyond 8 rows: a second one).
extern "C" void k_gemv(QW W, const Plan *plan, int ngroups, int np, int mode, const float *x, int64_t ldx, QX xq,
                       float *y, int64_t ldy, int acc, GemvOpt ep, cudaStream_t st) {
    if (use_mma < 0) use_mma = getenv("QWEN4_NOMMA") == NULL;
    // tensor cores for wide windows, where they win: enough row tiles to fill the GPU and K not too long (each warp
    // walks its K slice serially); the rest stays on the split-K dp4a kernel
    static int min_tiles = getenv("QWEN4_MMA_TILES") ? atoi(getenv("QWEN4_MMA_TILES")) : 128;
    static int max_k = getenv("QWEN4_MMA_MAXK") ? atoi(getenv("QWEN4_MMA_MAXK")) : 8192;
    bool mma_ok = (int64_t)(W.rows / 16) * ngroups >= min_tiles && W.cols <= max_k;
    // dense Q8_0 / Q6_K (and the router with its routing epilogue, up to 8 rows): the persistent tensor-core kernel
    if (xq.q && (W.type == QT_Q8_0 || W.type == QT_Q6_K) && ngroups == 1 && np >= mmp_range(0) && np <= mmp_range(1) &&
        (W.cols == 2048 || W.cols == 4096) && (!ep.counter || (W.cols == 2048 && np <= 8))) {
        if (W.type == QT_Q8_0) np <= 8 ? gemv_mmp_w<QT_Q8_0, false>(W, plan, xq, y, ldy, acc, ep, st) : gemv_mmp_w<QT_Q8_0, true>(W, plan, xq, y, ldy, acc, ep, st);
        else np <= 8 ? gemv_mmp_w<QT_Q6_K, false>(W, plan, xq, y, ldy, acc, ep, st) : gemv_mmp_w<QT_Q6_K, true>(W, plan, xq, y, ldy, acc, ep, st);
        return;
    }
    if (np > 4) ep.static_plan = 0;   // (the other kernels' L2 prefetch costs a little at T >= 8)
    if (xq.q && W.type <= QT_Q6_K && np >= MMA_MIN && use_mma && mma_ok && !ep.counter && W.cols % 256 == 0) {
        switch (W.type) {
        case QT_Q8_0: gemv_mma<QT_Q8_0>(W, plan, ngroups, np, xq, y, ldy, acc, st); break;
        case QT_Q4_K: gemv_mma<QT_Q4_K>(W, plan, ngroups, np, xq, y, ldy, acc, st); break;
        case QT_Q5_K: gemv_mma<QT_Q5_K>(W, plan, ngroups, np, xq, y, ldy, acc, st); break;
        case QT_Q6_K: gemv_mma<QT_Q6_K>(W, plan, ngroups, np, xq, y, ldy, acc, st); break;
        }
    } else if (xq.q && W.type <= QT_Q6_K) {
        if (ep.counter && np > 4) {   // no routing epilogue for this width: route in a launch of its own
            GemvOpt e2 = ep;
            e2.counter = NULL;
            k_gemv(W, plan, ngroups, np, mode, x, ldx, xq, y, ldy, acc, e2, st);
            k_moe_route(y, np, ep.gu, ep.down, ep.wts, st);
            return;
        }
        switch (W.type) {
        case QT_Q8_0: gemv_np<QT_Q8_0, XM_NONE, true>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
        case QT_Q4_K: gemv_np<QT_Q4_K, XM_NONE, true>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
        case QT_Q5_K: gemv_np<QT_Q5_K, XM_NONE, true>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
        case QT_Q6_K: gemv_np<QT_Q6_K, XM_NONE, true>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st); break;
        }
    } else if (mode == XM_SWIGLU) gemv_type<XM_SWIGLU>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st);
    else if (mode == XM_SILU4) gemv_type<XM_SILU4>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st);
    else gemv_type<XM_NONE>(W, plan, ngroups, np, x, ldx, xq, y, ldy, acc, ep, st);
}

// k_gemv2: A (plan pa, nga grid groups) and B (plan pb, ngb grid groups) in one launch; int8 input only.
// Supported pairs: A in {Q4_K, Q5_K, Q6_K} (routed experts), B = Q8_0 (shared expert).
template <int TA, int NP>
static void gemv2_wpr(const QW &A, const Plan *pa, int nga, float *ya, int64_t ldya, const QW &B, const Plan *pb, int ngb,
                      float *yb, int64_t ldyb, QX xq, cudaStream_t st) {
    int wpr = pick_wpr((int64_t)A.rows * nga + (int64_t)B.rows * ngb, A.cols), th = GEMV_WARPS * WARP;
    int rows = A.rows > B.rows ? A.rows : B.rows;
    dim3 grid((rows + GEMV_WARPS / wpr - 1) / (GEMV_WARPS / wpr), nga + ngb);
    if (wpr == 1) launch(gemv2_k<TA, QT_Q8_0, NP, 1>, grid, dim3(th), st, A, pa, nga, ya, ldya, B, pb, yb, ldyb, xq);
    else if (wpr == 4) launch(gemv2_k<TA, QT_Q8_0, NP, 4>, grid, dim3(th), st, A, pa, nga, ya, ldya, B, pb, yb, ldyb, xq);
    else launch(gemv2_k<TA, QT_Q8_0, NP, 8>, grid, dim3(th), st, A, pa, nga, ya, ldya, B, pb, yb, ldyb, xq);
}
template <int TA>
static void gemv2_np(const QW &A, const Plan *pa, int nga, float *ya, int64_t ldya, const QW &B, const Plan *pb, int ngb,
                     float *yb, int64_t ldyb, int np, QX xq, cudaStream_t st) {
    if (np <= 1) gemv2_wpr<TA, 1>(A, pa, nga, ya, ldya, B, pb, ngb, yb, ldyb, xq, st);
    else if (np <= 2) gemv2_wpr<TA, 2>(A, pa, nga, ya, ldya, B, pb, ngb, yb, ldyb, xq, st);
    else if (np <= 4) gemv2_wpr<TA, 4>(A, pa, nga, ya, ldya, B, pb, ngb, yb, ldyb, xq, st);
    else if (np <= 8) gemv2_wpr<TA, 8>(A, pa, nga, ya, ldya, B, pb, ngb, yb, ldyb, xq, st);
    else gemv2_wpr<TA, 16>(A, pa, nga, ya, ldya, B, pb, ngb, yb, ldyb, xq, st);
}
extern "C" int k_gemv2(QW A, const Plan *pa, int nga, float *ya, int64_t ldya, QW B, const Plan *pb, int ngb, float *yb, int64_t ldyb,
                       int np, QX xq, cudaStream_t st) {
    if (!xq.q || B.type != QT_Q8_0 || A.cols != B.cols) return 0;
    if (np >= MMA_MIN && use_mma != 0 && !getenv("QWEN4_NOMMA")) {   // wide window: the tensor-core kernel
        if (A.cols > 2048) return 0;
        dim3 grid(((A.rows > B.rows ? A.rows : B.rows) + 15) / 16, nga + ngb);
        bool two = np > 8;
#define G2(TA) (two ? launch(gemv2_mma_k<TA, QT_Q8_0, 2>, grid, dim3(256), st, A, pa, nga, ya, ldya, B, pb, yb, ldyb, xq) \
                    : launch(gemv2_mma_k<TA, QT_Q8_0, 1>, grid, dim3(256), st, A, pa, nga, ya, ldya, B, pb, yb, ldyb, xq))
        switch (A.type) {
        case QT_Q4_K: G2(QT_Q4_K); return 1;
        case QT_Q5_K: G2(QT_Q5_K); return 1;
        case QT_Q6_K: G2(QT_Q6_K); return 1;
        }
#undef G2
        return 0;
    }
    switch (A.type) {
    case QT_Q4_K: gemv2_np<QT_Q4_K>(A, pa, nga, ya, ldya, B, pb, ngb, yb, ldyb, np, xq, st); return 1;
    case QT_Q5_K: gemv2_np<QT_Q5_K>(A, pa, nga, ya, ldya, B, pb, ngb, yb, ldyb, np, xq, st); return 1;
    case QT_Q6_K: gemv2_np<QT_Q6_K>(A, pa, nga, ya, ldya, B, pb, ngb, yb, ldyb, np, xq, st); return 1;
    }
    return 0;
}

// Activation quantization for the int8 path (per 32 columns, like Q8_1): one warp per 32 columns of one row.
template <int MODE>
__global__ void quant_x_k(const float *x, int64_t ldx, int cols, QX out) {
    PDL_ENTRY();
    int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;   // cols is a multiple of 32: whole warps exit
    float v = x[r * ldx + c];
    if (MODE == XM_SWIGLU) v = silu(v) * x[r * ldx + cols + c];
    else if (MODE == XM_SILU4) v = silu(v * 0.25f);
    quant32(v, out, r, cols, c);
}
extern "C" void k_quant_x(const float *x, int64_t ldx, int mode, int rows, int cols, QX out, cudaStream_t st) {
    dim3 grid((cols + 255) / 256, rows);
    if (mode == XM_SWIGLU) launch(quant_x_k<XM_SWIGLU>, grid, dim3(256), st, x, ldx, cols, out);
    else if (mode == XM_SILU4) launch(quant_x_k<XM_SILU4>, grid, dim3(256), st, x, ldx, cols, out);
    else launch(quant_x_k<XM_NONE>, grid, dim3(256), st, x, ldx, cols, out);
}

// ---------------------------------------------------------------------------------------------------------------
// Embedding: rows of the token table, repeated into the 4 hyper-connection streams. Also used for PLE rows. The tables
// are IQ4_NL in the UD-Q4_K_XL file and Q8_0 in the larger ones (UD-Q6_K_XL, UD-Q8_K_XL): k_set_table_types says which.
// Both have 32-value blocks led by an fp16 scale: IQ4_NL 18 bytes (16 nibbles into a 16-entry codebook), Q8_0 34 bytes.
// ---------------------------------------------------------------------------------------------------------------
__constant__ int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ float deq_iq4nl(const uint8_t *row, int c) {   // element c of an IQ4_NL row
    const uint8_t *b = row + (c / 32) * 18;
    int i = c % 32;
    uint8_t q = b[2 + (i & 15)];
    return h2f(b) * kvalues_iq4nl[i < 16 ? (q & 0xF) : (q >> 4)];
}
__device__ __forceinline__ float deq_q8_0(const uint8_t *row, int c) {   // element c of a Q8_0 row
    const uint8_t *b = row + (c / 32) * 34;
    return h2f(b) * (float)(int8_t)b[2 + c % 32];
}
__device__ __forceinline__ float deq_tab(const uint8_t *row, int c, int q8) { return q8 ? deq_q8_0(row, c) : deq_iq4nl(row, c); }
static int embed_q8, ple_q8;   // the token table's and the PLE table's type: 0 IQ4_NL, 1 Q8_0
extern "C" void k_set_table_types(int embed_is_q8, int ple_is_q8) { embed_q8 = embed_is_q8; ple_q8 = ple_is_q8; }
__global__ void embed_k(const uint8_t *table, const int *tokens, const int *pos, float *h, int hidden, int hc, int q8) {
    PDL_ENTRY();
    int t = blockIdx.x;
    int tok = tokens[*pos + t];
    const uint8_t *row = table + (int64_t)tok * (hidden / 32 * (q8 ? 34 : 18));
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float v = deq_tab(row, c, q8);
        for (int s = 0; s < hc; s++) h[(int64_t)t * hidden * hc + s * hidden + c] = v;
    }
}
extern "C" void k_embed(const uint8_t *table, const int *tokens, const int *pos, float *h, int T, cudaStream_t st) {
    launch(embed_k, dim3(T), dim3(256), st, table, tokens, pos, h, HIDDEN, HC, embed_q8);
}
// image rows (bf16 [n][2048], host-mapped) in place of n token embeddings, into every hyper-connection stream
__global__ void img_embed_k(const __nv_bfloat16 *src, float *h, int hidden, int hc) {
    PDL_ENTRY();
    int t = blockIdx.x;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float v = __bfloat162float(src[(int64_t)t * hidden + c]);
        for (int s = 0; s < hc; s++) h[(int64_t)t * hidden * hc + s * hidden + c] = v;
    }
}
extern "C" void k_img_embed(const void *src, float *h, int n, cudaStream_t st) {
    launch(img_embed_k, dim3(n), dim3(256), st, (const __nv_bfloat16 *)src, h, HIDDEN, HC);
}

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connections. Residual h is [T][4*2048].
//   read : xn = groupnorm(h); o = down_inject(xn) [260]; mix = sigmoid(up(silu(o[:256]/4)));
//          x = mean_s(mix_s * xn_s); inject = 2*sigmoid(o[256:]/4)
//   write: h_s += inject_s * y
// ---------------------------------------------------------------------------------------------------------------
// xn = per-group RMSNorm of h (one block per (t, stream)); optionally first applies h += inject * y
// y is either the layer output, or (ye != NULL) the shared-expert output to be combined with the routed ones:
// y = sigmoid(shared gate logit) * y + sum_k wts[k] * ye[t*8+k] (the MoE combine, fused here)
__global__ void hc_norm_k(float *h, const float *y, const float *ye, const float *wts, const float *lg, const float *o, int ldo,
                          const float *w, float *xn, QX xq, float eps) {
    PDL_ENTRY();
    int t = blockIdx.x, s = blockIdx.y;
    float *hr = h + (int64_t)t * HC * HIDDEN + s * HIDDEN;
    float inj = y ? 2.f * sigm(o[t * ldo + HC_RANK + s] * 0.25f) : 0.f;
    float gsh = ye ? sigm(lg[t * 257 + 256]) : 1.f, wk[8];
    if (ye)
        for (int k = 0; k < 8; k++) wk[k] = wts[t * 8 + k];
    float ss = 0.f;
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        float v = hr[c];
        if (y) {
            float yv = gsh * y[t * HIDDEN + c];
            if (ye)
                for (int k = 0; k < 8; k++) yv += wk[k] * ye[(int64_t)(t * 8 + k) * HIDDEN + c];
            v += inj * yv;
            hr[c] = v;
        }
        ss += v * v;
    }
    float r = rsqrtf(block_sum(ss) / HIDDEN + eps);
    if (!xn) return;
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        float v = hr[c] * r * w[s * HIDDEN + c];
        xn[(int64_t)t * HC * HIDDEN + s * HIDDEN + c] = v;
        quant32(v, xq, t, HC * HIDDEN, s * HIDDEN + c);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// One whole hyper-connection step in one launch (windows of T <= HC_TMAX):
//   h' = h + inject(o_prev) * y          (y: the layer output, or the MoE combine of sh / ye; or none)
//   o  = down_inject(norm(h') * w)        [T][260]   (rows 256..259 are the next step's inject logits)
//   x  = mean_s sigmoid(up(silu(o[:256] / 4)))_s * (norm(h') * w)_s, and its int8 copy
// The window's rows are split into two groups (one for T = 1) that run side by side. Per group, the CTAs are
// down items (64 rows x 512 columns = a quarter of a stream each: they stage w * h' for their columns, store the
// columns' sum of squares and the rows' partial dot products; the norm is applied to the dot products later, per stream),
// then up items (32 columns of x each: they wait until the group's down items are done, finish o, then up + mix).
// Items go by block index, so each CTA loads its weights before the PDL wait. The up items' wait cannot deadlock:
// there are fewer of them than SMs, so a down item always finds an SM. The partial values are summed in a fixed order
// (no float atomics), so the step is reproducible run to run.
// ---------------------------------------------------------------------------------------------------------------
#define HCS_CH 512           // columns per down item (a quarter of a stream)
#define HCS_NCH (HC * HIDDEN / HCS_CH)
#define HCS_RG 64            // rows per down item
#define HCS_NUP (HIDDEN / 32)
#define HCU_C 32     // (also used by hc_up_mix_k below)
#define HCU_PAD 132
struct HcArgs {
    const float *h_in;
    float *h_out;
    const float *y, *ye, *wts, *lg, *o_prev, *nw;
    QW down, up;
    float *o, *x;
    QX xq;
    float *pd, *pss;     // workspace: per-chunk partial dots [T][rows][16], sums of squares [T][16] (summed in a fixed order)
    unsigned *cnt;       // [0] up items past their read, [4 + 4g] group g's down items done
    int T, tg;           // rows, rows per group (at most HC_TMAX)
    float eps;
};
__device__ __forceinline__ unsigned ld_acquire(const unsigned *p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ void hcs_down(const HcArgs &a, int it) {
    __shared__ __align__(16) int8_t aq[HC_TMAX][HCS_CH];
    __shared__ float ad[HC_TMAX][HCS_CH / 32], red[8][HC_TMAX];
    int tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, T = a.T, R = a.down.rows;
    int rg = it / HCS_NCH, cc = it % HCS_NCH, gc0 = cc * HCS_CH, s = gc0 / HIDDEN;   // first column (of 8192), stream
    // this lane's weights: rows rg*64 + 8w .. +7, part `lane` of the chunk (all loads in flight before the staging)
    int4 wq[8];
    float wd[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int row = min(rg * HCS_RG + 8 * w + i, R - 1);
        wq[i] = __ldcg((const int4 *)((const int8_t *)a.down.w + (int64_t)row * a.down.cols + gc0 + lane * 16));
        wd[i] = __half2float(__ldcg((const __half *)a.down.s + (int64_t)row * (a.down.cols / 32) + (gc0 + lane * 16) / 32));
    }
    float nv[2], hv[HC_TMAX][2];
#pragma unroll
    for (int k = 0; k < 2; k++) nv[k] = a.nw[gc0 + tid + 256 * k];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // h' for every token: all tokens' loads are issued before any store (a token per round trip would make the
    // item's latency grow with T)
#pragma unroll
    for (int t = 0; t < HC_TMAX; t++) {
        if (t < T) {
            float inj = a.y ? 2.f * sigm(__ldg(a.o_prev + t * HC_O + HC_RANK + s) * 0.25f) : 0.f;
            float g = a.ye ? sigm(__ldg(a.lg + t * 257 + 256)) : 1.f;
#pragma unroll
            for (int k = 0; k < 2; k++) {
                int gc = gc0 + tid + 256 * k, c = gc - s * HIDDEN;
                float yv = a.y ? g * __ldg(a.y + t * HIDDEN + c) : 0.f;
                if (a.ye)
#pragma unroll
                    for (int q = 0; q < 8; q++) yv += __ldg(a.wts + t * 8 + q) * __ldg(a.ye + (int64_t)(t * 8 + q) * HIDDEN + c);
                hv[t][k] = __ldg(a.h_in + (int64_t)t * HC * HIDDEN + gc) + inj * yv;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < HC_TMAX; t++) {
        if (t < T) {
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 2; k++) {
                int j = tid + 256 * k;   // column within the chunk (warp w holds 32 consecutive columns)
                float v = hv[t][k], u = v * nv[k], d = warp_max(fabsf(u)) / 127.f;
                ss += v * v;
                aq[t][j] = (int8_t)(d > 0.f ? __float2int_rn(u / d) : 0);
                if (lane == 0) ad[t][j / 32] = d;
                if (rg == 0) a.h_out[(int64_t)t * HC * HIDDEN + gc0 + j] = v;
            }
            ss = warp_sum(ss);
            if (lane == 0) red[w][t] = ss;
        }
    }
    __syncthreads();
    if (rg == 0 && tid < T) {   // per-stream sum of squares (one atomic per chunk and token)
        float v = 0.f;
        for (int i = 0; i < 8; i++) v += red[i][tid];
        a.pss[tid * HCS_NCH + cc] = v;
    }
    // partial dots of the 8 rows x part `lane` via dp4a, then a warp sum per (row, token)
#pragma unroll
    for (int t = 0; t < HC_TMAX; t++) {
        if (t >= T) break;
        int4 xq = *(const int4 *)(aq[t] + lane * 16);
        float xd = ad[t][lane / 2], v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int dot = __dp4a(wq[i].x, xq.x, 0);
            dot = __dp4a(wq[i].y, xq.y, dot);
            dot = __dp4a(wq[i].z, xq.z, dot);
            dot = __dp4a(wq[i].w, xq.w, dot);
            v[i] = (float)dot * (wd[i] * xd);
        }
        // reduce-scatter over the lanes (9 shuffles for 8 sums): lane bits 4, 3, 2 pick the row, bits 1, 0 are summed
        bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = (b4 ? v[i + 4] : v[i]) + __shfl_xor_sync(0xffffffff, b4 ? v[i] : v[i + 4], 16);
#pragma unroll
        for (int i = 0; i < 2; i++) v[i] = (b3 ? v[i + 2] : v[i]) + __shfl_xor_sync(0xffffffff, b3 ? v[i] : v[i + 2], 8);
        v[0] = (b2 ? v[1] : v[0]) + __shfl_xor_sync(0xffffffff, b2 ? v[0] : v[1], 4);
        v[0] += __shfl_xor_sync(0xffffffff, v[0], 2);
        v[0] += __shfl_xor_sync(0xffffffff, v[0], 1);
        int row = rg * HCS_RG + 8 * w + (lane >> 2);
        if ((lane & 3) == 0 && row < R) a.pd[((int64_t)t * R + row) * HCS_NCH + cc] = v[0];   // the chunk's partial dot
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(&a.cnt[4], 1u);   // (cnt: the group's counters)
}
__device__ void hcs_up(const HcArgs &a, int u, unsigned n_down, const HcArgs &a0, int ng) {
    __shared__ float lof[HC_TMAX][HC_RANK];
    __shared__ __align__(16) int8_t loq[HC_TMAX][HC_RANK];
    __shared__ float lod[HC_TMAX][HC_RANK / 32], mix[HC_TMAX][HC][HCU_C], rrs[HC_TMAX][HC];
    int tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, T = a.T, R = a.down.rows;
    int c0 = u * HCU_C, j = tid / 2, half = tid % 2, st = j / HCU_C, c = j % HCU_C;
    int64_t row = (int64_t)st * HIDDEN + c0 + c;
    // everything that does not depend on the down items, before waiting for them: this thread's half row of `up`,
    // and the norm weights of the 4 streams
    int4 q[8];
    const int4 *wp = (const int4 *)((const int8_t *)a.up.w + row * HC_RANK + half * 128);
#pragma unroll
    for (int i = 0; i < 8; i++) q[i] = wp[i];
    float d[4];
#pragma unroll
    for (int i = 0; i < 4; i++) d[i] = h2f((const __half *)a.up.s + row * (HC_RANK / 32) + half * 4 + i);
    float hp[HC], nv[HC];
    int tw = w, cc = c0 + lane;
#pragma unroll
    for (int s2 = 0; s2 < HC; s2++) nv[s2] = a.nw[s2 * HIDDEN + cc];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (tid == 0)
        while (ld_acquire(&a.cnt[4]) < n_down) __nanosleep(32);
    __syncthreads();
    // h' was already combined and stored into h_out by hcs_down (rg == 0) before its fence
    if (tw < T)
#pragma unroll
        for (int s2 = 0; s2 < HC; s2++) hp[s2] = __ldcg(a.h_out + (int64_t)tw * HC * HIDDEN + s2 * HIDDEN + cc);
    // the norm factors (thread = token x stream: its 4 chunks' sums of squares), loaded with the first batch below
    float4 sq = {0.f, 0.f, 0.f, 0.f};
    if (tid < T * HC) sq = __ldcg((const float4 *)(a.pss + (tid / HC) * HCS_NCH + (tid % HC) * 4));
    // o = sum_s rr_s * (sum of the stream's 4 chunk dots), in a fixed order (no atomics: the result is reproducible);
    // thread = (token, row), four at a time
    for (int i0 = 0; i0 < T * R; i0 += 1024) {
        float4 pdv[4][4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int i = i0 + tid + 256 * k;
            if (i < T * R)
#pragma unroll
                for (int q4 = 0; q4 < 4; q4++) pdv[k][q4] = __ldcg((const float4 *)(a.pd + (int64_t)i * HCS_NCH) + q4);
        }
        if (i0 == 0) {
            if (tid < T * HC) rrs[tid / HC][tid % HC] = rsqrtf((sq.x + sq.y + sq.z + sq.w) / HIDDEN + a.eps);
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int i = i0 + tid + 256 * k, t = i / R, r = i % R;
            if (i < T * R) {
                float v = 0.f;
#pragma unroll
                for (int s2 = 0; s2 < HC; s2++) v += rrs[t][s2] * (pdv[k][s2].x + pdv[k][s2].y + pdv[k][s2].z + pdv[k][s2].w);
                if (u == 0) a.o[t * HC_O + r] = v;
                if (r < HC_RANK) lof[t][r] = silu(v * 0.25f);
            }
        }
    }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        float val = lof[t][tid], sc = warp_max(fabsf(val)) / 127.f;
        loq[t][tid] = (int8_t)(sc > 0.f ? __float2int_rn(val / sc) : 0);
        if (lane == 0) lod[t][w] = sc;
    }
    // the last up item past its read resets the counters for the next launch (while the others run their up GEMV);
    // the workspace needs no reset: every value is stored, not accumulated
    __shared__ int last;
    if (tid == 0) last = atomicAdd(&a0.cnt[0], 1u) == HCS_NUP * ng - 1;
    __syncthreads();
    if (last && tid == 0) {   // (a0: the whole window's counters)
        for (int g = 0; g < ng; g++) a0.cnt[4 + 4 * g] = 0;
        a0.cnt[0] = 0;
    }
    for (int t = 0; t < T; t++) {
        const int4 *at = (const int4 *)(loq[t] + half * 128);
        const float *dt = lod[t] + half * 4;
        float sum = 0.f;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            int4 a0v = at[2 * b], a1v = at[2 * b + 1], w0 = q[2 * b], w1 = q[2 * b + 1];
            int dot = __dp4a(w0.x, a0v.x, 0);
            dot = __dp4a(w0.y, a0v.y, dot);
            dot = __dp4a(w0.z, a0v.z, dot);
            dot = __dp4a(w0.w, a0v.w, dot);
            dot = __dp4a(w1.x, a1v.x, dot);
            dot = __dp4a(w1.y, a1v.y, dot);
            dot = __dp4a(w1.z, a1v.z, dot);
            dot = __dp4a(w1.w, a1v.w, dot);
            sum += (float)dot * (d[b] * dt[b]);
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        if (half == 0) mix[t][st][c] = sum;
    }
    __syncthreads();
    if (tw < T) {
        float acc = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < HC; s2++) acc += sigm(mix[tw][s2][lane]) * hp[s2] * rrs[tw][s2] * nv[s2];
        acc *= 1.f / HC;
        a.x[tw * HIDDEN + cc] = acc;
        quant32(acc, a.xq, tw, HIDDEN, cc);
    }
}
__global__ void __launch_bounds__(256) hc_step_k(HcArgs a) {
    asm volatile("griddepcontrol.launch_dependents;");
    // CTAs: the down items of every group, then the up items of every group
    unsigned item = blockIdx.x, n_down = (unsigned)((a.down.rows + HCS_RG - 1) / HCS_RG) * HCS_NCH;
    int ng = (a.T + a.tg - 1) / a.tg, g = item < n_down * ng ? item / n_down : (item - n_down * ng) / HCS_NUP;
    HcArgs b = a;   // the group's rows
    int t0 = g * a.tg;
    b.T = min(a.tg, a.T - t0);
    b.h_in += (int64_t)t0 * HC * HIDDEN; b.h_out += (int64_t)t0 * HC * HIDDEN;
    if (b.y) b.y += t0 * HIDDEN;
    if (b.ye) { b.ye += (int64_t)t0 * 8 * HIDDEN; b.wts += t0 * 8; b.lg += t0 * 257; }
    b.o_prev += t0 * HC_O; b.o += t0 * HC_O; b.x += t0 * HIDDEN;
    if (b.xq.q) { b.xq.q += t0 * HIDDEN; b.xq.d += t0 * (HIDDEN / 32); b.xq.s += t0 * (HIDDEN / 16); }
    b.pd += (int64_t)t0 * a.down.rows * HCS_NCH; b.pss += t0 * HCS_NCH; b.cnt += 4 * g;
    if (item < n_down * ng) hcs_down(b, item % n_down);
    else hcs_up(b, (item - n_down * ng) % HCS_NUP, n_down, a, ng);
}
extern "C" int k_hc_step(const float *h_in, float *h_out, const float *y, const float *ye, const float *wts, const float *logits,
                         const float *o_prev, const float *nw, QW down, QW up, float *o, float *x, QX xq, float *ws, unsigned *cnt, int T,
                         cudaStream_t st) {
    static int nsm = 0;
    if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    int tg = (T + 1) / 2, ng = (T + tg - 1) / tg;   // (two groups measured faster from 2 rows on)
    // (wider windows: hc_norm + hc_read measured as fast or faster; the up items' wait needs a spare SM)
    if (T > HC_TMAX || HCS_NUP * ng >= nsm) return 0;
    HcArgs a = {h_in, h_out, y, ye, wts, logits, o_prev, nw, down, up, o, x, xq, ws, ws + (size_t)MAXT * 260 * HCS_NCH, cnt, T, tg, RMS_EPS};
    launch(hc_step_k, dim3(((down.rows + HCS_RG - 1) / HCS_RG * HCS_NCH + HCS_NUP) * ng), dim3(256), st, a);
    return 1;
}

// h += inject(o_prev) * y (when y != NULL), then xn = groupnorm(h) * w (when xn != NULL), int8 copy into xq
extern "C" void k_hc_write_norm(float *h, const float *y, const float *o_prev, const float *w, float *xn, QX xq, int T, cudaStream_t st) {
    launch(hc_norm_k, dim3(T, HC), dim3(1024), st, h, y, (const float *)NULL, (const float *)NULL, (const float *)NULL, o_prev, HC_O, w,
           xn, xq, RMS_EPS);
}
// the same after a MoE block: y = combine(shared output sh, routed outputs ye, weights wts, shared gate in logits)
extern "C" void k_hc_write_norm_moe(float *h, const float *sh, const float *ye, const float *wts, const float *logits,
                                    const float *o_prev, const float *w, float *xn, QX xq, int T, cudaStream_t st) {
    launch(hc_norm_k, dim3(T, HC), dim3(1024), st, h, sh, ye, wts, logits, o_prev, HC_O, w, xn, xq, RMS_EPS);
}

// x = mean_s(sigmoid(mix_s) * xn_s)
__global__ void hc_mix_k(const float *xn, const float *mix, float *x, QX xq) {
    PDL_ENTRY();
    int t = blockIdx.x;
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < HC; s++) {
            int64_t i = (int64_t)t * HC * HIDDEN + s * HIDDEN + c;
            a += sigm(mix[i]) * xn[i];
        }
        x[t * HIDDEN + c] = a * (1.f / HC);
        quant32(a * (1.f / HC), xq, t, HIDDEN, c);
    }
}
extern "C" void k_hc_mix(const float *xn, const float *mix, float *x, QX xq, int T, cudaStream_t st) {
    launch(hc_mix_k, dim3(T), dim3(512), st, xn, mix, x, xq);
}

// Second half of hc_read, fused: mix = up(silu(o / 4)) (Q8_0, 8192 x 256) and x = mean_s(sigmoid(mix_s) * xn_s),
// plus the int8 copy of x. A CTA owns 32 columns of x, i.e. the 4 x 32 rows of `up` that feed them; two threads per
// row, each holding half the row's weights in registers, read the activations as smem broadcasts.
#define HCU_C 32
#define HCU_PAD 132   // second half of a row of a[] starts 4 banks over, so the two halves do not conflict
__global__ void __launch_bounds__(256) hc_up_mix_k(QW W, const float *o, const float *xn, const float *h, const float *rn,
                                                   const float *nw, float *x, QX xq, int T) {
    asm volatile("griddepcontrol.launch_dependents;");   // the weights are loaded before waiting (see below)
    __shared__ float a[MAXT][2 * HCU_PAD];
    __shared__ float mix[MAXT][HC][HCU_C];
    int c0 = blockIdx.x * HCU_C, warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int j = threadIdx.x / 2, half = threadIdx.x % 2, st = j / HCU_C, c = j % HCU_C;
    int64_t row = (int64_t)st * HIDDEN + c0 + c;
    int4 q[8];
    const int4 *wp = (const int4 *)((const int8_t *)W.w + row * HC_RANK + half * 128);
#pragma unroll
    for (int i = 0; i < 8; i++) q[i] = wp[i];
    float d[4];
#pragma unroll
    for (int i = 0; i < 4; i++) d[i] = h2f((const __half *)W.s + row * (HC_RANK / 32) + half * 4 + i);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = threadIdx.x; i < T * HC_RANK; i += blockDim.x) {
        int t = i / HC_RANK, k = i % HC_RANK;
        a[t][(k / 128) * HCU_PAD + k % 128] = silu(o[t * HC_O + k] * 0.25f);
    }
    __syncthreads();
    const int8_t *qb = (const int8_t *)q;
    for (int t = 0; t < T; t++) {
        const float *at = &a[t][half * HCU_PAD];
        float sum = 0.f;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            float sb = 0.f;
#pragma unroll
            for (int k = 0; k < 32; k++) sb += qb[b * 32 + k] * at[b * 32 + k];
            sum += sb * d[b];
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        if (half == 0) mix[t][st][c] = sum;
    }
    __syncthreads();
    for (int t = warp; t < T; t += 8) {
        int cc = c0 + lane;
        float acc = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < HC; s2++) {   // xn given, or rebuilt as norm(h) * w from the norm factors rn
            int64_t i = (int64_t)t * HC * HIDDEN + s2 * HIDDEN + cc;
            float v = xn ? xn[i] : h[i] * rn[t * HC + s2] * nw[s2 * HIDDEN + cc];
            acc += sigm(mix[t][s2][lane]) * v;
        }
        acc *= 1.f / HC;
        x[t * HIDDEN + cc] = acc;
        quant32(acc, xq, t, HIDDEN, cc);
    }
}
extern "C" void k_hc_up_mix(QW up, const float *o, const float *xn, const float *h, const float *rn, const float *nw, float *x,
                            QX xq, int T, cudaStream_t st) {
    launch(hc_up_mix_k, dim3(HIDDEN / HCU_C), dim3(256), st, up, o, xn, h, rn, nw, x, xq, T);
}


// ---------------------------------------------------------------------------------------------------------------
// Gated DeltaNet. Per layer one GEMV writes qkvz[T][DN_LD] = [q 2048 | k 2048 | v 4096 | z 4096 | beta 32 | alpha 32]
// (raw, pre-conv); ba points at the beta column of the same buffer.
// and ba[T][64] = [beta 32 | alpha 32]. One block per value head (32), thread j owns column j of S (128 floats).
// Value head h uses key head h % 16 ("tiled" GGUF order).
// ---------------------------------------------------------------------------------------------------------------
#define DN_D 128
#define DN_HV 32
#define DN_HK 16
#define DN_CH 8192   // conv channels (q, k, v)
__global__ void __launch_bounds__(DN_D) dn_window_k(const float *qkvz, const float *ba, const float *conv_w, const float *conv_hist,
                                                    const float *A, const float *dt_bias, const float *norm_w, float *S_g,
                                                    float *rec, float *out, QX xq, int T, int write_state, float eps) {
    PDL_ENTRY();
    int h = blockIdx.x, j = threadIdx.x, kh = h % DN_HK;
    __shared__ float qs[MAXT][DN_D], ks[MAXT][DN_D];
    int ch[3] = {kh * DN_D + j, DN_HK * DN_D + kh * DN_D + j, 2 * DN_HK * DN_D + h * DN_D + j};   // q, k, v channel
    float val[3][MAXT];
    // causal conv (kernel 4) + SiLU over [hist(3 rows); window rows]
    for (int c = 0; c < 3; c++) {
        float w0 = conv_w[ch[c] * 4], w1 = conv_w[ch[c] * 4 + 1], w2 = conv_w[ch[c] * 4 + 2], w3 = conv_w[ch[c] * 4 + 3];
        float x0 = conv_hist[0 * DN_CH + ch[c]], x1 = conv_hist[1 * DN_CH + ch[c]], x2 = conv_hist[2 * DN_CH + ch[c]];
        for (int t = 0; t < T; t++) {
            float x3 = qkvz[t * DN_LD + ch[c]];
            val[c][t] = silu(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
            x0 = x1; x1 = x2; x2 = x3;
        }
    }
    // L2-normalize q and k per row, scale q by 1/sqrt(d)
    for (int t = 0; t < T; t++) {
        float nq = rsqrtf(block_sum(val[0][t] * val[0][t]) + 1e-6f);
        float nk = rsqrtf(block_sum(val[1][t] * val[1][t]) + 1e-6f);
        qs[t][j] = val[0][t] * nq * rsqrtf((float)DN_D);
        ks[t][j] = val[1][t] * nk;
    }
    __syncthreads();
    float S[DN_D];
    for (int k = 0; k < DN_D; k++) S[k] = S_g[((int64_t)h * DN_D + k) * DN_D + j];
    for (int t = 0; t < T; t++) {
        float beta = sigm(ba[t * DN_LD + h]);
        float a = ba[t * DN_LD + DN_HV + h] + dt_bias[h];
        float g = A[h] * (a > 20.f ? a : log1pf(__expf(a)));    // log decay = A * softplus(a + dt_bias), A < 0
        float dec = __expf(g), kv = 0.f;
        for (int k = 0; k < DN_D; k++) { S[k] *= dec; kv += S[k] * ks[t][k]; }
        float delta = (val[2][t] - kv) * beta;
        float o = 0.f;
        for (int k = 0; k < DN_D; k++) { S[k] += ks[t][k] * delta; o += S[k] * qs[t][k]; }
        // save what the commit replay needs: q is not needed, k and v and the gates are
        if (rec) {
            float *r = rec + ((int64_t)t * DN_HV + h) * (2 * DN_D + 2);
            r[j] = ks[t][j];
            r[DN_D + j] = val[2][t];
            if (j == 0) { r[2 * DN_D] = g; r[2 * DN_D + 1] = beta; }
        }
        // gated RMSNorm: norm(o) * w * sigmoid(z)
        float rr = rsqrtf(block_sum(o * o) / DN_D + eps);
        float v = o * rr * norm_w[j] * sigm(qkvz[t * DN_LD + 8192 + h * DN_D + j]);
        out[t * 4096 + h * DN_D + j] = v;
        quant32(v, xq, t, 4096, h * DN_D + j);
    }
    if (write_state)
        for (int k = 0; k < DN_D; k++) S_g[((int64_t)h * DN_D + k) * DN_D + j] = S[k];
}
// The same, spread over a cluster of DN_SPLIT CTAs per value head: CTA p owns columns [32p, 32p+32) of S, and each
// column is shared by 4 threads holding 32 rows each (partial dots reduced with shuffles). 4x the CTAs and 1/4 of the
// serial work per thread; the output RMSNorm over the head's 128 columns is reduced across the cluster via DSMEM.
#define DN_SPLIT 4
#define DN_CW (DN_D / DN_SPLIT)   // columns per CTA
template <bool PRE>
__global__ void __cluster_dims__(DN_SPLIT, 1, 1) __launch_bounds__(DN_D)
dn_window4_k(const float *qkvz, const float *ba, const float *conv_w, const float *conv_hist, const float *A, const float *dt_bias,
             const float *norm_w, float *S_g, float *rec, float *out, QX xq, int T, int write_state, float eps) {
    asm volatile("griddepcontrol.launch_dependents;");
    if constexpr (!PRE) asm volatile("griddepcontrol.wait;" ::: "memory");
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    int h = blockIdx.x / DN_SPLIT, part = blockIdx.x % DN_SPLIT, tid = threadIdx.x, kh = h % DN_HK;
    int jl = tid / 4, kq = tid % 4, j = part * DN_CW + jl;   // this thread: column j, rows [32kq, 32kq+32)
    // q, k rows padded by one float per 32 so that the 4 threads of a column (rows 32kq + k) hit different banks
#define DN_P(c) ((c) + (c) / 32)
    __shared__ float qs[MAXT][DN_P(DN_D)], ks[MAXT][DN_P(DN_D)];
    __shared__ float os[MAXT][DN_CW], ss[MAXT];
    // for T <= 12, preload S, conv_w and conv_hist while dn_qkvz finishes (at T = 16 the wide GEMV fills the SMs)
    float S[DN_D / 4];
    const int k0 = kq * (DN_D / 4);
    int ch[3] = {kh * DN_D + tid, DN_HK * DN_D + kh * DN_D + tid, 2 * DN_HK * DN_D + h * DN_D + j};
    float cw[3][4], chist[3][3];
    if constexpr (PRE) {
#pragma unroll
        for (int k = 0; k < DN_D / 4; k++) S[k] = S_g[((int64_t)h * DN_D + k0 + k) * DN_D + j];
#pragma unroll
        for (int c = 0; c < 3; c++) {
            cw[c][0] = conv_w[ch[c] * 4]; cw[c][1] = conv_w[ch[c] * 4 + 1];
            cw[c][2] = conv_w[ch[c] * 4 + 2]; cw[c][3] = conv_w[ch[c] * 4 + 3];
            chist[c][0] = conv_hist[0 * DN_CH + ch[c]];
            chist[c][1] = conv_hist[1 * DN_CH + ch[c]];
            chist[c][2] = conv_hist[2 * DN_CH + ch[c]];
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    // conv + SiLU: thread tid computes q and k channel tid for all rows, and v for its column (4x redundant)
    float val[3][MAXT];
    for (int c = 0; c < 3; c++) {
        float w0 = PRE ? cw[c][0] : conv_w[ch[c] * 4], w1 = PRE ? cw[c][1] : conv_w[ch[c] * 4 + 1];
        float w2 = PRE ? cw[c][2] : conv_w[ch[c] * 4 + 2], w3 = PRE ? cw[c][3] : conv_w[ch[c] * 4 + 3];
        float x0 = PRE ? chist[c][0] : conv_hist[0 * DN_CH + ch[c]];
        float x1 = PRE ? chist[c][1] : conv_hist[1 * DN_CH + ch[c]];
        float x2 = PRE ? chist[c][2] : conv_hist[2 * DN_CH + ch[c]];
        for (int t = 0; t < T; t++) {
            float x3 = qkvz[t * DN_LD + ch[c]];
            val[c][t] = silu(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
            x0 = x1; x1 = x2; x2 = x3;
        }
    }
    // L2 norms of q and k for all rows at once: warp sums, then one exchange through smem. Gates per row too.
    __shared__ float nrm[2][MAXT][DN_D / WARP], gate[MAXT][3];
    int warp = tid / WARP, lane = tid % WARP;
    for (int t = 0; t < T; t++) {
        float a = warp_sum(val[0][t] * val[0][t]), b = warp_sum(val[1][t] * val[1][t]);
        if (lane == 0) { nrm[0][t][warp] = a; nrm[1][t][warp] = b; }
    }
    if (tid < T) {
        float beta = sigm(ba[tid * DN_LD + h]);
        float a = ba[tid * DN_LD + DN_HV + h] + dt_bias[h];
        float g = A[h] * (a > 20.f ? a : log1pf(__expf(a)));   // log decay = A * softplus(a + dt_bias), A < 0
        gate[tid][0] = g; gate[tid][1] = __expf(g); gate[tid][2] = beta;
    }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        float sq = 0.f, sk = 0.f;
#pragma unroll
        for (int w = 0; w < DN_D / WARP; w++) { sq += nrm[0][t][w]; sk += nrm[1][t][w]; }
        qs[t][DN_P(tid)] = val[0][t] * rsqrtf(sq + 1e-6f) * rsqrtf((float)DN_D);
        ks[t][DN_P(tid)] = val[1][t] * rsqrtf(sk + 1e-6f);
    }
    __syncthreads();
    if constexpr (!PRE) {
#pragma unroll
        for (int k = 0; k < DN_D / 4; k++) S[k] = S_g[((int64_t)h * DN_D + k0 + k) * DN_D + j];
    }
    for (int t = 0; t < T; t++) {
        float g = gate[t][0], dec = gate[t][1], beta = gate[t][2], kv = 0.f;
#pragma unroll
        for (int k = 0; k < DN_D / 4; k++) { S[k] *= dec; kv += S[k] * ks[t][DN_P(k0 + k)]; }
        kv += __shfl_xor_sync(0xffffffff, kv, 1);
        kv += __shfl_xor_sync(0xffffffff, kv, 2);
        float delta = (val[2][t] - kv) * beta, o = 0.f;
#pragma unroll
        for (int k = 0; k < DN_D / 4; k++) { S[k] += ks[t][DN_P(k0 + k)] * delta; o += S[k] * qs[t][DN_P(k0 + k)]; }
        o += __shfl_xor_sync(0xffffffff, o, 1);
        o += __shfl_xor_sync(0xffffffff, o, 2);
        if (kq == 0) os[t][jl] = o;
        if (rec) {   // what the commit replay needs (layout as in dn_window_k)
            float *r = rec + ((int64_t)t * DN_HV + h) * (2 * DN_D + 2);
            if (tid < DN_CW) r[part * DN_CW + tid] = ks[t][DN_P(part * DN_CW + tid)];
            if (kq == 0) r[DN_D + j] = val[2][t];
            if (part == 0 && tid == 0) { r[2 * DN_D] = g; r[2 * DN_D + 1] = beta; }
        }
    }
    if (write_state)
#pragma unroll
        for (int k = 0; k < DN_D / 4; k++) S_g[((int64_t)h * DN_D + k0 + k) * DN_D + j] = S[k];
    __syncthreads();
    // gated RMSNorm over the head's 128 columns: partial sums of squares per CTA, summed across the cluster
    for (int t = warp; t < T; t += DN_D / WARP) {
        float v = os[t][lane];
        v = warp_sum(v * v);
        if (lane == 0) ss[t] = v;
    }
    cluster.sync();
    for (int t = warp; t < T; t += DN_D / WARP) {
        float tot = 0.f;
        for (int r = 0; r < DN_SPLIT; r++) tot += cluster.map_shared_rank(ss, r)[t];
        float rr = rsqrtf(tot / DN_D + eps);
        int c = part * DN_CW + lane;
        float v = os[t][lane] * rr * norm_w[c] * sigm(qkvz[t * DN_LD + 8192 + h * DN_D + c]);
        out[t * 4096 + h * DN_D + c] = v;
        quant32(v, xq, t, 4096, h * DN_D + c);
    }
    cluster.sync();   // keep this CTA's ss alive until every CTA of the cluster has read it
}
// the single-CTA-per-head version, kept as the reference for QWEN4_CHECK
extern "C" void k_dn_window_ref(const float *qkvz, const float *ba, const float *conv_w, const float *conv_hist, const float *A,
                                const float *dt_bias, const float *norm_w, float *S, float *rec, float *out, QX xq, int T, int write_state, cudaStream_t st) {
    launch(dn_window_k, dim3(DN_HV), dim3(DN_D), st, qkvz, ba, conv_w, conv_hist, A, dt_bias, norm_w, S, rec, out, xq, T, write_state, RMS_EPS);
}
extern "C" void k_dn_window(const float *qkvz, const float *ba, const float *conv_w, const float *conv_hist, const float *A,
                            const float *dt_bias, const float *norm_w, float *S, float *rec, float *out, QX xq, int T, int write_state, cudaStream_t st) {
    auto k = T <= 12 ? dn_window4_k<true> : dn_window4_k<false>;
    launch(k, dim3(DN_HV * DN_SPLIT), dim3(DN_D), st, qkvz, ba, conv_w, conv_hist, A, dt_bias, norm_w, S, rec, out, xq, T, write_state, RMS_EPS);
}
// conv history: hist (len rows) = last len rows of [hist; rows[0..n)] (rows have stride ld, the first ch channels)
__global__ void conv_shift_k(float *hist, int len, const float *rows, int64_t ld, int ch, const int *n_keep) {
    PDL_ENTRY();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    int n = *n_keep;
    float buf[16];   // len <= 9
    for (int i = 0; i < len; i++) {
        int src = n + i;              // index into [hist; rows] of new hist row i
        buf[i] = src < len ? hist[src * ch + c] : rows[(src - len) * ld + c];
    }
    for (int i = 0; i < len; i++) hist[i * ch + c] = buf[i];
}
extern "C" void k_conv_shift(float *hist, int len, const float *rows, int64_t ld, int ch, const int *n_keep, cudaStream_t st) {
    launch(conv_shift_k, dim3((ch + 255) / 256), dim3(256), st, hist, len, rows, ld, ch, n_keep);
}
// commit for the whole model in two launches: every conv history (grid.y = entry; also advances pos) and, after a
// verification window, every DeltaNet state replay (grid.y = entry)
__global__ void commit_conv_k(CommitTab tab, const int *n_keep, int *pos) {
    PDL_ENTRY();
    int e = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x, n = *n_keep;
    if (e == 0 && c == 0) *pos += n;
    if (c >= 8192) return;
    float *hist = tab.hist[e];
    int len = tab.len[e];
    float buf[16];   // len <= 9
    for (int i = 0; i < len; i++) {
        int src = n + i;
        buf[i] = src < len ? hist[src * 8192 + c] : tab.rows[e][(src - len) * tab.ld[e] + c];
    }
    for (int i = 0; i < len; i++) hist[i * 8192 + c] = buf[i];
}
// replay the first n accepted rows of a verify window into S (the window kernels left one record per row: k, v, decay,
// beta); grid (head, layer), thread j owns column j of the head's state. Overlaps with commit_conv_k via PDL (neither
// buffer aliases) and waits before exiting so k_embed sees *pos updated by commit_conv_k.
__global__ void commit_dn_k(CommitTab tab, const int *n_keep) {
    asm volatile("griddepcontrol.launch_dependents;");
    int h = blockIdx.x, j = threadIdx.x, n = *n_keep;
    if (n > 0) {
        float *S_g = tab.S[blockIdx.y];
        const float *rec = tab.rec[blockIdx.y];
        __shared__ float ks[DN_D];
        float S[DN_D];
        for (int k = 0; k < DN_D; k++) S[k] = S_g[((int64_t)h * DN_D + k) * DN_D + j];
        for (int t = 0; t < n; t++) {
            const float *r = rec + ((int64_t)t * DN_HV + h) * (2 * DN_D + 2);
            __syncthreads();
            ks[j] = r[j];
            __syncthreads();
            float dec = __expf(r[2 * DN_D]), beta = r[2 * DN_D + 1], kv = 0.f;
            for (int k = 0; k < DN_D; k++) { S[k] *= dec; kv += S[k] * ks[k]; }
            float delta = (r[DN_D + j] - kv) * beta;
            for (int k = 0; k < DN_D; k++) S[k] += ks[k] * delta;
        }
        for (int k = 0; k < DN_D; k++) S_g[((int64_t)h * DN_D + k) * DN_D + j] = S[k];
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
extern "C" void k_commit(const CommitTab *tab, int replay, const int *n_keep, int *pos, cudaStream_t st) {
    launch(commit_conv_k, dim3(8192 / 256, tab->n_conv), dim3(256), st, *tab, n_keep, pos);
    if (replay) launch(commit_dn_k, dim3(DN_HV, tab->n_dn), dim3(DN_D), st, *tab, n_keep);
}

// ---------------------------------------------------------------------------------------------------------------
// Full attention. q from the GEMV: [T][16 heads][256 q | 256 gate]; k, v: [T][2][256]. RoPE on the first 64 dims
// (NeoX halves). The KV cache is bf16 [ctx][2][256]. The QSA indexer key projection is cached raw [ctx][128], and the
// key of every complete 4-token block (see idx_score_k) bf16 [ctx / 4][128].
// ---------------------------------------------------------------------------------------------------------------
__device__ void rope_row(float *x, int d, const float *cs, const float *sn) {   // x in shared memory, rotate first 2*32 dims
    if (threadIdx.x < ROPE_DIM / 2) {
        int i = threadIdx.x;
        float a = x[i], b = x[i + ROPE_DIM / 2];
        x[i] = a * cs[i] - b * sn[i];
        x[i + ROPE_DIM / 2] = b * cs[i] + a * sn[i];
    }
}
// one 256-dim K or V row into the cache in format FMT; every thread of the block holds dim threadIdx.x (all call)
template <int FMT>
__device__ __forceinline__ void kv_store(void *codes, uint16_t *sc, int64_t row, float v) {
    int j = threadIdx.x, lane = j % WARP;
    if (FMT == KV_BF16) ((__nv_bfloat16 *)codes)[row * 256 + j] = __float2bfloat16(v);
    else if (FMT == KV_I8) {   // scale per 64 (two warps): amax / 127
        __shared__ float wm[8];
        float a = warp_max(fabsf(v));
        if (lane == 0) wm[j / WARP] = a;
        __syncthreads();
        a = fmaxf(wm[(j / WARP) & ~1], wm[(j / WARP) | 1]);
        __half d = __float2half(a / 127.f);
        float df = __half2float(d);
        int q = df > 0.f ? __float2int_rn(v / df) : 0;
        ((int8_t *)codes)[row * 256 + j] = (int8_t)max(-127, min(127, q));
        if (j % 64 == 0) sc[row * 4 + j / 64] = __half_as_ushort(d);
    } else {   // q4_0 per 32 (one warp): d = (the value of largest |x|, ties to the larger) / -8, codes 0..15 around 8
        float am = fabsf(v), mv = v;
        for (int o = 16; o; o >>= 1) {
            float a2 = __shfl_xor_sync(0xffffffff, am, o), v2 = __shfl_xor_sync(0xffffffff, mv, o);
            if (a2 > am || (a2 == am && v2 > mv)) { am = a2; mv = v2; }
        }
        __half d = __float2half(mv / -8.f);
        float df = __half2float(d), id = df != 0.f ? 1.f / df : 0.f;
        int q = max(0, min(15, __float2int_rz(v * id + 8.5f)));
        uint32_t w = (uint32_t)q << (j & 1 ? 16 + 2 * (j & 6) : 2 * (j & 6));   // see kv_cvt16: dim 2i at nibble i, 2i + 1 at 4 + i
        for (int o = 1; o < 8; o <<= 1) w |= __shfl_xor_sync(0xffffffff, w, o);
        if (j % 8 == 0) ((uint32_t *)codes)[row * 32 + j / 8] = w;
        if (lane == 0) sc[row * 8 + j / 32] = __half_as_ushort(d);
    }
}
// x[0..255] (shared) through the Hadamard transform, by warp 0 (callers sync before and after)
__device__ __forceinline__ void smem_fwht256(float *x) {
    if (threadIdx.x >= WARP) return;
    float v[8];
    for (int i = 0; i < 8; i++) v[i] = x[threadIdx.x + 32 * i];
    warp_fwht256(v);
    for (int i = 0; i < 8; i++) x[threadIdx.x + 32 * i] = v[i];
}
// blockIdx.y: 0..15 q heads, 16..17 k heads, 18..19 v heads, 20..23 indexer q heads, 24 indexer k (and the key of the
// block the row closes: its earlier rows come from this window or, below *pos, from the raw key ring). ring: the
// window's raw indexer keys into the ring (windows of at most MAXT rows; prompt chunks write their last rows with
// k_ikc_tail, after this kernel: a chunk's rows would alias the ring rows it reads)
template <int FMT>
__global__ void attn_prep_k(const float *qg, const float *kv, const float *iqk, const float *q_norm, const float *k_norm,
                            const float *iq_norm, const float *ik_norm, const int *pos, const float *rope_cs, float *qout,
                            float *iqout, KV c, __nv_bfloat16 *ikc, __nv_bfloat16 *bkc, int ring, float eps) {
    PDL_ENTRY();
    int t = blockIdx.x, u = blockIdx.y, j = threadIdx.x;   // 256 threads
    int p = *pos + t;
    const float *cs = rope_cs + (int64_t)p * ROPE_DIM, *sn = cs + ROPE_DIM / 2;
    __shared__ float x[256];
    if (u < 18) {
        int is_q = u < 16;
        float v = is_q ? qg[t * ATT_LD + u * 512 + j] : kv[t * ATT_LD + (u - 16) * 256 + j];
        float r = rsqrtf(block_sum(v * v) / 256 + eps);
        x[j] = v * r * (is_q ? q_norm[j] : k_norm[j]);
        __syncthreads();
        rope_row(x, 256, cs, sn);
        __syncthreads();
        if (FMT == KV_Q4) {
            smem_fwht256(x);
            __syncthreads();
        }
        if (is_q) qout[(t * 16 + u) * 256 + j] = x[j];
        else kv_store<FMT>(c.k, c.ks, (int64_t)p * 2 + (u - 16), x[j]);
    } else if (u < 20) {
        float v = kv[t * ATT_LD + 512 + (u - 18) * 256 + j];
        if (FMT == KV_Q4) {
            x[j] = v;
            __syncthreads();
            smem_fwht256(x);
            __syncthreads();
            v = x[j];
        }
        kv_store<FMT>(c.v, c.vs, (int64_t)p * 2 + (u - 18), v);
    } else if (u < 24) {
        float v = j < 128 ? iqk[t * 640 + (u - 20) * 128 + j] : 0.f;
        float r = rsqrtf(block_sum(v * v) / 128 + eps);
        if (j < 128) x[j] = v * r * iq_norm[j];
        __syncthreads();
        rope_row(x, 128, cs, sn);
        __syncthreads();
        if (j < 128) iqout[(t * 4 + (u - 20)) * 128 + j] = x[j];
    } else {
        if (ring && j < 128) ikc[(p % IK_RING) * 128 + j] = __float2bfloat16(iqk[t * 640 + 512 + j]);
        if (p % 4 != 3) return;
        float s = 0.f;
        for (int r = p - 3; r <= p && j < 128; r++)
            s += __bfloat162float(r >= p - t ? __float2bfloat16(iqk[(r - p + t) * 640 + 512 + j]) : ikc[(r % IK_RING) * 128 + j]);
        float v = j < 128 ? __bfloat162float(__float2bfloat16(s * 0.25f)) : 0.f;
        float rr = rsqrtf(block_sum(v * v) / 128 + eps);
        if (j < 128) x[j] = v * rr * ik_norm[j];
        __syncthreads();
        rope_row(x, 128, rope_cs + (int64_t)(p - 3) * ROPE_DIM, rope_cs + (int64_t)(p - 3) * ROPE_DIM + ROPE_DIM / 2);
        __syncthreads();
        if (j < 128) bkc[(int64_t)(p / 4) * 128 + j] = __float2bfloat16(x[j]);
    }
}
extern "C" void k_attn_prep(const float *qg, const float *kv, const float *iqk, const float *q_norm, const float *k_norm,
                            const float *iq_norm, const float *ik_norm, const int *pos, const float *rope_cs, float *qout,
                            float *iqout, KV c, void *ikc, void *bkc, int ring, int T, cudaStream_t st) {
    auto k = c.fmt == KV_I8 ? attn_prep_k<KV_I8> : c.fmt == KV_Q4 ? attn_prep_k<KV_Q4> : attn_prep_k<KV_BF16>;
    launch(k, dim3(T, 25), dim3(256), st, qg, kv, iqk, q_norm, k_norm, iq_norm, ik_norm, pos, rope_cs, qout, iqout, c,
           (__nv_bfloat16 *)ikc, (__nv_bfloat16 *)bkc, ring, RMS_EPS);
}
// the raw indexer keys of a prompt chunk's last rows (positions p0 + T - 3 .., the ones a later block reads) into the ring
__global__ void ikc_tail_k(const float *iqk, __nv_bfloat16 *ikc, int p0, int T) {
    int t = T - 1 - blockIdx.x, j = threadIdx.x;
    if (t >= 0) ikc[((p0 + t) % IK_RING) * 128 + j] = __float2bfloat16(iqk[(int64_t)t * 640 + 512 + j]);
}
extern "C" void k_ikc_tail(const float *iqk, void *ikc, int p0, int T, cudaStream_t st) {
    ikc_tail_k<<<3, 128, 0, st>>>(iqk, (__nv_bfloat16 *)ikc, p0, T);
}

// QSA indexer. For query t (position p) the complete 4-token blocks are b < (p+1)/4. Block key = rope(norm(mean of
// the 4 raw keys), position 4b) (written by attn_prep_k); score = sum_heads relu(q_h . key) / sqrt(128). When a query
// has more than 512 complete blocks, it attends only to its top-512 blocks plus the incomplete tail. score: [T][lds];
// sel: bitmap [T][sw] (sw = the context limit / 128).
// Scores on tensor cores: rows (query t, head h) = 4t + h in m-tiles of 16, columns = blocks, K = 128 (bf16 mma, fp32
// accumulate). q is split into bf16 hi + lo parts (two products: fp32-level accuracy; the keys are bf16 already). The
// 128 dims are permuted alike in A and B so that a thread reads 8 contiguous dims (16 B) of a key per two k-steps:
// k-steps 2s, 2s+1 of thread (gid, tig) cover dims 32s + 8tig + 0..7. A warp scores 8 blocks per step; the grid
// strides over the blocks (its size is capped, see idx_grid in forward.c).
extern "C" int k_nsm(void) {
    static int n;
    if (!n) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0);
    return n;
}
extern "C" int k_idx_maxgrid(void) { return 4 * k_nsm(); }   // 680 on the 5090
__device__ __forceinline__ void mma_bf16(float *c, uint4 a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__global__ void __launch_bounds__(256) idx_score_k(const float *iq, const __nv_bfloat16 *bkc, const int *pos, float *score, int64_t lds,
                                                   int T) {
    PDL_ENTRY();
    // A fragments [m-tile][k pair s][hi k-step 2s, hi 2s+1, lo 2s, lo 2s+1][lane]
    __shared__ uint4 qa[MAXT * 4 / 16][4][4][WARP];
    int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, gid = lane / 4, tig = lane % 4;
    int nb = (*pos + T) / 4, MT = (4 * T + 15) / 16;
    for (int i = threadIdx.x; i < MT * 4 * WARP; i += blockDim.x) {
        int mt = i / (4 * WARP), sp = i / WARP % 4, l = i % WARP, g = l / 4, d0 = 32 * sp + 8 * (l % 4);
        uint32_t u[2][2][4];   // [hi/lo][k-step parity][a0..a3]
        for (int e = 0; e < 2; e++)
            for (int r = 0; r < 4; r++) {   // a0: row g, dims +0,1; a1: row g+8; a2: row g, dims +2,3; a3: row g+8
                int row = mt * 16 + g + 8 * (r & 1), d = d0 + 4 * e + 2 * (r >> 1);
                float x0 = row < 4 * T ? iq[row * 128 + d] : 0.f, x1 = row < 4 * T ? iq[row * 128 + d + 1] : 0.f;
                __nv_bfloat16 h0 = __float2bfloat16(x0), h1 = __float2bfloat16(x1);
                __nv_bfloat16 l0 = __float2bfloat16(x0 - __bfloat162float(h0)), l1 = __float2bfloat16(x1 - __bfloat162float(h1));
                u[0][e][r] = (uint32_t)__bfloat16_as_ushort(h0) | (uint32_t)__bfloat16_as_ushort(h1) << 16;
                u[1][e][r] = (uint32_t)__bfloat16_as_ushort(l0) | (uint32_t)__bfloat16_as_ushort(l1) << 16;
            }
        for (int k = 0; k < 4; k++) qa[mt][sp][k][l] = make_uint4(u[k / 2][k % 2][0], u[k / 2][k % 2][1], u[k / 2][k % 2][2], u[k / 2][k % 2][3]);
    }
    __syncthreads();
    for (int g0 = (blockIdx.x * 8 + w) * 8; g0 < nb; g0 += gridDim.x * 64) {
        int b = g0 + gid;
        uint4 k[4];
#pragma unroll
        for (int sp = 0; sp < 4; sp++)
            k[sp] = b < nb ? *(const uint4 *)(bkc + (int64_t)b * 128 + 32 * sp + 8 * tig) : make_uint4(0, 0, 0, 0);
        for (int mt = 0; mt < MT; mt++) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int sp = 0; sp < 4; sp++) {
                mma_bf16(c, qa[mt][sp][0][lane], k[sp].x, k[sp].y);
                mma_bf16(c, qa[mt][sp][1][lane], k[sp].z, k[sp].w);
                mma_bf16(c, qa[mt][sp][2][lane], k[sp].x, k[sp].y);
                mma_bf16(c, qa[mt][sp][3][lane], k[sp].z, k[sp].w);
            }
            // c0, c1: row gid, blocks g0 + 2tig + 0/1; c2, c3: row gid + 8. Row = 4t + h: sum relu over the 4 heads
            // (lanes gid^1, gid^2)
            for (int i = 0; i < 4; i++) {
                c[i] = fmaxf(c[i], 0.f);
                c[i] += __shfl_xor_sync(0xffffffff, c[i], 4);
                c[i] += __shfl_xor_sync(0xffffffff, c[i], 8);
            }
            if (gid % 4 == 0)
                for (int i = 0; i < 4; i++) {
                    int t = mt * 4 + gid / 4 + 2 * (i / 2), bc = g0 + 2 * tig + i % 2;
                    if (t < T && bc < nb) score[(int64_t)t * lds + bc] = c[i] * rsqrtf(128.f);
                }
        }
    }
}
// Per query: find the 512th largest score among its complete blocks by radix select on the float's order-preserving
// bits. A cluster of IDX_CL CTAs shares the query: each holds the keys of a contiguous range of blocks (a multiple of
// 32: whole mask words) in shared memory. Per pass every CTA pushes its digit histogram into all ranks (remote stores,
// which do not stall the sender), and after a cluster barrier every CTA sums them and picks the same digit. CL = 8
// ranks for contexts up to 262144, else 16 (a non-portable cluster size); past CL * 2048 keys a rank (contexts above
// 1M) the keys are read from the scores in global memory (L2) on every pass.
#define IDX_ST 1024   // threads per CTA
#define IDX_PER 2048   // blocks per rank: a query of fewer blocks takes fewer ranks (cluster barriers cost ~1 us)
#define IDX_SKEYS(cl) ((cl) * 1024)   // keys a rank holds in shared memory
__device__ __forceinline__ uint32_t fkey(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : u | 0x80000000u; }
template <int IDX_CL>
__global__ void __cluster_dims__(IDX_CL, 1, 1) __launch_bounds__(IDX_ST) idx_select_k(const float *score, int64_t lds, const int *pos, uint32_t *sel,
                                                                                         int sw) {
    PDL_ENTRY();
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    int t = blockIdx.y, p = *pos + t, nbt = (p + 1) / 4, rank = (int)cl.block_rank();
    if (nbt <= IDX_TOP) return;   // dense for this query (attention checks the same condition); the whole cluster
    int nr = min(IDX_CL, (nbt + IDX_PER - 1) / IDX_PER);   // ranks taking part
    if (rank >= nr) return;
    auto sync = [&]() { if (nr > 1) cl.sync(); else __syncthreads(); };   // one rank: block barriers only
    int per = (nbt + 32 * nr - 1) / (32 * nr) * 32, lo = min(nbt, rank * per), n = min(nbt, lo + per) - lo;
    const float *s = score + (int64_t)t * lds + lo;
    uint32_t *m = sel + (int64_t)t * sw + lo / 32;
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    extern __shared__ uint32_t skey[];   // [IDX_SKEYS(IDX_CL)]
    const bool sh = n <= IDX_SKEYS(IDX_CL);
    auto key = [&](int b) { return sh ? skey[b] : fkey(s[b]); };
    __shared__ int wh[8][256];   // digit histograms of the warps w % 8 (the scores crowd into few digits)
    // the histograms of all ranks (16-bit counts: n < 65536), double-buffered by pass: a rank writes buffer i again
    // only after the barrier of pass i + 1, which every rank passes after summing pass i
    __shared__ uint32_t rh[2][IDX_CL][128];
    __shared__ int lh[256], hist[256], geq[IDX_CL], pick, need, ecnt, wcnt[IDX_ST / WARP], tbase;
    if (sh)
        for (int b = threadIdx.x; b < n; b += IDX_ST) skey[b] = fkey(s[b]);
    if (threadIdx.x == 0) { need = IDX_TOP; ecnt = 0; }
    sync();   // every rank of the cluster runs (its shared memory exists)
    // radix select, 8 bits per pass: the key K of the 512th largest score
    uint32_t prefix = 0, mask = 0;
    for (int pass = 0, shift = 24; shift >= 0; pass++, shift -= 8) {
        for (int i = threadIdx.x; i < 8 * 256; i += IDX_ST) wh[i / 256][i % 256] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < n; b += IDX_ST)
            if ((key(b) & mask) == prefix) atomicAdd(&wh[w & 7][(key(b) >> shift) & 255], 1);
        __syncthreads();
        if (threadIdx.x < 256) {
            int h = 0;
            for (int i = 0; i < 8; i++) h += wh[i][threadIdx.x];
            lh[threadIdx.x] = h;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nr * 128; i += IDX_ST) {   // 128 words to each rank
            int r = i / 128, d = i % 128;
            cl.map_shared_rank(&rh[pass & 1][rank][0], r)[d] = (uint32_t)lh[2 * d] | (uint32_t)lh[2 * d + 1] << 16;
        }
        sync();
        if (threadIdx.x < 256) {
            int h = 0;
            for (int r = 0; r < nr; r++) h += (rh[pass & 1][r][threadIdx.x / 2] >> (16 * (threadIdx.x & 1))) & 0xffff;
            hist[threadIdx.x] = h;
        }
        __syncthreads();
        if (w == 0) {   // highest digit whose suffix count reaches the remaining need; lane l owns digits 8l..8l+7
            int loc = 0;
            for (int i = 0; i < 8; i++) loc += hist[8 * lane + i];
            int suf = loc;   // inclusive suffix sum over lanes l..31
            for (int o = 1; o < WARP; o <<= 1) {
                int v = __shfl_down_sync(0xffffffff, suf, o);
                if (lane + o < WARP) suf += v;
            }
            int nd = need;
            unsigned hit = __ballot_sync(0xffffffff, suf >= nd);
            if (lane == 31 - __clz(hit | 1)) {
                int cum = suf - loc, d = 8 * lane + 7;
                for (; d > 8 * lane; d--) {
                    if (cum + hist[d] >= nd) break;
                    cum += hist[d];
                }
                pick = d;
                need = nd - cum;
            }
        }
        __syncthreads();
        prefix |= (uint32_t)pick << shift;
        mask |= 255u << shift;
    }
    // keys above K are in; `need` of the keys equal to K remain to take, in index order: this rank's ties come after
    // those of the lower ranks. A warp covers 32 consecutive blocks, i.e. exactly one mask word, written from its ballot.
    int c = 0;
    for (int b = threadIdx.x; b < n; b += IDX_ST) c += key(b) == prefix;
    if (c) atomicAdd(&ecnt, c);
    __syncthreads();
    if (threadIdx.x < nr) *cl.map_shared_rank(&geq[rank], threadIdx.x) = ecnt;
    sync();   // also: no rank touches another's shared memory after this
    if (threadIdx.x == 0) {
        tbase = 0;
        for (int r = 0; r < rank; r++) tbase += geq[r];
    }
    int ties = need;
    __syncthreads();
    for (int b0 = 0; b0 < (n + 31) / 32 * 32; b0 += IDX_ST) {
        int b = b0 + threadIdx.x;
        uint32_t k = b < n ? key(b) : 0;
        bool eq = b < n && k == prefix;
        unsigned be = __ballot_sync(0xffffffff, eq);
        if (lane == 0) wcnt[w] = __popc(be);
        __syncthreads();
        int rk = tbase + __popc(be & ((1u << lane) - 1));
        for (int i = 0; i < w; i++) rk += wcnt[i];
        bool in = b < n && (k > prefix || (eq && rk < ties));
        unsigned word = __ballot_sync(0xffffffff, in);
        if (lane == 0 && b0 + 32 * w < n) m[(b0 + 32 * w) / 32] = word;
        __syncthreads();
        if (threadIdx.x == 0) for (int i = 0; i < IDX_ST / WARP; i++) tbase += wcnt[i];
        __syncthreads();
    }
}
extern "C" void k_indexer(const float *iq, const void *bkc, const int *pos, float *score, int64_t lds, uint32_t *sel, int sw, int T,
                          int max_blocks, cudaStream_t st) {
    launch(idx_score_k, dim3(min((max_blocks + 63) / 64, k_idx_maxgrid())), dim3(256), st, iq, (const __nv_bfloat16 *)bkc, pos, score, lds, T);
    static int init = 0;
    if (!init) {
        cudaFuncSetAttribute(idx_select_k<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, IDX_SKEYS(8) * 4);
        cudaFuncSetAttribute(idx_select_k<16>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cudaFuncSetAttribute(idx_select_k<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, IDX_SKEYS(16) * 4);
        init = 1;
    }
    if (sw * 128 <= 262144) launch_smem(idx_select_k<8>, dim3(8, T), dim3(IDX_ST), IDX_SKEYS(8) * 4, st, score, lds, pos, sel, sw);
    else launch_smem(idx_select_k<16>, dim3(16, T), dim3(IDX_ST), IDX_SKEYS(16) * 4, st, score, lds, pos, sel, sw);
}

#define ATT_SPLIT2 64    // max splits of attn2_k
// Flash-decoding over the window: block (kv head, group of ATT_TB query tokens, split) owns the 8 query heads of the
// kv head for those tokens (warp w = head w, one row per token) and a contiguous range of keys. K/V tiles of ATT_KT keys
// are staged in shared memory once for all rows; lane = key for the scores, lane = dims for P.V. The number of splits
// adapts to the context length on the device (the decode graph is replayed with a growing pos).
#define ATT_TB 1
#define ATT_KT 32
#define ATT_KW 130   // padded K row in 32-bit words (128 bf16 pairs + 2): 64-bit reads with lane = key are conflict-free
// listed 4-key blocks per split: a QSA row lists at most IDX_TOP + 1, a dense row (n < 2052 keys) at most n / 4 + 1
#define ATT_MAXKB 1088
#define ATT_SMEM (8 * ATT_TB * 256 * 4 + ATT_KT * ATT_KW * 4 + ATT_KT * 256 * 2)
__device__ __forceinline__ int att_nsplit(int n) { int s = (n + 127) / 128; return s < 1 ? 1 : s > ATT_SPLIT2 ? ATT_SPLIT2 : s; }
template <int FMT>
__global__ void __launch_bounds__(256) attn2_k(const float *q, KV kvc, const int *pos, const uint32_t *sel, int sw, int use_sel, float *part,
                                              int T) {
    PDL_ENTRY();
    extern __shared__ float smem[];
    float *qs = smem;                                               // [ATT_TB][8 heads][256]
    uint32_t *ks = (uint32_t *)(qs + 8 * ATT_TB * 256);             // [ATT_KT][ATT_KW] bf16 pairs
    __nv_bfloat16 *vs = (__nv_bfloat16 *)(ks + ATT_KT * ATT_KW);    // [ATT_KT][256]
    int kvh = blockIdx.x, tb = blockIdx.y * ATT_TB, sp = blockIdx.z, w = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int nt = min(ATT_TB, T - tb), p0 = *pos, nmax = p0 + T, S = att_nsplit(nmax);
    if (sp >= S) return;
    const int k1 = p0 + tb + nt;   // keys the row sees
    for (int i = threadIdx.x; i < nt * 8 * 256; i += blockDim.x)
        qs[i] = q[((int64_t)(tb + i / 2048) * 16 + kvh * 8 + (i / 256) % 8) * 256 + i % 256] * 0.0625f;   // 1/sqrt(256)
    // this split's share of the row's listed 4-key blocks (dense rows: every block with a key below n; QSA rows: the
    // selected ones and the incomplete tail block), in index order. QSA rows: the list cut into S equal parts of whole
    // tiles, so the splits get equal work wherever the selected blocks lie; dense rows: S equal key ranges of the window
    // (multiples of ATT_KT keys)
    static_assert(ATT_TB == 1, "one row a block");
    __shared__ int klist[ATT_MAXKB], wsum[8], nk;
    const int n = k1, nb = n / 4, nba = (n + 3) / 4, nwd = (nba + 31) / 32;
    const bool dense = !(use_sel && nb > IDX_TOP);
    int r0, r1;
    if (dense) {   // every block is listed: rank = block index
        const int pk = ((nmax + S - 1) / S + ATT_KT - 1) / ATT_KT * ATT_KT;
        r0 = min(nba, sp * pk / 4);
        r1 = min(nba, (min(sp * pk + pk, n) + 3) / 4);
        for (int i = threadIdx.x; i < r1 - r0; i += blockDim.x) klist[i] = r0 + i;
    } else {
        const uint32_t *srow = sel + (int64_t)tb * sw;
        auto word = [&](int i) {   // listed blocks 32 i .. 32 i + 31: the selected ones below nb, the tail block nb
            uint32_t x = 32 * i < nb ? srow[i] : 0u;
            if (32 * i + 32 > nb) x &= 32 * i >= nb ? 0u : (1u << (nb - 32 * i)) - 1;
            if (nba > nb && nb / 32 == i) x |= 1u << (nb % 32);
            return x;
        };
        const int wper = (nwd + 255) / 256, i0 = threadIdx.x * wper, i1 = min(nwd, i0 + wper);
        int c = 0;
        for (int i = i0; i < i1; i++) c += __popc(word(i));
        int incl = c;
        for (int o = 1; o < WARP; o <<= 1) {
            int v = __shfl_up_sync(0xffffffff, incl, o);
            if (lane >= o) incl += v;
        }
        if (lane == WARP - 1) wsum[w] = incl;
        __syncthreads();
        int rank = incl - c, total = 0;
        for (int i = 0; i < 8; i++) {
            if (i < w) rank += wsum[i];
            total += wsum[i];
        }
        const int per = ((total + S - 1) / S + ATT_KT / 4 - 1) / (ATT_KT / 4) * (ATT_KT / 4);
        r0 = sp * per;
        r1 = min(total, r0 + per);
        if (rank < r1 && rank + c > r0)
            for (int i = i0; i < i1; i++)
                for (uint32_t x = word(i); x; x &= x - 1, rank++)
                    if (rank >= r0 && rank < r1) klist[rank - r0] = 32 * i + __ffs(x) - 1;
    }
    if (threadIdx.x == 0) nk = max(0, r1 - r0);
    __syncthreads();
    int nkb = nk;
    float mx[ATT_TB], sm[ATT_TB], acc[ATT_TB][8];
#pragma unroll
    for (int i = 0; i < ATT_TB; i++) { mx[i] = -1e30f; sm[i] = 0.f; for (int j = 0; j < 8; j++) acc[i][j] = 0.f; }
    // tiles are software-pipelined: the next tile's K/V sit in registers (4 x 16 B of each per thread) while the
    // current one is computed, so every SM keeps 32 KB of loads in flight
    const int NL = ATT_KT * 32 / 256;
    uint4 pk_[NL], pv_[NL];
    auto fetch = [&](int ti) {
#pragma unroll
        for (int u = 0; u < NL; u++) {
            int i = threadIdx.x + u * 256, key = i / 32, c8 = i % 32, slot = ti + key / 4;
            int k = slot < nkb ? klist[slot] * 4 + key % 4 : k1;
            pk_[u] = pv_[u] = make_uint4(0, 0, 0, 0);
            if (k < k1) {
                pk_[u] = kv_ld8<FMT>(kvc.k, kvc.ks, (int64_t)k * 2 + kvh, c8);
                pv_[u] = kv_ld8<FMT>(kvc.v, kvc.vs, (int64_t)k * 2 + kvh, c8);
            }
        }
    };
    if (nkb > 0) fetch(0);
    for (int ti = 0; ti < nkb; ti += ATT_KT / 4) {   // tile = 8 listed blocks = 32 keys
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NL; u++) {
            int i = threadIdx.x + u * 256, key = i / 32, c8 = i % 32;
            uint2 *kr = (uint2 *)(ks + key * ATT_KW + c8 * 4);
            kr[0] = make_uint2(pk_[u].x, pk_[u].y); kr[1] = make_uint2(pk_[u].z, pk_[u].w);
            *(uint4 *)(vs + key * 256 + c8 * 8) = pv_[u];
        }
        __syncthreads();
        if (ti + ATT_KT / 4 < nkb) fetch(ti + ATT_KT / 4);
        int k = ti + lane / 4 < nkb ? klist[ti + lane / 4] * 4 + lane % 4 : k1;
#pragma unroll
        for (int i = 0; i < ATT_TB; i++) {
            if (i >= nt) break;
            // score: q as float4 broadcasts, K as 64-bit loads, 4 independent accumulators
            const float4 *qr = (const float4 *)(qs + (i * 8 + w) * 256);
            const uint2 *kr = (const uint2 *)(ks + lane * ATT_KW);
            float sa[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 16
            for (int d4 = 0; d4 < 64; d4++) {
                float4 qv = qr[d4];
                uint2 kv = kr[d4];
                float2 k01 = __bfloat1622float2(*(const __nv_bfloat162 *)&kv.x), k23 = __bfloat1622float2(*(const __nv_bfloat162 *)&kv.y);
                sa[d4 & 3] += qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
            }
            float sc = (sa[0] + sa[1]) + (sa[2] + sa[3]);
            int t = tb + i, n = p0 + t + 1, nb = n / 4;
            bool ok = k < k1 && k < n;
            if (ok && use_sel && nb > IDX_TOP && k < nb * 4) {
                const uint32_t *m = sel + (int64_t)t * sw;
                ok = (m[(k / 4) / 32] >> ((k / 4) % 32)) & 1;
            }
            float nm = fmaxf(mx[i], warp_max(ok ? sc : -1e30f));
            float c = __expf(mx[i] - nm), e = ok ? __expf(sc - nm) : 0.f;
            sm[i] = sm[i] * c + warp_sum(e);
            mx[i] = nm;
#pragma unroll
            for (int j = 0; j < 8; j++) acc[i][j] *= c;
            for (int key = 0; key < ATT_KT; key++) {
                float pk = __shfl_sync(0xffffffff, e, key);
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += pk * __bfloat162float(vs[key * 256 + lane + 32 * j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < ATT_TB; i++) {
        if (i >= nt) break;
        float *o = part + (((int64_t)(tb + i) * 16 + kvh * 8 + w) * ATT_SPLIT2 + sp) * 258;
#pragma unroll
        for (int j = 0; j < 8; j++) o[lane + 32 * j] = acc[i][j];
        if (lane == 0) { o[256] = mx[i]; o[257] = sm[i]; }
    }
}
// out[t][h*256+d] = (sum_s acc / sum_s sum) * sigmoid(gate); rot: the sum is rotated back first (KV_Q4)
template <bool ROT>
__global__ void attn_merge_k(const float *part, const float *qg, float *out, QX xq, const int *pos, int T, int nsplit) {
    PDL_ENTRY();
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    int S = nsplit ? nsplit : att_nsplit(*pos + T), stride = nsplit ? nsplit : ATT_SPLIT2;
    const float *p = part + ((int64_t)t * 16 + h) * stride * 258;
    // split weights in parallel (one thread per split), then every thread sums its dim over the splits with
    // independent loads (a serial chain of dependent loads here used to cost ~20 us)
    __shared__ float cw[ATT_SPLIT2], wm[2], wd[2], sden;
    float m = -1e30f, c = 0.f;
    if (d < ATT_SPLIT2) {   // warps 0 and 1
        m = d < S ? p[d * 258 + 256] : -1e30f;
        float wmax = warp_max(m);
        if (d % WARP == 0) wm[d / WARP] = wmax;
    }
    __syncthreads();
    if (d < ATT_SPLIT2) {
        float M = fmaxf(wm[0], wm[1]);
        c = d < S ? __expf(m - M) : 0.f;
        cw[d] = c;
        float dn = warp_sum(d < S ? c * p[d * 258 + 257] : 0.f);
        if (d % WARP == 0) wd[d / WARP] = dn;
    }
    __syncthreads();
    if (d == 0) sden = wd[0] + wd[1];
    __syncthreads();
    float num = 0.f;
#pragma unroll 8
    for (int s = 0; s < S; s++) num += p[s * 258 + d] * cw[s];
    float v = num / sden;
    if (ROT) {
        __shared__ float x[256];
        x[d] = v;
        __syncthreads();
        smem_fwht256(x);
        __syncthreads();
        v = x[d];
    }
    v *= sigm(qg[t * ATT_LD + h * 512 + 256 + d]);
    out[t * 4096 + h * 256 + d] = v;
    quant32(v, xq, t, 4096, h * 256 + d);
}
extern "C" void k_attention(const float *q, KV c, const int *pos, const uint32_t *sel, int sw, int use_sel, float *part, const float *qg,
                            float *out, QX xq, int T, cudaStream_t st) {
    static int init = 0;
    auto k = c.fmt == KV_I8 ? attn2_k<KV_I8> : c.fmt == KV_Q4 ? attn2_k<KV_Q4> : attn2_k<KV_BF16>;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(attn2_k<KV_BF16>, cudaFuncAttributeMaxDynamicSharedMemorySize, ATT_SMEM);
        cudaFuncSetAttribute(attn2_k<KV_I8>, cudaFuncAttributeMaxDynamicSharedMemorySize, ATT_SMEM);
        cudaFuncSetAttribute(attn2_k<KV_Q4>, cudaFuncAttributeMaxDynamicSharedMemorySize, ATT_SMEM);
    }
    int rot = c.fmt == KV_Q4;
    if (T >= 2) {
        // without PDL from T = 2: its blocks (large shared memory) launched early sit on the SMs and slow the kernels
        // before it (TBENCH T=2/3/6/8: -70..-90 us a window); at T = 1 the early launch still pays (+20 us without)
        k<<<dim3(2, (T + ATT_TB - 1) / ATT_TB, ATT_SPLIT2), 256, ATT_SMEM, st>>>(q, c, pos, sel, sw, use_sel, part, T);
        launch(rot ? attn_merge_k<true> : attn_merge_k<false>, dim3(T, 16), dim3(256), st, part, qg, out, xq, pos, T, 0);
        return;
    }
    launch_smem(k, dim3(2, (T + ATT_TB - 1) / ATT_TB, ATT_SPLIT2), dim3(256), ATT_SMEM, st, q, c, pos, sel, sw, use_sel, part, T);
    launch(rot ? attn_merge_k<true> : attn_merge_k<false>, dim3(T, 16), dim3(256), st, part, qg, out, xq, pos, T, 0);
}
// ---------------------------------------------------------------------------------------------------------------
// MoE routing. logits[T][257] = [router 256 | shared-expert gate]. One block: softmax + top-8 + renormalize per token,
// then the plan: one group per distinct expert, its pairs (in_row = token, out_row = token*8 + slot).
// ---------------------------------------------------------------------------------------------------------------
__global__ void moe_route_k(const float *logits, int T, Plan *plan_gu, Plan *plan_down, float *wts) {
    PDL_ENTRY();
    route_body(logits, T, plan_gu, plan_down, wts);
}
extern "C" void k_moe_route(const float *logits, int T, Plan *gu, Plan *down, float *wts, cudaStream_t st) {
    launch(moe_route_k, dim3(1), dim3(256), st, logits, T, gu, down, wts);
}

// ---------------------------------------------------------------------------------------------------------------
// PLE (layer 1). n-gram ids from the token history (EOS-separated segments), rows gathered from the table (host-mapped,
// or in VRAM on a large GPU; IQ4_NL, 72-byte rows, or Q8_0, 136-byte rows): emb[T][16 heads x 128].
// ---------------------------------------------------------------------------------------------------------------
__global__ void ple_embed_k(const int *tokens, const int *pos, const uint8_t *table, PleHash hs, float *emb, int q8) {
    PDL_ENTRY();
    int t = blockIdx.x, hh = blockIdx.y, j = threadIdx.x;   // 16 heads, 128 threads
    int p = *pos + t;
    long long t0 = tokens[p];
    long long t1 = p >= 1 ? tokens[p - 1] : hs.eos;
    long long t2 = p >= 2 ? tokens[p - 2] : hs.eos;
    if (t1 == hs.eos) t2 = hs.eos;   // an n-gram never reaches across an EOS
    long long mixed = (t0 * hs.mult[0]) ^ (t1 * hs.mult[1]);
    if (hh >= 8) mixed ^= t2 * hs.mult[2];
    long long id = mixed % hs.size[hh] + hs.offset[hh];   // mixed >= 0: multipliers keep products below 2^63
    __shared__ __align__(4) uint8_t row[136];
    const int words = q8 ? 34 : 18;   // one 128-value row: 4 blocks of 34 or 18 bytes
    if (j < words) *(uint32_t *)(row + 4 * j) = *(const uint32_t *)(table + id * (4 * words) + 4 * j);   // zero-copy over PCIe when host-mapped
    __syncthreads();
    emb[t * 2048 + hh * 128 + j] = deq_tab(row, j, q8);
}
extern "C" void k_ple_embed(const int *tokens, const int *pos, const uint8_t *table, PleHash hs, float *emb, int T, cudaStream_t st) {
    launch(ple_embed_k, dim3(T, 16), dim3(128), st, tokens, pos, table, hs, emb, ple_q8);
}
// per (t, stream): gate = signed_sqrt(norm_k(key_s) . norm_q(h_s) / sqrt(2048)); val_s = sigmoid(gate) * value;
// vn_s = norm_conv(val_s). key[T][8192], value[T][2048] from GEMVs.
__global__ void ple_gate_k(const float *h, const float *key, const float *value, const float *nk, const float *nq, const float *nc,
                           float *val, float *vn, float eps) {
    PDL_ENTRY();
    int t = blockIdx.x, s = blockIdx.y;
    int64_t base = (int64_t)t * 8192 + s * 2048;
    float kk = 0.f, qq = 0.f, kq = 0.f, vv = 0.f;
    for (int c = threadIdx.x; c < 2048; c += blockDim.x) {
        float k = key[base + c], q = h[base + c], v = value[t * 2048 + c];
        kk += k * k; qq += q * q; kq += k * nk[s * 2048 + c] * q * nq[s * 2048 + c]; vv += v * v;
    }
    kk = block_sum(kk); qq = block_sum(qq); kq = block_sum(kq); vv = block_sum(vv);
    float g = kq * rsqrtf(kk / 2048 + eps) * rsqrtf(qq / 2048 + eps) / sqrtf(2048.f);
    g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    float sg = sigm(g);
    float rv = rsqrtf(sg * sg * vv / 2048 + eps);
    for (int c = threadIdx.x; c < 2048; c += blockDim.x) {
        float v = sg * value[t * 2048 + c];
        val[base + c] = v;
        vn[base + c] = v * rv * nc[s * 2048 + c];
    }
}
// h += val + silu(dilated causal conv(vn)): out[t] = sum_k w[k] * vn[t - (3-k)*3], history = 9 rows
__global__ void ple_conv_k(float *h, const float *val, const float *vn, const float *hist, const float *w) {
    PDL_ENTRY();
    int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 0.f;
    for (int k = 0; k < 4; k++) {
        int src = t - (3 - k) * 3;   // < 0: history row 9 + src
        float x = src >= 0 ? vn[(int64_t)src * 8192 + c] : hist[(9 + src) * 8192 + c];
        a += w[c * 4 + k] * x;
    }
    h[(int64_t)t * 8192 + c] += val[(int64_t)t * 8192 + c] + silu(a);
}
extern "C" void k_ple_mix(float *h, const float *key, const float *value, const float *nk, const float *nq, const float *nc,
                          const float *hist, const float *conv_w, float *val, float *vn, int T, cudaStream_t st) {
    launch(ple_gate_k, dim3(T, 4), dim3(512), st, h, key, value, nk, nq, nc, val, vn, RMS_EPS);
    launch(ple_conv_k, dim3(8192 / 256, T), dim3(256), st, h, val, vn, hist, conv_w);
}

// ---------------------------------------------------------------------------------------------------------------
// Output: argmax per row (greedy).
// ---------------------------------------------------------------------------------------------------------------
// greedy token per row: ARGMAX_B blocks per row each reduce a slice to (value, index); the last block of a row to
// finish reduces the row's partials (ties -> lower index)
#define ARGMAX_B 64
__device__ float am_val[MAXT][ARGMAX_B];
__device__ int am_idx[MAXT][ARGMAX_B];
__device__ unsigned am_count[MAXT];
__device__ __forceinline__ void am_merge(float &bv, int &bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}
__device__ void am_block(float &bv, int &bi) {   // block-wide argmax, result valid in thread 0
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int o = 16; o; o >>= 1) am_merge(bv, bi, __shfl_xor_sync(0xffffffff, bv, o), __shfl_xor_sync(0xffffffff, bi, o));
    int w = threadIdx.x / WARP, l = threadIdx.x % WARP;
    __syncthreads();
    if (l == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        bv = l < (int)(blockDim.x / WARP) ? sv[l] : -1e30f;
        bi = l < (int)(blockDim.x / WARP) ? si[l] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) am_merge(bv, bi, __shfl_xor_sync(0xffffffff, bv, o), __shfl_xor_sync(0xffffffff, bi, o));
    }
}
__device__ void am_row(const float *logits, int vocab, int *out) {   // block (b, t) of the argmax grid
    int t = blockIdx.y, b = blockIdx.x;
    const float *l = logits + (int64_t)t * vocab;
    int per = (vocab + ARGMAX_B - 1) / ARGMAX_B, lo = b * per, hi = min(vocab, lo + per);
    float bv = -1e30f;
    int bi = 0x7fffffff;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) am_merge(bv, bi, l[i], i);
    am_block(bv, bi);
    __shared__ int last;
    if (threadIdx.x == 0) {
        am_val[t][b] = bv; am_idx[t][b] = bi;
        __threadfence();
        last = atomicAdd(&am_count[t], 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = -1e30f; bi = 0x7fffffff;
    for (int k = threadIdx.x; k < ARGMAX_B; k += blockDim.x) am_merge(bv, bi, __ldcg(&am_val[t][k]), __ldcg(&am_idx[t][k]));
    am_block(bv, bi);
    if (threadIdx.x == 0) { out[t] = bi; am_count[t] = 0; }
}
__global__ void argmax_k(const float *logits, int vocab, int *out, int T) {
    PDL_ENTRY();
    am_row(logits, vocab, out);
}
extern "C" void k_argmax(const float *logits, int vocab, int *out, int T, cudaStream_t st) {
    launch(argmax_k, dim3(ARGMAX_B, T), dim3(256), st, logits, vocab, out, T);
}
// Sampling (temperature / top-k / top-p) for every row of a window, or argmax when sp->temp <= 0. A row's token is
// drawn with a uniform from (seed, the row's absolute position), so a re-verified position draws the same token and the
// speculative loop's rule (accept a draft while it equals the target's token) samples exactly from the target.
// ARGMAX_B blocks per row each select their slice's top SAMP_K (radix select, below); the last block of the row selects
// the top SAMP_K of the ARGMAX_B x SAMP_K candidates, ranks them and samples among the first min(top_k, SAMP_K).
#define SAMP_K 64
#define SP_PT 16   // pairs per thread (256 threads): a block's slice (>= vocab / ARGMAX_B) and the ARGMAX_B x SAMP_K merge
static_assert(SP_PT * 256 == ARGMAX_B * SAMP_K, "the merge holds SP_PT pairs a thread");
__device__ float sp_val[MAXT][ARGMAX_B * SAMP_K];
__device__ int sp_idx[MAXT][ARGMAX_B * SAMP_K];
__device__ unsigned sp_count[MAXT];
// a pair's rank key: the larger key is the better pair (larger value, then the lower index; -0 counts as +0)
__device__ __forceinline__ unsigned long long sp_key(float v, int i) {
    unsigned u = __float_as_uint(v == 0.f ? 0.f : v);
    u = u & 0x80000000u ? ~u : u | 0x80000000u;
    return (unsigned long long)u << 32 | (0xffffffffu - (unsigned)i);
}
// The block's SAMP_K best keys (SP_PT a thread, distinct; at least SAMP_K of them), as the keys k with
// (k & msk) >= p: a radix select over the key bytes, most significant first, that stops at the first byte where the
// bucket holding the SAMP_K-th best has no other keys.
__device__ void sp_select(const unsigned long long (&k)[SP_PT], unsigned long long &p, unsigned long long &msk) {
    __shared__ unsigned hist[256];
    __shared__ unsigned long long s_p;
    __shared__ int s_need, s_done;
    const int tid = threadIdx.x, lane = tid % WARP;
    int need = SAMP_K;
    p = 0; msk = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < SP_PT; j++) {
            bool in = (k[j] & msk) == p;
            unsigned d = (unsigned)(k[j] >> shift) & 255, peers = __match_any_sync(0xffffffff, in ? d : 256 + lane);
            if (in && lane == __ffs(peers) - 1) atomicAdd(&hist[d], __popc(peers));   // one add per digit a warp
        }
        __syncthreads();
        if (tid < WARP) {   // lane l: bins 255 - 8l .. 248 - 8l; the digit is the bin where the count from the top reaches need
            int c[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) { c[j] = hist[255 - 8 * lane - j]; sum += c[j]; }
            int incl = sum;
#pragma unroll
            for (int o = 1; o < WARP; o <<= 1) {
                int v = __shfl_up_sync(0xffffffff, incl, o);
                if (lane >= o) incl += v;
            }
            int excl = incl - sum;
            if (excl < need && incl >= need) {
                int j = 0;
                while (excl + c[j] < need) excl += c[j++];
                s_p = p | (unsigned long long)(255 - 8 * lane - j) << shift;
                s_need = need - excl;
                s_done = c[j] == need - excl;
            }
        }
        __syncthreads();
        p = s_p; need = s_need; msk |= 255ull << shift;
        int done = s_done;
        __syncthreads();   // (hist and s_* are rewritten by the next byte)
        if (done) return;
    }
}
__device__ __forceinline__ float sp_uniform(unsigned long long seed, long long pos) {
    unsigned long long z = seed * 0x9E3779B97F4A7C15ull + (unsigned long long)pos * 0xBF58476D1CE4E5B9ull + 0x94D049BB133111EBull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (float)((z >> 40) * (1.0 / 16777216.0));
}
__global__ void sample_k(const float *logits, int vocab, int *out, int T, const SampleP *sp, const int *pos) {
    PDL_ENTRY();
    const float temp = sp->temp;
    if (temp <= 0.f) {   // greedy
        am_row(logits, vocab, out);
        return;
    }
    int t = blockIdx.y, b = blockIdx.x;
    const float *l = logits + (int64_t)t * vocab;
    int per = (vocab + ARGMAX_B - 1) / ARGMAX_B, lo = b * per, hi = min(vocab, lo + per);
    float x[SP_PT];
    int xi[SP_PT];
    unsigned long long key[SP_PT], p, msk;
#pragma unroll
    for (int j = 0; j < SP_PT; j++) {   // the slice; padding keys are 0, below every pair
        int i = lo + threadIdx.x + j * blockDim.x;
        x[j] = i < hi ? l[i] : 0.f;
        xi[j] = i;
        key[j] = i < hi ? sp_key(x[j], i) : 0;
    }
    sp_select(key, p, msk);
    __shared__ int cnt;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < SP_PT; j++)
        if ((key[j] & msk) >= p) {
            int q = atomicAdd(&cnt, 1);
            sp_val[t][b * SAMP_K + q] = x[j]; sp_idx[t][b * SAMP_K + q] = xi[j];
        }
    __threadfence();   // every writer's own stores, before the block counts itself in
    __shared__ int last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&sp_count[t], 1) == gridDim.x - 1;
        cnt = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
#pragma unroll
    for (int j = 0; j < SP_PT; j++) {   // the row's ARGMAX_B x SAMP_K candidates
        int i = threadIdx.x + j * blockDim.x;
        x[j] = __ldcg(&sp_val[t][i]); xi[j] = __ldcg(&sp_idx[t][i]);
        key[j] = sp_key(x[j], xi[j]);
    }
    sp_select(key, p, msk);
    __shared__ float v[SAMP_K];
    __shared__ int ix[SAMP_K];
    __shared__ unsigned long long kk[SAMP_K];
    __shared__ float cv[SAMP_K];
    __shared__ int ci[SAMP_K];
#pragma unroll
    for (int j = 0; j < SP_PT; j++)
        if ((key[j] & msk) >= p) {
            int q = atomicAdd(&cnt, 1);
            kk[q] = key[j]; cv[q] = x[j]; ci[q] = xi[j];
        }
    __syncthreads();
    if (threadIdx.x < SAMP_K) {   // best first: a pair's place is the number of better pairs
        unsigned long long my = kk[threadIdx.x];
        int r = 0;
        for (int j = 0; j < SAMP_K; j++) r += kk[j] > my;
        v[r] = cv[threadIdx.x]; ix[r] = ci[threadIdx.x];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sp_count[t] = 0;
        int k = sp->top_k > 0 && sp->top_k < SAMP_K ? sp->top_k : SAMP_K;
        float z = 0.f, w[SAMP_K];
        for (int i = 0; i < k; i++) { w[i] = __expf((v[i] - v[0]) / temp); z += w[i]; }
        float topp = sp->top_p > 0.f && sp->top_p < 1.f ? sp->top_p : 1.f, c = 0.f;
        int n = k;
        for (int i = 0; i < k; i++) {   // nucleus: the smallest prefix holding top_p of the mass
            c += w[i] / z;
            if (c >= topp) { n = i + 1; break; }
        }
        float zn = 0.f;
        for (int i = 0; i < n; i++) zn += w[i];
        float u = sp_uniform(sp->seed, (long long)*pos + t) * zn, acc = 0.f;
        int pick = ix[n - 1];
        for (int i = 0; i < n; i++) {
            acc += w[i];
            if (u < acc) { pick = ix[i]; break; }
        }
        out[t] = pick;
    }
}
extern "C" void k_sample(const float *logits, int vocab, int *out, int T, const SampleP *sp, const int *pos, cudaStream_t st) {
    launch(sample_k, dim3(ARGMAX_B, T), dim3(256), st, logits, vocab, out, T, sp, pos);
}
// timeline probe: after the previous kernel is complete, record the GPU's global nanosecond timer in t[i]
__global__ void stamp_k(unsigned long long *t, int i) {
    PDL_ENTRY();
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    t[i] = v;
}
extern "C" void k_stamp(unsigned long long *t, int i, cudaStream_t st) { launch(stamp_k, dim3(1), dim3(32), st, t, i); }
__global__ void add_pos_k(int *pos, const int *n) {
    PDL_ENTRY(); *pos += *n; }
extern "C" void k_add_pos(int *pos, const int *n, cudaStream_t st) { launch(add_pos_k, dim3(1), dim3(1), st, pos, n); }
