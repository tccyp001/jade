// CUDA kernels of the batched prompt path (prefill): chunks of up to PF_MAXT tokens, written once into the caches and
// the recurrent state (no verification, no replay). The decode windows (T <= MAXT) keep the kernels of kernels.cu.
//
//   GEMM: int8 tensor cores (mma m16n8k32) over the GGUF codes (Q8_0 planes, Q4_K blocks) and the int8 activations
//         of quant_x_k, scaled per 32 in fp32; the dense Q8_0 matrices with one scale a row (weights requantized once,
//         x per GEMM) take the whole K in int32. Grouped form for the MoE: token rows sorted per expert, one tile
//         list over all experts; gate/up with SwiGLU and the int8 quantization of the hidden rows in the epilogue,
//         down to bf16 rows.
//   BF16 matrices (PLE, indexer projections): bf16 tensor cores, x as a hi / lo pair of bf16 planes.
//   DeltaNet: conv + norms + gates for the whole chunk, then the delta rule in blocks of 64 tokens (WY form, fp16
//         tensor cores, the state in fp32 across the blocks), then the gated RMSNorm.
//   Attention: the QSA indexer for every query of the chunk (block keys, scores, top-512 bitmaps), then a
//         FlashAttention-style kernel over each query's (selected) keys on bf16 tensor cores.
//   Hyper-connections: norm and mix per token without the normalized copy (rebuilt from h and the norm factors);
//         the residual h in fp16 between the steps, one scale per token and stream.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"

#define WARP 32
__device__ __forceinline__ float pf_warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float pf_warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ float pf_block_sum(float v) {   // blockDim.x a multiple of 32; every thread gets the result
    __shared__ float tmp[32];
    __shared__ float res;
    v = pf_warp_sum(v);
    int w = threadIdx.x / WARP, l = threadIdx.x % WARP;
    __syncthreads();
    if (l == 0) tmp[w] = v;
    __syncthreads();
    if (w == 0) {
        v = l < (int)(blockDim.x / WARP) ? tmp[l] : 0.f;
        v = pf_warp_sum(v);
        if (l == 0) res = v;
    }
    __syncthreads();
    return res;
}
__device__ __forceinline__ float pf_silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float pf_sigm(float x) { return 1.f / (1.f + __expf(-x)); }
// the int8 activation format (QX) of one value per lane; a full warp holds columns c0..c0+31 of row r (as quant32)
__device__ __forceinline__ void pf_quant32(float v, QX q, int64_t r, int cols, int c) {
    if (!q.q) return;
    float d = pf_warp_max(fabsf(v)) / 127.f;
    int x = d > 0.f ? __float2int_rn(v / d) : 0;
    q.q[r * cols + c] = (int8_t)x;
    for (int o = 8; o; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);
    if ((c & 15) == 0) q.s[r * (cols / 16) + c / 16] = d * (float)x;
    if ((c & 31) == 0) q.d[r * (cols / 32) + c / 32] = d;
}
__device__ __forceinline__ uint32_t pf_s32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 16 (or 8) bytes global -> shared, asynchronously; src_bytes = 0 fills zeros
__device__ __forceinline__ void cp16(void *dst, const void *src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(pf_s32(dst)), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp8(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(pf_s32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// ---------------------------------------------------------------------------------------------------------------
// GEMM: y[yrow(i)][r] = sum_k W[e][r][k] x[xrow(i)][k] for the token rows i of each tile. Persistent CTAs take tiles
// of BM weight rows x BN tokens, K in stages of KS through an NS-slot ring (across tile boundaries). Thread 0 loads a
// stage with TMA (2-D boxes, swizzled so that the ldmatrix rows fall on distinct banks): weight codes (Q4_K: the
// stage's qs bytes), Q8_0 weight scales, and for contiguous token rows the x codes (Q8_0: and scales); gathered token
// rows (xmap) are copied by all threads with cp.async into the same layout. Q4_K: the next stage's scales / mins and x
// scales / block sums are read from global memory during a stage and decoded into shared tables after it.
// 8 warps as WR (rows) x 8 / WR (tokens). Per 32-wide block one mma gives the exact integer dot, offset by PG_MAGIC so
// that its bits read as a float are 1.5 * 2^23 + dot (no int -> float conversion); one fma with the weight scale and
// -1.5 * 2^23 times it (both exact) gives dot * dw rounded once, a second fma adds it times the activation scale.
// Q4_K: plus -min * the activations' block sum, a third fma. Row-scaled (PG_Q8R): the mma accumulates over K in int32,
// scaled once by the weight row's and the token's scales. Output in fp32, fp16 or bf16 (OUT), or SW (below).
// ---------------------------------------------------------------------------------------------------------------
#define PG_MAGIC 0x4B400000   // int32 c + PG_MAGIC read as float = 1.5 * 2^23 + c exactly, for |c| < 2^22
#define PG_MAGIC_F 12582912.f
// d = a . b + PG_MAGIC
__device__ __forceinline__ void pg_mma(int *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(PG_MAGIC));
}
// d = a . b + d (the whole K in int32: row-scaled operands)
__device__ __forceinline__ void pg_mma_acc(int *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pg_ldsm4(uint32_t *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(pf_s32(p)));
}
__device__ __forceinline__ void pg_wait(uint64_t *b, int parity) {
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared.b64 p, [%0], %1; @!p bra W; }" ::"r"(pf_s32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void pg_tma(void *dst, const CUtensorMap *m, int c0, int c1, uint64_t *b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(pf_s32(dst)), "l"(m), "r"(c0), "r"(c1), "r"(pf_s32(b)));
}
// byte offset of 16-byte chunk c of row r in a box of RB-byte rows, TMA-swizzled (RB = 128: 128B mode, 64: 64B mode)
template <int RB> __device__ __forceinline__ int pg_swz(int r, int c) {
    return r * RB + 16 * (RB == 128 ? c ^ (r & 7) : RB == 64 ? c ^ ((r >> 1) & 3) : c);
}
struct PgMaps { const CUtensorMap *w, *ws, *x, *xd; };   // weight codes (Q4_K: qs bytes), x codes; Q8_0: weight and x scales
                                                        // (descriptors in global memory)
enum { PG_F32, PG_F16, PG_BF16 };   // GEMM output: y in fp32, fp16 or bf16
#define PG_Q8R 100   // a Q8_0 matrix whose blocks share one scale a row, times int8 x with one scale a row
template <int TYPE, int BM, int BN, int KS>
struct PgLay {   // one slot, each box 1024-aligned (the swizzle pattern follows the address bits)
    static constexpr int NB = KS / 32, WB = TYPE == QT_Q4_K ? KS / 2 : KS;   // weight bytes of a row a stage (Q4_K: qs)
    static constexpr int A(int v) { return (v + 1023) / 1024 * 1024; }
    static constexpr bool Q8 = TYPE == QT_Q8_0;   // Q4_K: scales, mins and the x scales / sums come from the prep tables
    static constexpr int W = 0, WS = A(W + BM * WB);                         // codes | qs; Q8_0: 8 scales a row
    static constexpr int X = WS + (Q8 ? A(BM * 16) : 0), XD = A(X + BN * KS);   // x codes; Q8_0: 4 scales a row
    static constexpr int SIZE = A(XD + (Q8 ? BN * 16 : 0));
    static constexpr int TX = BM * WB + (Q8 ? BM * 16 : 0);   // bytes of the weight boxes
    static constexpr int TXX = BN * KS + (Q8 ? BN * 16 : 0);   // of the x boxes
};
// SW: W is a gate/up pair (rows [gate | up]); a CTA's row block holds BM / 2 gate rows and the matching up rows, a
// warp's m16 tile 0 the gate and tile 1 the up rows of the same 16 columns; the output is silu(gate) * up quantized
// as quant_x_k does (into hq rows hrow0 + token row; a 32-column block spans two warps, whose amax meet in smem).
template <int TYPE, int BM, int BN, int KS, int NS, int WR, bool GR, bool GX, bool SW, int OUT = PG_F32>
__global__ void __launch_bounds__(256, 1) pf_gemm_k(const PgMaps mp, QW W, const PfTile *tiles, const int *ntiles,
                                                    const int *xmap, const int *ymap, QX xq, int T, void *y, int64_t ldy, int nz,
                                                    QX hq, int64_t hrow0) {
    using L = PgLay<TYPE, BM, BN, KS>;
    constexpr int WC = 8 / WR, MT = BM / 16 / WR, NT = BN / 8 / WC, NB = L::NB;   // warps by tokens; m16 / n8 tiles of a warp
    static_assert(NT % 2 == 0, "B fragments of two n8 tiles a ldmatrix");
    static_assert(!SW || (MT == 2 && BM / 2 == WR * 16), "SW: a warp holds 16 gate and the 16 matching up rows");
    extern __shared__ uint8_t sm_raw[];
    uint8_t *sm = sm_raw + ((1024 - (pf_s32(sm_raw) & 1023)) & 1023);   // 1024-aligned (the swizzle follows address bits)
    __shared__ __align__(8) uint64_t full[NS];
    // Q4_K prep tables of a stage (two: the next stage's is written during this one, from global memory): per smem row
    // and block (dw, -magic dw, -min), per block and token pair (dx, dx, sx, sx); x rows of a tile (gathered)
    constexpr bool Q4 = TYPE == QT_Q4_K, RQ = TYPE == PG_Q8R;
    __shared__ float4 ptw[Q4 ? 2 : 1][Q4 ? BM * NB : 1], ptx[Q4 ? 2 : 1][Q4 ? NB * BN / 2 : 1];
    __shared__ int xrow[Q4 && GX ? 2 : 1][Q4 && GX ? BN : 1];
    __shared__ float hmax[SW ? 8 : 1][SW ? BN : 1];   // SW: per warp and token, amax of its 16 columns
    // persistent: CTA b takes tiles b, b + grid, ... in the order (row block, token tile, K part); their stages stream
    // through one ring, so a tile's first stages load while the previous one finishes
    const int K = W.cols, nks = K / KS / nz, nrb = (W.rows + BM - 1) / BM;
    const int ntt = GR ? *ntiles : (T + BN - 1) / BN, ntile = nrb * ntt * nz;
    struct Tile { int expert, start, n, r0, kz0, z; };
    auto tile = [&](int i) {
        Tile tl;
        tl.r0 = i % nrb * BM;
        const int j = i / nrb % ntt;
        tl.z = i / nrb / ntt;
        tl.kz0 = tl.z * nks;
        if (GR) { PfTile p = tiles[j]; tl.expert = p.expert; tl.start = p.start; tl.n = p.n; }
        else { tl.expert = 0; tl.start = j * BN; tl.n = min(BN, T - tl.start); }
        return tl;
    };
    const int tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, g = lane >> 2, t = lane & 3;
    const int wm = w % WR, wn = w / WR;
    auto srow = [&](int mt) { return SW ? mt * (BM / 2) + wm * 16 : (wm * MT + mt) * 16; };   // first smem row of m16 tile mt
    if (tid < NS) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(pf_s32(&full[tid])), "r"(GX ? 1 + 256 : 1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    int pi = blockIdx.x, pks = 0, pq = 0;   // producer: tile, stage in it, stage count
    Tile pt = tile(pi < ntile && (GX || !tid) ? pi : 0);
    const int gr = tid / (256 / BN), gsub = tid % (256 / BN);   // gathered rows: this thread's row and its pieces
    int64_t gx = GX && pi < ntile && gr < pt.n ? xmap[pt.start + gr] : 0;
    auto produce = [&]() {   // the next stage into its slot (only thread 0 tracks it, unless rows are gathered)
        if ((!GX && tid) || pi >= ntile) return;
        uint8_t *st = sm + (pq % NS) * L::SIZE;
        uint64_t *fb = &full[pq % NS];
        const int k0 = (pt.kz0 + pks) * KS, wrow = pt.expert * W.rows + (SW ? pt.r0 / 2 : pt.r0);
        if (tid == 0) {
            asm volatile("{ .reg .b64 s; mbarrier.arrive.expect_tx.shared.b64 s, [%0], %1; }" ::"r"(pf_s32(fb)), "r"(L::TX + (GX ? 0 : L::TXX)));
#pragma unroll
            for (int h = 0; h < (SW ? 2 : 1); h++) {   // SW: the gate rows, then the up rows (boxes of BM / 2 rows)
                const int wr = wrow + h * W.rows / 2, o = h * BM / 2;
                if (!Q4) {
                    pg_tma(st + L::W + o * KS, mp.w, k0, wr, fb);
                    if (L::Q8) pg_tma(st + L::WS + o * 16, mp.ws, k0 / 32 / 8 * 8, wr, fb);
                } else {
                    pg_tma(st + L::W + o * (KS / 2), mp.w, (k0 / 256) * 144 + 16 + (k0 % 256) / 2, wr, fb);
                }
            }
            if (!GX) {
                pg_tma(st + L::X, mp.x, k0, pt.start, fb);
                if (L::Q8) pg_tma(st + L::XD, mp.xd, k0 / 32 / 4 * 4, pt.start, fb);
            }
        }
        if (GX && gr < pt.n) {   // gathered rows into the TMA layout; rows past n keep what they hold (not stored)
            constexpr int NP = KS / 16 + L::Q8;   // 16-byte pieces of a row: codes, Q8_0 scales
            for (int c = gsub; c < NP; c += 256 / BN) {
                if (c < KS / 16) cp16(st + L::X + pg_swz<KS>(gr, c), xq.q + gx * K + k0 + c * 16, 16);
                else cp16(st + L::XD + gr * 16, xq.d + gx * (K / 32) + k0 / 32 / 4 * 4, 16);
            }
        }
        if (GX) asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(pf_s32(fb)) : "memory");
        pq++;
        if (++pks == nks) {
            pks = 0;
            pi += gridDim.x;
            if (pi < ntile) {
                pt = tile(pi);
                if (GX && gr < pt.n) gx = xmap[pt.start + gr];   // used a stage later: the load latency is hidden
            }
        }
    };
    for (int s = 0; s < NS - 1; s++) produce();
    // ldmatrix lanes: A rows (lane % 8) + 8 (lane / 8 % 2), k half lane / 16; B tokens (lane % 8) + 8 (lane / 16), k half
    // lane / 8 % 2
    const int arow = (lane & 7) + 8 * ((lane >> 3) & 1), akh = lane >> 4;
    const int brow = wn * NT * 8 + (lane & 7) + 8 * (lane >> 4), bkh = (lane >> 3) & 1;
    // Q4_K prep of a stage (tile tl, K offset k0, x rows from xrow[xb] when gathered): global loads early (pl), the
    // decode and table stores one stage of math later (ps); one row header and one token pair entry per thread
    static_assert(!Q4 || (BM <= 256 && NB * BN / 2 <= 256), "Q4_K prep: an entry per thread");
    struct PrepLd { uint4 h; float d0, d1; float2 s0, s1; int k0; };
    auto pl = [&](const Tile &tl, int k0, int xb) {
        PrepLd v = {};
        v.k0 = k0;
        if (tid < BM) {
            int r = SW ? (tid < BM / 2 ? tl.r0 / 2 + tid : W.rows / 2 + tl.r0 / 2 + tid - BM / 2) : tl.r0 + tid;
            r = min(r, W.rows - 1);
            v.h = *(const uint4 *)(W.w + ((int64_t)tl.expert * W.rows + r) * (K / 256 * 144) + (k0 / 256) * 144);
        }
        if (tid < NB * BN / 2) {
            const int b = tid / (BN / 2), tk = 2 * (tid % (BN / 2));
            if (tk < tl.n) {
                const int64_t x0 = GX ? xrow[xb][tk] : tl.start + tk;
                v.d0 = xq.d[x0 * (K / 32) + k0 / 32 + b];
                v.s0 = *(const float2 *)(xq.s + x0 * (K / 16) + k0 / 16 + 2 * b);
            }
            if (tk + 1 < tl.n) {
                const int64_t x1 = GX ? xrow[xb][tk + 1] : tl.start + tk + 1;
                v.d1 = xq.d[x1 * (K / 32) + k0 / 32 + b];
                v.s1 = *(const float2 *)(xq.s + x1 * (K / 16) + k0 / 16 + 2 * b);
            }
        }
        return v;
    };
    auto ps = [&](const PrepLd &v, int pb) {
        if (tid < BM) {   // d, dmin | 12 scale bytes: the 6-bit scales and mins of the stage's blocks
            const uint4 h = v.h;
            const bool lo = (v.k0 % 256) / 32 < 4;
            const uint32_t sc = lo ? h.y & 0x3F3F3F3F : (h.w & 0x0F0F0F0F) | ((h.y >> 2) & 0x30303030);
            const uint32_t mn = lo ? h.z & 0x3F3F3F3F : ((h.w >> 4) & 0x0F0F0F0F) | ((h.z >> 2) & 0x30303030);
            const float d = __half2float(__ushort_as_half((unsigned short)h.x)), dm = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
#pragma unroll
            for (int b = 0; b < NB; b++) {
                const int sh = 8 * ((v.k0 % 128) / 32 + b);
                const float dw = d * (float)((sc >> sh) & 63);
                ptw[pb][tid * NB + b] = make_float4(dw, dw * -PG_MAGIC_F, -dm * (float)((mn >> sh) & 63), 0.f);
            }
        }
        if (tid < NB * BN / 2) ptx[pb][tid] = make_float4(v.d0, v.d1, v.s0.x + v.s0.y, v.s1.x + v.s1.y);
    };
    int q = 0, m = 0;   // consumer stage count, tile count
    if (Q4 && blockIdx.x < ntile) {   // the first stage's tables
        const Tile t0 = tile(blockIdx.x);
        if (GX && tid < BN) xrow[0][tid] = tid < t0.n ? xmap[t0.start + tid] : 0;
        __syncthreads();
        ps(pl(t0, t0.kz0 * KS, 0), 0);
        __syncthreads();
    }
    for (int ti = blockIdx.x; ti < ntile; ti += gridDim.x, m++) {
        const Tile ct = tile(ti);
        const int n = ct.n;
        const bool more = ti + (int)gridDim.x < ntile;
        Tile nx = ct;
        if (Q4 && more) nx = tile(ti + gridDim.x);
        int xpre = 0;   // the next tile's x row of this thread (gathered), stored after the first stage
        if (Q4 && GX && more && tid < nx.n) xpre = xmap[nx.start + tid];
        int yrow[GR ? NT * 2 : 1];   // grouped: the output rows of this thread's tokens, loaded early (used after the K loop)
#pragma unroll
        for (int j = 0; j < (GR ? NT * 2 : 0); j++) {
            const int tk = (wn * NT + j / 2) * 8 + 2 * t + (j & 1);
            yrow[j] = tk >= n ? 0 : ymap ? ymap[ct.start + tk] : ct.start + tk;
        }
        float acc[MT][NT][4];
#pragma unroll
        for (int a = 0; a < MT; a++)
#pragma unroll
            for (int b = 0; b < NT; b++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
        int iacc[RQ ? MT : 1][RQ ? NT : 1][4] = {};   // row-scaled: the int32 dots over the tile's K
        for (int ks = 0; ks < nks; ks++, q++) {
            if (q) __syncthreads();   // every warp is done with stage q - 1: its slot takes stage q + NS - 1
            produce();
            PrepLd nv = {};
            if (Q4) {   // the next stage's tables: loads now, stores after this stage's math
                if (ks + 1 < nks) nv = pl(ct, (ct.kz0 + ks + 1) * KS, m & 1);
                else if (more) nv = pl(nx, nx.kz0 * KS, (m + 1) & 1);
            }
            const uint8_t *st = sm + (q % NS) * L::SIZE;
            pg_wait(&full[q % NS], (q / NS) & 1);
            const int k0 = (ct.kz0 + ks) * KS;
            const float *xd = (const float *)(st + L::XD) + k0 / 32 % 4;
            const float4 *pw = ptw[Q4 ? q & 1 : 0], *px = ptx[Q4 ? q & 1 : 0];
            uint32_t raw[MT][4];   // Q4_K: the qs words of a block pair (low nibbles: block 2j, high: block 2j + 1)
#pragma unroll
            for (int b = 0; b < NB; b++) {
                uint32_t af[MT][4];
                float dw[MT][2], nm[MT][2], mw[MT][2];   // rows g, g + 8: weight scale, -PG_MAGIC_F * scale, -min
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const int ra = srow(mt) + arow, rl = srow(mt) + g;
                    if (RQ) pg_ldsm4(af[mt], st + L::W + pg_swz<KS>(ra, 2 * b + akh));
                    else if (TYPE == QT_Q8_0) {
                        pg_ldsm4(af[mt], st + L::W + pg_swz<KS>(ra, 2 * b + akh));
                        dw[mt][0] = __half2float(((const __half *)(st + L::WS))[rl * 8 + k0 / 32 % 8 + b]);
                        dw[mt][1] = __half2float(((const __half *)(st + L::WS))[(rl + 8) * 8 + k0 / 32 % 8 + b]);
                        nm[mt][0] = dw[mt][0] * -PG_MAGIC_F; nm[mt][1] = dw[mt][1] * -PG_MAGIC_F;
                    } else {
                        if (!(b & 1)) pg_ldsm4(raw[mt], st + L::W + pg_swz<KS / 2>(ra, 2 * (b >> 1) + akh));
#pragma unroll
                        for (int i = 0; i < 4; i++) af[mt][i] = (raw[mt][i] >> (4 * (b & 1))) & 0x0F0F0F0F;
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const float4 p = pw[(rl + 8 * h) * NB + b];
                            dw[mt][h] = p.x; nm[mt][h] = p.y; mw[mt][h] = p.z;
                        }
                    }
                }
#pragma unroll
                for (int np = 0; np < NT / 2; np++) {
                    if (GR && (wn * NT + 2 * np) * 8 >= n) continue;   // a grouped tile's empty token columns (warp-uniform)
                    uint32_t bf[4];
                    pg_ldsm4(bf, st + L::X + pg_swz<KS>(brow + 16 * np, 2 * b + bkh));
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = (wn * NT + 2 * np + h) * 8 + 2 * t;
                        if (RQ) {
#pragma unroll
                            for (int mt = 0; mt < MT; mt++) pg_mma_acc(iacc[mt][2 * np + h], af[mt], bf[2 * h], bf[2 * h + 1]);
                            continue;
                        }
                        float dx0, dx1, sx0 = 0.f, sx1 = 0.f;
                        if (TYPE == QT_Q4_K) {
                            const float4 p = px[b * (BN / 2) + (wn * NT + 2 * np + h) * 4 + t];
                            dx0 = p.x; dx1 = p.y; sx0 = p.z; sx1 = p.w;
                        } else {
                            dx0 = xd[tk * 4 + b]; dx1 = xd[tk * 4 + 4 + b];
                        }
#pragma unroll
                        for (int mt = 0; mt < MT; mt++) {
                            int c[4];
                            pg_mma(c, af[mt], bf[2 * h], bf[2 * h + 1]);
                            float *a = acc[mt][2 * np + h];
                            a[0] = fmaf(fmaf(__int_as_float(c[0]), dw[mt][0], nm[mt][0]), dx0, a[0]);
                            a[1] = fmaf(fmaf(__int_as_float(c[1]), dw[mt][0], nm[mt][0]), dx1, a[1]);
                            a[2] = fmaf(fmaf(__int_as_float(c[2]), dw[mt][1], nm[mt][1]), dx0, a[2]);
                            a[3] = fmaf(fmaf(__int_as_float(c[3]), dw[mt][1], nm[mt][1]), dx1, a[3]);
                            if (TYPE == QT_Q4_K) {
                                a[0] = fmaf(mw[mt][0], sx0, a[0]);
                                a[1] = fmaf(mw[mt][0], sx1, a[1]);
                                a[2] = fmaf(mw[mt][1], sx0, a[2]);
                                a[3] = fmaf(mw[mt][1], sx1, a[3]);
                            }
                        }
                    }
                }
            }
            if (Q4) {
                ps(nv, (q + 1) & 1);
                if (GX && ks == 0 && tid < BN) xrow[(m + 1) & 1][tid] = xpre;   // read from the next tile's prep on (nks >= 2)
            }
        }
        if (RQ) {   // the dots times the weight row's and the token's scales
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int sr = srow(mt) + g + 8 * hh;
                    int r = SW ? (sr < BM / 2 ? ct.r0 / 2 + sr : W.rows / 2 + ct.r0 / 2 + sr - BM / 2) : ct.r0 + sr;
                    r = min(r, W.rows - 1);
                    const float sw = __half2float(((const __half *)W.s)[(int64_t)r * (K / 32)]);
#pragma unroll
                    for (int nt = 0; nt < NT; nt++)
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            const int tk = (wn * NT + nt) * 8 + 2 * t + j;
                            const float sx = tk < n ? xq.d[(int64_t)(ct.start + tk) * (K / 32)] : 0.f;
                            acc[mt][nt][2 * hh + j] = (float)iacc[mt][nt][2 * hh + j] * (sw * sx);
                        }
                }
        }
        if (SW) {
            const int hc = W.rows / 2, c0 = ct.r0 / 2 + wm * 16;   // output columns; this warp's first
            float h[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
#pragma unroll
                    for (int i = j; i < 4; i += 2) h[nt][i] = pf_silu(acc[0][nt][i]) * acc[1][nt][i];
                    float m = fmaxf(fabsf(h[nt][j]), fabsf(h[nt][j + 2]));
                    for (int o = 4; o < WARP; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
                    if (g == 0) hmax[w][(wn * NT + nt) * 8 + 2 * t + j] = m;
                }
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int tk = (wn * NT + nt) * 8 + 2 * t + j;
                    const float d = fmaxf(hmax[w][tk], hmax[w ^ 1][tk]) / 127.f;   // warps wm, wm ^ 1: one 32-column block
                    const int64_t hr = hrow0 + ct.start + tk;
                    int sum = 0;
#pragma unroll
                    for (int i = j; i < 4; i += 2) {
                        const int x = d > 0.f ? __float2int_rn(h[nt][i] / d) : 0;
                        if (tk < n) hq.q[hr * hc + c0 + g + (i >> 1) * 8] = (int8_t)x;
                        sum += x;
                    }
                    for (int o = 4; o < WARP; o <<= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
                    if (g == 0 && tk < n) {
                        hq.s[hr * (hc / 16) + c0 / 16] = d * (float)sum;
                        if (!(wm & 1)) hq.d[hr * (hc / 32) + c0 / 32] = d;
                    }
                }
        } else {
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int r = ct.r0 + (wm * MT + mt) * 16 + g + (i >> 1) * 8, tk = (wn * NT + nt) * 8 + 2 * t + (i & 1);
                        if (r >= W.rows || tk >= n) continue;
                        int64_t yr = GR ? yrow[nt * 2 + (i & 1)] : ct.start + tk;
                        const int64_t o = (ct.z * (int64_t)T + yr) * ldy + r;
                        if (OUT == PG_F16) ((__half *)y)[o] = __float2half_rn(acc[mt][nt][i]);
                        else if (OUT == PG_BF16) ((__nv_bfloat16 *)y)[o] = __float2bfloat16_rn(acc[mt][nt][i]);
                        else ((float *)y)[o] = acc[mt][nt][i];
                    }
        }
    }
}
// TMA descriptors (2-D, rows of `row_bytes`), built once per (address, shape, box)
#define PG_MAPS 4096
#define PG_HASH 16384
typedef CUresult (*PgEncode)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *,
                             const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static struct PgTab {
    PgEncode enc;
    struct Ent { const void *base; int64_t cols, rows, row_bytes; int box0, box1; } *tab;
    int *hash;   // open addressing over PG_HASH slots: entry + 1, 0 empty
    CUtensorMap *dev, *host;   // the descriptors in global memory (a kernel parameter's address would cost a stack frame),
                               // copied from pinned host memory before pg_map returns
    cudaStream_t cst;          // the copies' stream
    int n;
} pg_tab;
// the descriptor table (at load: its allocations would stall the first prompt)
extern "C" void k_pf_gemm_init(void) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void **)&pg_tab.enc, 12000, cudaEnableDefault, &q);
    pg_tab.tab = (PgTab::Ent *)calloc(PG_MAPS, sizeof(PgTab::Ent));
    pg_tab.hash = (int *)calloc(PG_HASH, sizeof(int));
    cudaMalloc((void **)&pg_tab.dev, PG_MAPS * sizeof(CUtensorMap));
    cudaMallocHost((void **)&pg_tab.host, PG_MAPS * sizeof(CUtensorMap));
    cudaStreamCreateWithFlags(&pg_tab.cst, cudaStreamNonBlocking);
}
static const CUtensorMap *pg_map(const void *base, int esize, int64_t cols, int64_t rows, int64_t row_bytes, int box0, int box1,
                                  cudaStream_t st) {
    PgTab &pt = pg_tab;
    PgTab::Ent *tab = pt.tab;
    CUtensorMap *dev = pt.dev, *host = pt.host;
    int &ntab = pt.n;
    uint64_t hv = (uint64_t)(uintptr_t)base * 0x9E3779B97F4A7C15ull ^ (uint64_t)(rows * 131 + cols) * 0xC2B2AE3D27D4EB4Full ^
                  (uint64_t)(box0 * 4099 + box1 * 7 + row_bytes);
    int slot = (int)(hv >> 50) & (PG_HASH - 1);
    for (; pt.hash[slot]; slot = (slot + 1) & (PG_HASH - 1)) {
        const PgTab::Ent &e = tab[pt.hash[slot] - 1];
        if (e.base == base && e.cols == cols && e.rows == rows && e.row_bytes == row_bytes && e.box0 == box0 && e.box1 == box1)
            return dev + pt.hash[slot] - 1;
    }
    if (ntab == PG_MAPS) { fprintf(stderr, "prefill gemm: more than %d tensor maps\n", PG_MAPS); exit(1); }
    CUtensorMap &m = host[ntab];
    cuuint64_t dim[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, str[1] = {(cuuint64_t)row_bytes};
    cuuint32_t box[2] = {(cuuint32_t)box0, (cuuint32_t)box1}, es[2] = {1, 1};
    const int rb = box0 * esize;
    CUresult r = pt.enc(&m, esize == 1 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : esize == 2 ? CU_TENSOR_MAP_DATA_TYPE_UINT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                     2, (void *)base, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     rb == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : rb == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "prefill gemm: tensor map %d\n", (int)r); exit(1); }
    // once per descriptor, complete before any kernel uses it: a copy ordered on the calling stream only would race
    // with another prefill lane's launch that finds the descriptor in the table
    cudaMemcpyAsync(dev + ntab, &m, sizeof m, cudaMemcpyHostToDevice, pt.cst);
    cudaStreamSynchronize(pt.cst);
    tab[ntab] = PgTab::Ent{base, cols, rows, row_bytes, box0, box1};
    pt.hash[slot] = ntab + 1;
    return dev + ntab++;
}
// room for n more descriptors: a full table (the activation maps are per chunk length, so new prompt lengths keep adding
// some) starts over once no launched kernel reads it. Called before a product takes its maps.
static void pg_room(int n) {
    if (pg_tab.n + n <= PG_MAPS) return;
    cudaDeviceSynchronize();
    memset(pg_tab.hash, 0, PG_HASH * sizeof(int));
    pg_tab.n = 0;
}
// the weight descriptors of a product (boxes of KS columns x wbox rows)
static void pg_wmaps(int type, const QW &W, int E, int KS, int wbox, PgMaps &mp, cudaStream_t st) {
    const int K = W.cols;
    if (type != QT_Q4_K) {
        mp.w = pg_map(W.w, 1, K, (int64_t)E * W.rows, K, KS, wbox, st);
        if (type == QT_Q8_0) mp.ws = pg_map(W.s, 2, K / 32, (int64_t)E * W.rows, K / 32 * 2, 8, wbox, st);
    } else mp.w = pg_map(W.w, 1, K / 256 * 144, (int64_t)E * W.rows, K / 256 * 144, KS / 2, wbox, st);
}
template <int TYPE, int BM, int BN, int KS, int NS, int WR, bool GR, bool GX, bool SW, int OUT = PG_F32>
static void pf_gemm(const QW &W, int T, int xrows, const PfTile *tiles, const int *ntiles, int max_tiles, const int *xmap, const int *ymap,
                    QX xq, void *y, int64_t ldy, cudaStream_t st, int nz, QX hq, int64_t hrow0) {
    using L = PgLay<TYPE, BM, BN, KS>;
    constexpr int smem = NS * L::SIZE + 1024, WBOX = SW ? BM / 2 : BM;
    static int init;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(pf_gemm_k<TYPE, BM, BN, KS, NS, WR, GR, GX, SW, OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    const int K = W.cols;
    PgMaps mp;
    memset(&mp, 0, sizeof mp);
    pg_room(4);
    pg_wmaps(TYPE, W, GR ? 256 : 1, KS, WBOX, mp, st);
    if (!GX) {
        mp.x = pg_map(xq.q, 1, K, xrows, K, KS, BN, st);
        if (TYPE == QT_Q8_0) mp.xd = pg_map(xq.d, 4, K / 32, xrows, K / 32 * 4, 4, BN, st);
    }
    const int nsm = k_nsm();
    const int ntile = (W.rows + BM - 1) / BM * (GR ? max_tiles : (T + BN - 1) / BN) * nz;
    const int grid = ntile < nsm ? ntile : nsm;
    pf_gemm_k<TYPE, BM, BN, KS, NS, WR, GR, GX, SW, OUT><<<grid, 256, smem, st>>>(mp, W, tiles, ntiles, xmap, ymap, xq, T, y, ldy, nz, hq, hrow0);
}
#define PG_BNE 64  // tokens of a grouped (MoE) tile: an expert's last tile is half empty on average
#define PG_DENSE 128, 128, 128, 2, 4             // BM, BN, KS, NS, WR
#define PG_GROUPED 256, PG_BNE, 128, 2, 8
#define PG_SPLIT 64, 256, 128, 2, 2   // hc down: 260 rows in 5 row blocks of 64
// whether k_pf_gemm takes W (then its input is only the int8 copy)
extern "C" int k_pf_gemm_ok(QW W) { return (W.type == QT_Q8_0 || W.type == QT_Q4_K) && W.cols % 256 == 0; }
// Row scales. k_pf_rowq_w: a Q8_0 matrix in place to one scale a row (the largest block scale; codes rounded to it),
// for the whole-K int32 GEMM (the decode GEMVs read it as before). pf_rowq_x_k: an int8 copy (QX) in place likewise,
// one block per row (d of every block = the row's, sums per 16 recomputed).
__global__ void pf_rowq_w_k(int8_t *q, __half *sc, int K) {
    const int64_t r = blockIdx.x;
    __half *s = sc + r * (K / 32);
    float D = 0.f;
    for (int b = 0; b < K / 32; b++) D = fmaxf(D, __half2float(s[b]));
    __syncthreads();
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float d = __half2float(s[i / 32]);
        q[r * K + i] = D > 0.f ? (int8_t)__float2int_rn(q[r * K + i] * d / D) : 0;
    }
    __syncthreads();
    for (int b = threadIdx.x; b < K / 32; b += blockDim.x) s[b] = __float2half(D);
}
extern "C" void k_pf_rowq_w(QW *W, cudaStream_t st) {
    if (!W->w || W->type != QT_Q8_0 || W->rowq) return;
    pf_rowq_w_k<<<W->rows, 256, 0, st>>>((int8_t *)W->w, (__half *)W->s, W->cols);
    W->rowq = 1;
}
__device__ float pf_block_max(float v) {   // 256 threads; every thread gets the result
    __shared__ float tmp[8];
    v = pf_warp_max(v);
    if (threadIdx.x % WARP == 0) tmp[threadIdx.x / WARP] = v;
    __syncthreads();
    v = tmp[0];
    for (int i = 1; i < 8; i++) v = fmaxf(v, tmp[i]);
    return v;
}
__global__ void __launch_bounds__(256) pf_rowq_x_k(QX x, int K) {
    const int64_t r = blockIdx.x;
    float D = 0.f;
    for (int b = threadIdx.x; b < K / 32; b += 256) D = fmaxf(D, x.d[r * (K / 32) + b]);
    D = pf_block_max(D);
    for (int c = threadIdx.x; c < K / 16; c += 256) {   // 16 codes a thread
        const float d = x.d[r * (K / 32) + c / 2];
        int4 v = *(int4 *)(x.q + r * K + 16 * c);
        int8_t *e = (int8_t *)&v;
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int y = D > 0.f ? __float2int_rn(e[j] * d / D) : 0;
            e[j] = (int8_t)y;
            sum += y;
        }
        *(int4 *)(x.q + r * K + 16 * c) = v;
        x.s[r * (K / 16) + c] = D * (float)sum;
    }
    __syncthreads();   // every thread has read its blocks' d
    for (int b = threadIdx.x; b < K / 32; b += 256) x.d[r * (K / 32) + b] = D;
}
template <bool SW>
static int pf_gemm_any(QW W, int T, const PfTile *tiles, const int *ntiles, int max_tiles, const int *xmap, const int *ymap, QX xq,
                       float *y, int64_t ldy, cudaStream_t st, QX hq, int64_t hrow0) {
    if (!k_pf_gemm_ok(W) || (SW && W.rows % 256)) return 0;
    const int xr = tiles ? T * 8 : T;
#define PG_ARGS W, T, xr, tiles, ntiles, max_tiles, xmap, ymap, xq, y, ldy, st, 1, hq, hrow0
    if (W.rowq && !tiles) {   // x to row scales too (in place, a no-op when it has them), then the int32 GEMM
        pf_rowq_x_k<<<T, 256, 0, st>>>(xq, W.cols);
        pf_gemm<PG_Q8R, PG_DENSE, false, false, SW>(PG_ARGS);
    } else if (W.type == QT_Q8_0) {
        if (!tiles) pf_gemm<QT_Q8_0, PG_DENSE, false, false, SW>(PG_ARGS);
        else if (xmap) pf_gemm<QT_Q8_0, PG_GROUPED, true, true, SW>(PG_ARGS);
        else pf_gemm<QT_Q8_0, PG_GROUPED, true, false, SW>(PG_ARGS);
    } else {
        if (!tiles) pf_gemm<QT_Q4_K, PG_DENSE, false, false, SW>(PG_ARGS);
        else if (xmap) pf_gemm<QT_Q4_K, PG_GROUPED, true, true, SW>(PG_ARGS);
        else pf_gemm<QT_Q4_K, PG_GROUPED, true, false, SW>(PG_ARGS);
    }
#undef PG_ARGS
    return 1;
}
// dense (tiles NULL: T rows) or grouped (tiles of PG_BNE rows: *ntiles of max_tiles in use; xmap NULL: the pair rows
// are the x rows, in tile order); 0: unsupported type
extern "C" int k_pf_gemm(QW W, int T, const PfTile *tiles, const int *ntiles, int max_tiles, const int *xmap, const int *ymap, QX xq,
                         float *y, int64_t ldy, cudaStream_t st) {
    QX none = {0};
    return pf_gemm_any<false>(W, T, tiles, ntiles, max_tiles, xmap, ymap, xq, y, ldy, st, none, 0);
}
// a gate/up pair W = [gate | up] (rows % 256 == 0): silu(gate) * up of every row quantized into hq rows hrow0 + token
// row (dense: the token; grouped: the pair in tile order), as k_quant_x(XM_SWIGLU) on the product would
extern "C" int k_pf_gemm_swiglu(QW W, int T, const PfTile *tiles, const int *ntiles, int max_tiles, const int *xmap, QX xq, QX hq,
                                int64_t hrow0, cudaStream_t st) {
    return pf_gemm_any<true>(W, T, tiles, ntiles, max_tiles, xmap, NULL, xq, NULL, 0, st, hq, hrow0);
}
// dense, y in fp16 (rows of ldy halves); 0: unsupported type
extern "C" int k_pf_gemm_h(QW W, int T, QX xq, void *y, int64_t ldy, cudaStream_t st) {
    if (!k_pf_gemm_ok(W)) return 0;
    QX none = {0};
#define PG_ARGS W, T, T, NULL, NULL, 0, NULL, NULL, xq, y, ldy, st, 1, none, 0
    if (W.rowq) {
        pf_rowq_x_k<<<T, 256, 0, st>>>(xq, W.cols);
        pf_gemm<PG_Q8R, PG_DENSE, false, false, false, PG_F16>(PG_ARGS);
    } else if (W.type == QT_Q8_0) pf_gemm<QT_Q8_0, PG_DENSE, false, false, false, PG_F16>(PG_ARGS);
    else pf_gemm<QT_Q4_K, PG_DENSE, false, false, false, PG_F16>(PG_ARGS);
#undef PG_ARGS
    return 1;
}
// y (fp16, ldy) = x (fp32, ldx), rows x cols
__global__ void pf_f2h_k(const float *x, int64_t ldx, __half *y, int64_t ldy, int cols) {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) y[blockIdx.x * ldy + c] = __float2half_rn(x[blockIdx.x * ldx + c]);
}
extern "C" void k_pf_f2h(const float *x, int64_t ldx, void *y, int64_t ldy, int rows, int cols, cudaStream_t st) {
    pf_f2h_k<<<rows, 256, 0, st>>>(x, ldx, (__half *)y, ldy, cols);
}
// the MoE down product: grouped (x rows in tile order), y row ymap[pair] in bf16 (the combine's input, k_pf_hc_norm)
extern "C" int k_pf_moe_down(QW W, int T, const PfTile *tiles, const int *ntiles, int max_tiles, const int *ymap, QX xq, void *ye,
                             cudaStream_t st) {
    if (!k_pf_gemm_ok(W)) return 0;
    QX none = {0};
#define PG_ARGS W, T, T * 8, tiles, ntiles, max_tiles, NULL, ymap, xq, ye, W.rows, st, 1, none, 0
    if (W.type == QT_Q8_0) pf_gemm<QT_Q8_0, PG_GROUPED, true, false, false, PG_BF16>(PG_ARGS);
    else pf_gemm<QT_Q4_K, PG_GROUPED, true, false, false, PG_BF16>(PG_ARGS);
#undef PG_ARGS
    return 1;
}
// y (fp32) = x (bf16), n values
__global__ void pf_bf2f_k(const __nv_bfloat16 *x, float *y, int64_t n) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}
extern "C" void k_pf_bf2f(const void *x, float *y, int64_t n, cudaStream_t st) {
    pf_bf2f_k<<<(unsigned)((n + 255) / 256), 256, 0, st>>>((const __nv_bfloat16 *)x, y, n);
}
// the weight descriptors of W's products ahead of the first prompt (each costs a copy to the device): grouped (the
// MoE), sw (a gate/up pair), nz > 1 (split K)
static constexpr int pg_bm(int bm, int, int, int, int) { return bm; }
extern "C" void k_pf_gemm_prep(QW W, int grouped, int sw, int nz, cudaStream_t st) {
    if (!W.w || !k_pf_gemm_ok(W)) return;
    PgMaps mp;
    const int bm = grouped ? pg_bm(PG_GROUPED) : nz > 1 ? pg_bm(PG_SPLIT) : pg_bm(PG_DENSE);
    pg_wmaps(W.type == QT_Q8_0 && W.rowq ? PG_Q8R : W.type, W, grouped ? 256 : 1, 128, sw ? bm / 2 : bm, mp, st);
}
extern "C" int k_pf_tile_rows(void) { return PG_BNE; }
// a short, long Q8_0 matrix (hc down: 260 x 8192) with K split in nz parts: partial products into ws [nz][T][ldy],
// summed in order into y
__global__ void pf_sum_k(const float *ws, int nz, int64_t n, float *y) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = ws[i];
    for (int z = 1; z < nz; z++) a += ws[z * n + i];
    y[i] = a;
}
extern "C" void k_pf_gemm_splitk(QW W, int T, QX xq, float *ws, int nz, float *y, int64_t ldy, cudaStream_t st) {
    QX none = {0};
    pf_gemm<QT_Q8_0, PG_SPLIT, false, false, false>(W, T, T, NULL, NULL, 0, NULL, NULL, xq, ws, ldy, st, nz, none, 0);
    int64_t n = (int64_t)T * ldy;
    pf_sum_k<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(ws, nz, n, y);
}

// ---------------------------------------------------------------------------------------------------------------
// MoE grouping for a chunk. pf_top8_k: per token (one warp) the 8 largest router logits (ties -> lower index) and
// their softmax weights, as route_body; it counts the pairs per expert. pf_group_k (one block): offsets of the experts'
// pair runs and the GEMM tiles over them (PG_BNE pairs at most). pf_scatter_k: pair (t, k) into its expert's run:
// xmap = token t (the gate/up input row), ymap = t * 8 + k (its gate/up output row = down input and output row).
// ---------------------------------------------------------------------------------------------------------------
__global__ void pf_top8_k(const float *logits, int T, int *eid, float *wts, int *cnt) {
    int tk = blockIdx.x * 8 + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    if (tk >= T) return;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = logits[(int64_t)tk * 257 + lane + 32 * i];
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
        wts[(int64_t)tk * 8 + lane] = __expf(x - lw[0]) / z;
        eid[(int64_t)tk * 8 + lane] = id;
        atomicAdd(&cnt[id], 1);
    }
}
__global__ void pf_group_k(int *cnt, int *off, int *fill, PfTile *tiles, int *ntiles) {
    __shared__ int sc[256], stl[256];
    int e = threadIdx.x, c = cnt[e], nt = (c + PG_BNE - 1) / PG_BNE;
    sc[e] = c; stl[e] = nt;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {   // inclusive scans
        int a = e >= o ? sc[e - o] : 0, b = e >= o ? stl[e - o] : 0;
        __syncthreads();
        sc[e] += a; stl[e] += b;
        __syncthreads();
    }
    int o0 = sc[e] - c, t0 = stl[e] - nt;
    off[e] = o0;
    for (int j = 0; j < nt; j++) tiles[t0 + j] = PfTile{e, o0 + j * PG_BNE, min(PG_BNE, c - j * PG_BNE)};
    if (e == 255) *ntiles = stl[255];
    cnt[e] = 0;
    fill[e] = 0;
}
__global__ void pf_scatter_k(const int *eid, int n, const int *off, int *fill, int *xmap, int *ymap) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    int e = eid[p], s = off[e] + atomicAdd(&fill[e], 1);
    xmap[s] = p / 8;
    ymap[s] = p;
}
extern "C" void k_pf_route(const float *logits, int T, int *eid, float *wts, int *cnt, int *off, int *fill, PfTile *tiles, int *ntiles,
                           int *xmap, int *ymap, cudaStream_t st) {
    pf_top8_k<<<(T + 7) / 8, 256, 0, st>>>(logits, T, eid, wts, cnt);
    pf_group_k<<<1, 256, 0, st>>>(cnt, off, fill, tiles, ntiles);
    pf_scatter_k<<<(T * 8 + 255) / 256, 256, 0, st>>>(eid, T * 8, off, fill, xmap, ymap);
}

// ---------------------------------------------------------------------------------------------------------------
// Gated DeltaNet over a chunk (layouts as in dn_window_k: qkvz rows (fp16) of DN_LD = [q 2048 | k 2048 | v 4096 | z 4096 |
// beta 32 | alpha 32], value head h reads key head h % 16). The delta rule runs in blocks of PDN_C tokens in the WY
// form (fla's chunk_gated_delta_rule). With g the log decays, G_t their sum over the block up to token t, and S0 the
// state ([key][value]) at the block's start:
//   T = (I + L)^-1 diag(beta), L_ts = beta_t exp(G_t - G_s) k_t.k_s (s < t);  W = T diag(exp G) K, U = T V
//   Delta = U - W S0 (the block's delta-rule updates)
//   o_t = exp(G_t) q_t S0 + sum_{s <= t} exp(G_t - G_s) (q_t.k_s) Delta_s
//   S = exp(G_C) S0 + K^T diag(exp(G_C - G)) Delta
// Tensor cores (m16n8k16) take fp16 operands (q, k, v, T, W, S0, Delta) with fp32 accumulation; the state stays in
// fp32 across the blocks, T comes from fp32 sums. Two launches: wy (per head and block: conv, norms, gates, then T,
// W, the decayed q.k products M; independent of the state) and rec (per head and 32 value columns: the blocks in
// order, U = T V, then the gated norm). Tokens past T in the last block act as identity updates (k = v = 0,
// beta = g = 0).
// ---------------------------------------------------------------------------------------------------------------
#define PDN_D 128
#define PDN_HV 32
#define PDN_HK 16
#define PDN_C 64       // tokens of a delta-rule block
#define PDN_DV 32      // value columns of a recurrence block
#define PDN_QKV 8192   // fp16 values of a token's q | k | v row
// fp16 tiles in shared memory: rows of 128, 64 or 32 values, 16-byte chunk c of row r stored at c ^ (r & 7) (128, 64)
// or c ^ ((r / 2) & 3) (32): the 8 rows an ldmatrix reads fall on distinct banks
__device__ __forceinline__ int pdn_sw128(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 3); }
__device__ __forceinline__ int pdn_sw64(int r, int c) { return r * 64 + ((c ^ (r & 7)) << 3); }
__device__ __forceinline__ int pdn_sw32(int r, int c) { return r * 32 + ((c ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ void pdn_ldsm(uint32_t *a, const __half *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(pf_s32(p)));
}
__device__ __forceinline__ void pdn_ldsm_t(uint32_t *a, const __half *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(pf_s32(p)));
}
__device__ __forceinline__ void pdn_mma(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ __half2 pdn_h2(float lo, float hi) { return __floats2half2_rn(lo, hi); }
// ldmatrix lane addresses (lane l) of a 16 x 16 tile at (r0, chunk c0): the A operand from row-major storage, the A
// operand from its transpose ([k][m]), and two n-tiles of the B operand from [k][n] storage
__device__ __forceinline__ int pdn_ar(int l) { return l & 15; }
__device__ __forceinline__ int pdn_ac(int l) { return l >> 4; }
__device__ __forceinline__ int pdn_atr(int l) { return (l & 7) + ((l >> 4) << 3); }
__device__ __forceinline__ int pdn_atc(int l) { return (l >> 3) & 1; }
__device__ __forceinline__ int pdn_br(int l) { return (l & 7) + (((l >> 3) & 1) << 3); }
__device__ __forceinline__ int pdn_bc(int l) { return l >> 4; }

// pf_dn_wy_k, block (value head h, delta-rule block b), 256 threads. The conv, norms and gates of the block's tokens
// (rows of the chunk before 0 come from the conv history): q, k, v to qkv in fp16 for rec (q, k written by the key
// head's first value head; the second one, next in the grid, reads the same rows from L2). K K^T and Q K^T on tensor
// cores give L and M (warp w: K for w < 4, Q else; 16 x 16 tiles on or below the diagonal, spread over the 4 warps);
// X = (I + L)^-1 in fp32 by 16 x 16 blocks: the diagonal blocks by forward substitution (warp i, a column per lane),
// then X_ij = -X_ii sum_{j <= k < i} L_ik X_kj by block diagonals, the columns spread over the warps; T and W
// (negated) on tensor cores (warp w: columns 16 w ..). Outputs in wm (fp16): W [token][head][128], then M and T
// [block][head][64][64]; gb [token][head] = (exp G_t, exp(G_C - G_t)). The fp32 matrices (L, X) keep element (r, c)
// at r * 64 + (c ^ (r & 31)).
struct PdnWySmem {
    __half k[PDN_C * PDN_D];
    __half q[PDN_C * PDN_D];      // then X (fp32)
    float L[PDN_C * PDN_C];       // then T diag(exp G) (fp16, 64-value rows) with T = X diag(beta)
    float G[PDN_C], beta[PDN_C];
};
__device__ __forceinline__ int pdn_fx(int r, int c) { return r * PDN_C + (c ^ (r & 31)); }
// causal conv (kernel 4) + SiLU of channel ch for the 32 tokens t0 .. of the chunk (rows before 0: the history);
// zero past T
__device__ __forceinline__ void pdn_conv32(const __half *qkvz, const float *hist, const float *conv_w, int ch, int t0, int T, float *y) {
    auto in = [&](int t) { return t < 0 ? hist[(3 + t) * 8192 + ch] : t < T ? __half2float(qkvz[(int64_t)t * DN_LD + ch]) : 0.f; };
    const float4 cw = *(const float4 *)&conv_w[ch * 4];
    float x0 = in(t0 - 3), x1 = in(t0 - 2), x2 = in(t0 - 1);
#pragma unroll
    for (int r = 0; r < 32; r++) {
        float x3 = in(t0 + r), a = 0.f;
        a += cw.x * x0;
        a += cw.y * x1;
        a += cw.z * x2;
        a += cw.w * x3;
        y[r] = t0 + r < T ? pf_silu(a) : 0.f;
        x0 = x1; x1 = x2; x2 = x3;
    }
}
__global__ void __launch_bounds__(256, 2) pf_dn_wy_k(const __half *qkvz, const float *hist, const float *conv_w, const float *A,
                                                     const float *dt_bias, __half *qkv, float *gb, __half *wm, int T) {
    extern __shared__ __align__(16) unsigned char pdn_smem[];
    PdnWySmem &s = *(PdnWySmem *)pdn_smem;
    float *X = (float *)s.q, *part = s.L, *nf = s.L + 4 * PDN_C;   // part: [warp % 4][token]; nf: q / k norm factors
    __half *tg = (__half *)s.L;
    const int h = blockIdx.x, b = blockIdx.y, kh = h % PDN_HK, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3, t0 = b * PDN_C, nb = (T + PDN_C - 1) / PDN_C;
    float gs = 0.f;
    if (tid < PDN_C) {   // gates: g = A * softplus(alpha + dt_bias), beta = sigmoid; zero past T
        int t = t0 + tid;
        float gv = 0.f, bv = 0.f;
        if (t < T) {
            const __half *ba = qkvz + (int64_t)t * DN_LD + 12288;
            float a = __half2float(ba[PDN_HV + h]) + dt_bias[h];
            gv = A[h] * (a > 20.f ? a : log1pf(__expf(a)));
            bv = pf_sigm(__half2float(ba[h]));
        }
        s.G[tid] = gv;
        s.beta[tid] = bv;
    }
    // conv of q, k (key head kh, l2-normalized, q scaled by 1/sqrt(128)) and v (head h), fp16 to qkv (q, k by the
    // key head's first value head) and q, k to shared: thread = channel tid % 128 for tokens 32 (tid / 128) ..
    const int c = tid & 127, r0 = 32 * (tid >> 7);
    __half *row = qkv + (int64_t)(t0 + r0) * PDN_QKV;
#pragma unroll 1
    for (int p = 0; p < 3; p++) {
        const int ch = p < 2 ? p * 2048 + kh * PDN_D + c : 4096 + h * PDN_D + c;
        float y[32];
        pdn_conv32(qkvz, hist, conv_w, ch, t0 + r0, T, y);
        if (p == 2) {
#pragma unroll
            for (int r = 0; r < 32; r++)
                if (t0 + r0 + r < T) row[(int64_t)r * PDN_QKV + ch] = __float2half_rn(y[r]);
            break;
        }
        float v[32];   // sums of squares over the warp's 32 channels, transposed: lane l ends with token r0 + l
#pragma unroll
        for (int r = 0; r < 32; r++) v[r] = y[r] * y[r];
#pragma unroll
        for (int o = 16, n = 32; o; o >>= 1, n >>= 1) {
            const bool up = lane & o;
#pragma unroll
            for (int i = 0; i < n / 2; i++) {
                float send = up ? v[i] : v[i + n / 2], keep = up ? v[i + n / 2] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffff, send, o);
            }
        }
        part[(w & 3) * PDN_C + r0 + lane] = v[0];
        __syncthreads();
        if (tid < PDN_C)
            nf[tid] = rsqrtf(part[tid] + part[PDN_C + tid] + part[2 * PDN_C + tid] + part[3 * PDN_C + tid] + 1e-6f) *
                      (p ? 1.f : rsqrtf((float)PDN_D));
        __syncthreads();
        __half *sm = p ? s.k : s.q;
#pragma unroll
        for (int r = 0; r < 32; r++) {
            __half x = __float2half_rn(y[r] * nf[r0 + r]);
            sm[pdn_sw128(r0 + r, c >> 3) + (c & 7)] = x;
            if (h < PDN_HK && t0 + r0 + r < T) row[(int64_t)r * PDN_QKV + ch] = x;
        }
        __syncthreads();
    }
    if (tid < PDN_C)
        for (int i = 0; i <= tid; i++) gs += s.G[i];
    __syncthreads();
    if (tid < PDN_C) s.G[tid] = gs;
    __syncthreads();
    {   // L and M; tile pair u = (row tile mt, column tiles 2 np, 2 np + 1), np <= mt; no exp above the diagonal
        const __half *A = w < 4 ? s.k : s.q;
        __half *mg = wm + (int64_t)nb * PDN_C * 4096 + ((int64_t)b * PDN_HV + h) * PDN_C * PDN_C;
        for (int u = w & 3; u < 10; u += 4) {
            const int mt = (u >= 1) + (u >= 3) + (u >= 6), np = u - mt * (mt + 1) / 2;
            float acc[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                uint32_t a[4], bb[4];
                pdn_ldsm(a, A + pdn_sw128(16 * mt + pdn_ar(lane), 2 * ks + pdn_ac(lane)));
                pdn_ldsm(bb, s.k + pdn_sw128(16 * np + (lane & 7) + ((lane >> 4) << 3), 2 * ks + ((lane >> 3) & 1)));
                pdn_mma(acc[0], a, bb[0], bb[1]);
                pdn_mma(acc[1], a, bb[2], bb[3]);
            }
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    int r = 16 * mt + g + 8 * hf, c = 16 * np + 8 * n + 2 * tq;
                    float x0 = c <= r ? acc[n][2 * hf] * __expf(s.G[r] - s.G[c]) : 0.f;
                    float x1 = c + 1 <= r ? acc[n][2 * hf + 1] * __expf(s.G[r] - s.G[c + 1]) : 0.f;
                    if (w < 4) {
                        s.L[pdn_fx(r, c)] = c < r ? s.beta[r] * x0 : 0.f;
                        s.L[pdn_fx(r, c + 1)] = c + 1 < r ? s.beta[r] * x1 : 0.f;
                    } else *(__half2 *)&mg[r * PDN_C + c] = pdn_h2(x0, x1);
                }
        }
    }
    __syncthreads();
    if (w < 4) {   // X_ww: lane c % 16 holds column c of the block
        const int c = lane & 15, o = 16 * w;
        float x[16];
#pragma unroll
        for (int r = 0; r < 16; r++) {
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int j = 0; j < r; j++) {
                float l = s.L[pdn_fx(o + r, o + j)];
                if (j & 1) a1 += l * x[j];
                else a0 += l * x[j];
            }
            x[r] = r == c ? 1.f : r > c ? -(a0 + a1) : 0.f;
        }
        if (lane < 16)
#pragma unroll
            for (int r = 0; r < 16; r++) X[pdn_fx(o + r, o + c)] = x[r];
    }
    __syncthreads();
#pragma unroll
    for (int d = 1; d < 4; d++) {   // block diagonal d: blocks (i, i - d) for i = d .. 3; 8 / (4 - d) warps a block
        const int nbk = 4 - d, wpb = d == 1 ? 2 : d == 2 ? 4 : 8, nc = 16 / wpb;
        if (w < nbk * wpb) {
            const int i = d + w / wpb, j = i - d, r = lane >> 1, cpl = nc / 2;
            const int c0 = 16 * j + (w % wpb) * nc + (lane & 1) * cpl;   // this lane's columns c0 .. c0 + cpl - 1
            float y[4] = {}, x[4] = {};
            for (int k = 16 * j; k < 16 * i; k++) {   // Y = sum_k L_ik X_kj
                float l = s.L[pdn_fx(16 * i + r, k)];
#pragma unroll
                for (int e = 0; e < 4; e++)
                    if (e < cpl) y[e] += l * X[pdn_fx(k, c0 + e)];
            }
            // X_ij = -X_ii Y: the rows of Y come from the lanes of the same columns
#pragma unroll
            for (int k = 0; k < 16; k++) {
                float xi = X[pdn_fx(16 * i + r, 16 * i + k)];
#pragma unroll
                for (int e = 0; e < 4; e++)
                    if (e < cpl) x[e] -= xi * __shfl_sync(0xffffffff, y[e], 2 * k + (lane & 1));
            }
#pragma unroll
            for (int e = 0; e < 4; e++)
                if (e < cpl) X[pdn_fx(16 * i + r, c0 + e)] = x[e];
        }
        __syncthreads();
    }
    __half *tm = wm + (int64_t)nb * PDN_C * 4096 + ((int64_t)(nb + b) * PDN_HV + h) * PDN_C * PDN_C;
    for (int i = tid; i < PDN_C * PDN_C / 2; i += 256) {   // T = X diag(beta) to wm, T diag(exp G) for W
        int r = i / 32, c = i % 32 * 2;
        float x0 = c <= r ? X[pdn_fx(r, c)] * s.beta[c] : 0.f, x1 = c + 1 <= r ? X[pdn_fx(r, c + 1)] * s.beta[c + 1] : 0.f;
        *(__half2 *)&tm[r * PDN_C + c] = pdn_h2(x0, x1);
        *(__half2 *)&tg[pdn_sw64(r, c >> 3) + (c & 7)] = pdn_h2(x0 * __expf(s.G[c]), x1 * __expf(s.G[c + 1]));
    }
    __syncthreads();
    {   // W = T diag(exp G) K, stored negated: columns 16 w .., rows 16 mt ..
        float acc[4][2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            uint32_t bb[4];
            pdn_ldsm_t(bb, s.k + pdn_sw128(16 * ks + pdn_br(lane), 2 * w + pdn_bc(lane)));
#pragma unroll
            for (int mt = ks; mt < 4; mt++) {
                uint32_t a[4];
                pdn_ldsm(a, tg + pdn_sw64(16 * mt + pdn_ar(lane), 2 * ks + pdn_ac(lane)));
                pdn_mma(acc[mt][0], a, bb[0], bb[1]);
                pdn_mma(acc[mt][1], a, bb[2], bb[3]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int hf = 0; hf < 2; hf++)
                    *(__half2 *)&wm[((int64_t)(t0 + 16 * mt + g + 8 * hf) * PDN_HV + h) * PDN_D + 16 * w + 8 * n + 2 * tq] =
                        pdn_h2(-acc[mt][n][2 * hf], -acc[mt][n][2 * hf + 1]);
    }
    if (tid < PDN_C) {
        float2 *x = (float2 *)&gb[((int64_t)(t0 + tid) * PDN_HV + h) * 2];
        *x = make_float2(__expf(s.G[tid]), __expf(s.G[PDN_C - 1] - s.G[tid]));
    }
}
// pf_dn_rec_k, block (head h, value columns 32 y ..), 256 threads: the delta-rule blocks in order with the state's
// columns in fp32 mma accumulators (warp w: key rows 16 w ..). Per block, warp w takes tokens 16 (w / 2) .. and
// columns 16 (w % 2) .. of Delta = T V - W S0 and of the output o = exp(G) q S0 + M Delta; then its state rows
// S = exp(G_C) S0 + K^T diag(exp(G_C - G)) Delta. The next block's q, W, T, v and gates load during the output and
// state phases, the block's k and M during the Delta phase. The 4 blocks of a head form a cluster: per token they
// send each other their partial sums of o^2 (st.async into the others' shared memory, counted by a transaction
// barrier per slot) for the gated RMSNorm out = norm(o) * w * sigmoid(z), written with its int8 copy (a block's 32
// columns are one int8 group) during the next block's Delta phase. Two slots suffice: a block sends the sums of
// block b + 2 only after it received those of b + 1, sent after the receiver's norm of b.
struct PdnRecSmem {
    __half q[PDN_C * PDN_D], w[PDN_C * PDN_D], k[PDN_C * PDN_D], m[PDN_C * PDN_C], t[PDN_C * PDN_C], v[PDN_C * PDN_DV];
    __half s[PDN_D * PDN_DV], d[PDN_C * PDN_DV], dt[PDN_C * PDN_DV];   // S0, Delta, diag(exp(G_C - G)) Delta
    float gx[2][PDN_C][2];                                              // (exp G_t, exp(G_C - G_t))
    float ss[2][4][2][PDN_C];   // per token: sums of o^2 over the column halves of the cluster's blocks
    uint64_t full[2];           // the slots' transaction barriers
    float amax[2][PDN_C];
    __half z[PDN_C][PDN_DV];    // z of the previous block (row r at column offset 8 ((r / 2) & 3))
};
__device__ __forceinline__ void pdn_cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void pdn_cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
// v to *p in the shared memory of cluster block `rank`, completing 4 bytes of its barrier *bar
__device__ __forceinline__ void pdn_send(float *p, uint64_t *bar, int rank, float v) {
    uint32_t a, b;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(pf_s32(p)), "r"(rank));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(pf_s32(bar)), "r"(rank));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(a), "f"(v), "r"(b) : "memory");
}
__device__ __forceinline__ void pdn_expect(uint64_t *bar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(pf_s32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pdn_wait(uint64_t *bar, int parity) {
    uint32_t ok;
    do asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                    : "=r"(ok) : "r"(pf_s32(bar)), "r"(parity) : "memory");
    while (!ok);
}
__global__ void __cluster_dims__(1, 4, 1) __launch_bounds__(256) pf_dn_rec_k(const __half *qkv, const float *gb, const __half *wm,
                                                                           const __half *qkvz, const float *norm_w, float *S_g, float *out,
                                                                           QX xq, float eps, int T) {
    extern __shared__ __align__(16) unsigned char pdn_smem[];
    PdnRecSmem &s = *(PdnRecSmem *)pdn_smem;
    const int h = blockIdx.x, kh = h % PDN_HK, j0 = blockIdx.y * PDN_DV, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3, mt = w >> 1, nh = w & 1, nb = (T + PDN_C - 1) / PDN_C;
    const __half *mg = wm + (int64_t)nb * PDN_C * 4096, *tm = mg + (int64_t)nb * PDN_HV * PDN_C * PDN_C;
    auto load_z = [&](int b) {
        for (int i = tid; i < PDN_C * 4; i += 256) {
            int r = i / 4, c = i % 4, t = min(b * PDN_C + r, T - 1);
            cp16(&s.z[r][(8 * c + 8 * ((r >> 1) & 3)) & 31], qkvz + (int64_t)t * DN_LD + 8192 + h * PDN_D + j0 + 8 * c, 16);
        }
    };
    auto issue_a = [&](int b) {   // q, W, T, v and gates of block b
        for (int i = tid; i < 2 * PDN_C * 16; i += 256) {
            int which = i / (PDN_C * 16), r = i / 16 % PDN_C, c = i % 16, t = b * PDN_C + r;
            if (which) cp16(s.w + pdn_sw128(r, c), wm + ((int64_t)t * PDN_HV + h) * PDN_D + c * 8, 16);
            else cp16(s.q + pdn_sw128(r, c), qkv + (int64_t)min(t, T - 1) * PDN_QKV + kh * PDN_D + c * 8, t < T ? 16 : 0);
        }
        for (int i = tid; i < PDN_C * 8; i += 256)
            cp16(s.t + pdn_sw64(i / 8, i % 8), tm + (((int64_t)b * PDN_HV + h) * PDN_C + i / 8) * PDN_C + i % 8 * 8, 16);
        {
            int r = tid / 4, c = tid % 4, t = b * PDN_C + r;
            cp16(s.v + pdn_sw32(r, c), qkv + (int64_t)min(t, T - 1) * PDN_QKV + 4096 + h * PDN_D + j0 + c * 8, t < T ? 16 : 0);
        }
        if (tid < PDN_C) cp8(&s.gx[b & 1][tid][0], gb + ((int64_t)(b * PDN_C + tid) * PDN_HV + h) * 2);
        if (b) load_z(b - 1);   // for its norm during block b
        cp_commit();
    };
    auto issue_b = [&](int b) {   // k and M of block b
        for (int i = tid; i < PDN_C * 16; i += 256) {
            int r = i / 16, c = i % 16, t = b * PDN_C + r;
            cp16(s.k + pdn_sw128(r, c), qkv + (int64_t)min(t, T - 1) * PDN_QKV + 2048 + kh * PDN_D + c * 8, t < T ? 16 : 0);
        }
        for (int i = tid; i < PDN_C * 8; i += 256)
            cp16(s.m + pdn_sw64(i / 8, i % 8), mg + (((int64_t)b * PDN_HV + h) * PDN_C + i / 8) * PDN_C + i % 8 * 8, 16);
        cp_commit();
    };
    if (tid == 0) {
        for (int i = 0; i < 2; i++) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(pf_s32(&s.full[i])) : "memory");
            pdn_expect(&s.full[i], 4 * 2 * PDN_C * 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    pdn_cluster_arrive();
    pdn_cluster_wait();
    issue_a(0);
    float st[4][4];   // S[key 16 w + g (+ 8)][column j0 + 8 n + 2 tq (+ 1)]
    const float *Sh = S_g + ((int64_t)h * PDN_D + 16 * w + g) * PDN_D + j0 + 2 * tq;
#pragma unroll
    for (int n = 0; n < 4; n++) {
        float2 a = *(const float2 *)&Sh[8 * n], c = *(const float2 *)&Sh[8 * PDN_D + 8 * n];
        st[n][0] = a.x; st[n][1] = a.y; st[n][2] = c.x; st[n][3] = c.y;
    }
    auto put_state = [&]() {   // fp16 S0 for the next block's products
#pragma unroll
        for (int n = 0; n < 4; n++) {
            *(__half2 *)&s.s[pdn_sw32(16 * w + g, n) + 2 * tq] = pdn_h2(st[n][0], st[n][1]);
            *(__half2 *)&s.s[pdn_sw32(16 * w + g + 8, n) + 2 * tq] = pdn_h2(st[n][2], st[n][3]);
        }
    };
    put_state();
    float nw[2][2];   // norm weights of the warp's output columns 16 nh + 8 i + 2 tq (+ 1)
#pragma unroll
    for (int i = 0; i < 2; i++) {
        float2 x = *(const float2 *)&norm_w[j0 + 16 * nh + 8 * i + 2 * tq];
        nw[i][0] = x.x; nw[i][1] = x.y;
    }
    float qp[2][4];   // the previous block's output, normalized during the next block
    auto norm = [&](int bp) {   // the norm over the head's 4 blocks, then this block's int8 group
        pdn_wait(&s.full[bp & 1], (bp >> 1) & 1);
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int r = 16 * mt + g + 8 * hf, t = bp * PDN_C + r;
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) ss += s.ss[bp & 1][k >> 1][k & 1][r];
            if (tid == 0 && hf == 1) pdn_expect(&s.full[bp & 1], 4 * 2 * PDN_C * 4);   // re-armed for block bp + 2
            const float rr = rsqrtf(ss / PDN_D + eps);
            float y[2][2], am = 0.f;
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    y[i][e] = qp[i][2 * hf + e] * rr * nw[i][e] * pf_sigm(__half2float(s.z[r][(16 * nh + 8 * i + 2 * tq + e + 8 * ((r >> 1) & 3)) & 31]));
                    am = fmaxf(am, fabsf(y[i][e]));
                }
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
            if (tq == 0) s.amax[nh][r] = am;
            asm volatile("bar.sync %0, 64;" ::"r"(1 + mt));   // the two warps of the token rows
            const float d = fmaxf(am, s.amax[nh ^ 1][r]) / 127.f;
            int qsum = 0;
            int8_t qc[2][2];
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    int x = d > 0.f ? __float2int_rn(y[i][e] / d) : 0;
                    qc[i][e] = (int8_t)x;
                    qsum += x;
                }
            qsum += __shfl_xor_sync(0xffffffff, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffff, qsum, 2);
            if (t < T) {
                const int c0 = h * PDN_D + j0 + 16 * nh;
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    if (out) *(float2 *)&out[(int64_t)t * 4096 + c0 + 8 * i + 2 * tq] = make_float2(y[i][0], y[i][1]);
                    if (xq.q) *(char2 *)&xq.q[(int64_t)t * 4096 + c0 + 8 * i + 2 * tq] = make_char2(qc[i][0], qc[i][1]);
                }
                if (xq.q && tq == 0) {
                    xq.s[(int64_t)t * 256 + c0 / 16] = d * (float)qsum;
                    if (nh == 0) xq.d[(int64_t)t * 128 + c0 / 32] = d;
                }
            }
        }
    };
    for (int b = 0; b < nb; b++) {
        const int sl = b & 1;
        cp_wait<0>();
        __syncthreads();
        issue_b(b);
        float dl[2][4] = {}, qs[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ks++)   // T V over the token tiles up to the diagonal
            if (ks <= mt) {
                uint32_t at[4], bv[4];
                pdn_ldsm(at, s.t + pdn_sw64(16 * mt + pdn_ar(lane), 2 * ks + pdn_ac(lane)));
                pdn_ldsm_t(bv, s.v + pdn_sw32(16 * ks + pdn_br(lane), 2 * nh + pdn_bc(lane)));
                pdn_mma(dl[0], at, bv[0], bv[1]);
                pdn_mma(dl[1], at, bv[2], bv[3]);
            }
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            uint32_t aw[4], aq[4], bs[4];
            pdn_ldsm(aw, s.w + pdn_sw128(16 * mt + pdn_ar(lane), 2 * ks + pdn_ac(lane)));
            pdn_ldsm(aq, s.q + pdn_sw128(16 * mt + pdn_ar(lane), 2 * ks + pdn_ac(lane)));
            pdn_ldsm_t(bs, s.s + pdn_sw32(16 * ks + pdn_br(lane), 2 * nh + pdn_bc(lane)));
            pdn_mma(dl[0], aw, bs[0], bs[1]);
            pdn_mma(dl[1], aw, bs[2], bs[3]);
            pdn_mma(qs[0], aq, bs[0], bs[1]);
            pdn_mma(qs[1], aq, bs[2], bs[3]);
        }
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int r = 16 * mt + g + 8 * hf;
            const float pre = s.gx[sl][r][0], suf = s.gx[sl][r][1];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int o2 = pdn_sw32(r, 2 * nh + i) + 2 * tq;
                *(__half2 *)&s.d[o2] = pdn_h2(dl[i][2 * hf], dl[i][2 * hf + 1]);
                *(__half2 *)&s.dt[o2] = pdn_h2(suf * dl[i][2 * hf], suf * dl[i][2 * hf + 1]);
                qs[i][2 * hf] *= pre;
                qs[i][2 * hf + 1] *= pre;
            }
        }
        if (b) norm(b - 1);
        cp_wait<0>();
        __syncthreads();
        if (b + 1 < nb) issue_a(b + 1);
#pragma unroll
        for (int ks = 0; ks < 4; ks++)   // o += M Delta over the token tiles up to the diagonal
            if (ks <= mt) {
                uint32_t am[4], bd[4];
                pdn_ldsm(am, s.m + pdn_sw64(16 * mt + pdn_ar(lane), 2 * ks + pdn_ac(lane)));
                pdn_ldsm_t(bd, s.d + pdn_sw32(16 * ks + pdn_br(lane), 2 * nh + pdn_bc(lane)));
                pdn_mma(qs[0], am, bd[0], bd[1]);
                pdn_mma(qs[1], am, bd[2], bd[3]);
            }
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {   // partial sums of o^2 over the warp's 16 columns
            float x = qs[0][2 * hf] * qs[0][2 * hf] + qs[0][2 * hf + 1] * qs[0][2 * hf + 1] + qs[1][2 * hf] * qs[1][2 * hf] +
                      qs[1][2 * hf + 1] * qs[1][2 * hf + 1];
            x += __shfl_xor_sync(0xffffffff, x, 1);
            x += __shfl_xor_sync(0xffffffff, x, 2);
            if (tq == 0)
#pragma unroll
                for (int k = 0; k < 4; k++) pdn_send(&s.ss[sl][blockIdx.y][nh][16 * mt + g + 8 * hf], &s.full[sl], k, x);
        }
        const float dec = s.gx[sl][PDN_C - 1][0];
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) st[n][e] *= dec;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {   // S += K^T dt: A = K^T from the [token][key] rows
            uint32_t ak[4], bd[4];
            pdn_ldsm_t(ak, s.k + pdn_sw128(16 * ks + pdn_atr(lane), 2 * w + pdn_atc(lane)));
#pragma unroll
            for (int np = 0; np < 2; np++) {
                pdn_ldsm_t(bd, s.dt + pdn_sw32(16 * ks + pdn_br(lane), 2 * np + pdn_bc(lane)));
                pdn_mma(st[2 * np], ak, bd[0], bd[1]);
                pdn_mma(st[2 * np + 1], ak, bd[2], bd[3]);
            }
        }
        put_state();
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) qp[i][e] = qs[i][e];
    }
    load_z(nb - 1);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    norm(nb - 1);
    pdn_cluster_arrive();   // no block leaves while the others read its sums
    pdn_cluster_wait();
    float *So = S_g + ((int64_t)h * PDN_D + 16 * w + g) * PDN_D + j0 + 2 * tq;
#pragma unroll
    for (int n = 0; n < 4; n++) {
        *(float2 *)&So[8 * n] = make_float2(st[n][0], st[n][1]);
        *(float2 *)&So[8 * PDN_D + 8 * n] = make_float2(st[n][2], st[n][3]);
    }
}
// wm (fp16): W [T rounded up to PDN_C][32][128], then M and T [blocks][32][64][64]; out = the gated norm of the
// heads' outputs (out may be NULL), and its int8 copy xq
extern "C" void k_pf_dn_scan(const void *qkvz, const float *conv_w, const float *conv_hist, const float *A, const float *dt_bias,
                             const float *norm_w, void *qkv, float *gb, void *wm, float *S, float *out, QX xq, int T, cudaStream_t st) {
    static int init;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(pf_dn_wy_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PdnWySmem));
        cudaFuncSetAttribute(pf_dn_rec_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PdnRecSmem));
    }
    int nb = (T + PDN_C - 1) / PDN_C;
    pf_dn_wy_k<<<dim3(PDN_HV, nb), 256, sizeof(PdnWySmem), st>>>((const __half *)qkvz, conv_hist, conv_w, A, dt_bias, (__half *)qkv, gb, (__half *)wm, T);
    pf_dn_rec_k<<<dim3(PDN_HV, PDN_D / PDN_DV), 256, sizeof(PdnRecSmem), st>>>((const __half *)qkv, gb, (const __half *)wm, (const __half *)qkvz, norm_w, S, out, xq, RMS_EPS, T);
}
// the conv history (3 rows of the 8192 q | k | v channels) after the chunk's T rows of qkvz (fp16)
__global__ void pf_dn_conv_shift_k(float *hist, const __half *qkvz, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    float buf[3];
    for (int i = 0; i < 3; i++) {   // row i of [hist; rows]: T + i
        int src = T + i;
        buf[i] = src < 3 ? hist[src * 8192 + c] : __half2float(qkvz[(int64_t)(src - 3) * DN_LD + c]);
    }
    for (int i = 0; i < 3; i++) hist[i * 8192 + c] = buf[i];
}
extern "C" void k_pf_dn_conv_shift(float *hist, const void *qkvz, int T, cudaStream_t st) {
    pf_dn_conv_shift_k<<<8192 / 256, 256, 0, st>>>(hist, (const __half *)qkvz, T);
}

// bf16 tensor-core helpers (indexer, attention)
__device__ __forceinline__ void ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(pf_s32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t &r0, uint32_t &r1, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(pf_s32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(pf_s32(p)));
}
__device__ __forceinline__ void mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {   // element lo in the low half
    __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *(uint32_t *)&h;
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {   // transpose of an 8 x 8 b16 fragment
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}
// hi / lo bf16 pairs of (a, b): *hi = bf16 of both, *lo = bf16 of the residuals
__device__ __forceinline__ void split_bf16(float a, float b, uint32_t *hi, uint32_t *lo) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    *hi = *(uint32_t *)&h;
    *lo = pack_bf16(a - __low2float(h), b - __high2float(h));
}
// ---------------------------------------------------------------------------------------------------------------
// QSA indexer over a chunk. Block keys: the bf16 cache written by attn_prep_k (see idx_score_k). Scores of query t:
// sum over the 4 heads of relu(q_h . key_b) / sqrt(128) for its complete blocks b < (p + 1) / 4 (bf16 tensor cores,
// q as a hi / lo pair against the exact keys), then its top IDX_TOP as a bitmap (pf_idx_select_k = idx_select_k on
// scores in global memory).
// ---------------------------------------------------------------------------------------------------------------
// scores: block = 128 blocks x 64 queries, 8 warps as 4 (32 blocks) x 2 (32 queries); S^T = keys . q^T per head
// with the keys (A) in shared memory for all 4 heads and each head's q as hi / lo planes (B)
#define PIS_B 128
#define PIS_Q 64
#define PIS_RS 136   // bf16 row stride (272 bytes: ldmatrix rows on distinct banks)
struct PisSmem {
    __nv_bfloat16 k[PIS_B][PIS_RS];
    union {
        __nv_bfloat16 q[2][PIS_Q][PIS_RS];   // hi, lo
        float s[PIS_Q][PIS_B + 4];
    };
};
#define PC_CAP 4096    // candidates kept per query
#define PC_STRIDE 16   // the sample: every 16th block
#define PC_RANK 96     // the candidates' threshold: the 96th largest sample score (about 1536 blocks reach it)
__device__ __forceinline__ uint32_t pf_fkey(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : u | 0x80000000u; }
__global__ void __launch_bounds__(256) pf_idx_score_k(const float *iq, const __nv_bfloat16 *bk, float *score, int64_t lds, int nq, int p0, int nbmax) {
    extern __shared__ __align__(16) uint8_t pis_raw[];
    PisSmem &S = *(PisSmem *)pis_raw;
    const int q0 = blockIdx.y * PIS_Q, b0 = blockIdx.x * PIS_B, tid = threadIdx.x, w = tid / WARP, lane = tid % WARP;
    const int g = lane >> 2, tq = lane & 3, wm = w & 3, wn = w >> 2;
    const int nqt = min(PIS_Q, nq - q0);
    if (b0 >= (p0 + q0 + nqt) / 4) return;   // past every query's blocks
    for (int i = tid; i < PIS_B * 16; i += 256) {
        int r = i / 16, c = i % 16;
        cp16(&S.k[r][c * 8], bk + (int64_t)min(b0 + r, nbmax - 1) * 128 + c * 8, b0 + r < nbmax ? 16 : 0);
    }
    cp_commit();
    float tot[2][4][4] = {};
    for (int h = 0; h < 4; h++) {
        __syncthreads();
        for (int i = tid; i < PIS_Q * 32; i += 256) {   // q rows of head h, 4 dims a thread
            int r = i / 32, d = 4 * (i % 32);
            float4 x = r < nqt ? *(const float4 *)(iq + ((int64_t)(q0 + r) * 4 + h) * 128 + d) : make_float4(0.f, 0.f, 0.f, 0.f);
            uint32_t h0, l0, h1, l1;
            split_bf16(x.x, x.y, &h0, &l0);
            split_bf16(x.z, x.w, &h1, &l1);
            *(uint2 *)&S.q[0][r][d] = make_uint2(h0, h1);
            *(uint2 *)&S.q[1][r][d] = make_uint2(l0, l1);
        }
        cp_wait<0>();
        __syncthreads();
        float acc[2][4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
                ldsm_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &S.k[32 * wm + 16 * mt + (lane & 15)][16 * ks + (lane >> 4) * 8]);
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int pl = 0; pl < 2; pl++) {
                    uint32_t b0r, b1r;
                    ldsm_x2(b0r, b1r, &S.q[pl][32 * wn + 8 * nt + (lane & 7)][16 * ks + ((lane >> 3) & 1) * 8]);
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) mma_bf16(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0r, b1r);
                }
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) tot[mt][nt][i] += fmaxf(acc[mt][nt][i], 0.f);
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                S.s[32 * wn + 8 * nt + 2 * tq + (i & 1)][32 * wm + 16 * mt + g + 8 * (i >> 1)] = tot[mt][nt][i] * rsqrtf(128.f);
    __syncthreads();
    for (int i = tid; i < PIS_Q * PIS_B; i += 256) {
        int r = i / PIS_B, b = i % PIS_B;
        if (r < nqt && b0 + b < nbmax) score[(int64_t)(q0 + r) * lds + b0 + b] = S.s[r][b];
    }
}
// Long-context scores (prompts past PC_LDS blocks a row). A warp holds the B fragments of 8 queries x 4 heads in
// registers and the CTA streams key tiles of PCK_T blocks through shared memory (cp.async, double-buffered): per k-step
// one A fragment serves the 4 heads. The candidates' scores are pf_idx_score_k's bit for bit (q as a hi / lo pair, the
// same products in the same order per score); the sample, which only sets a threshold, takes q in bf16.
// CTA: 64 queries x up to rb blocks (a multiple of PCK_T). SAMPLE: block PC_STRIDE b + PC_STRIDE - 1 for column b < nbmax, the score into
// sample[query][b]; else each query's blocks whose key reaches thr[query] are appended to its candidate list (cnt counts
// them all, the list keeps the first PC_CAP, in no particular order: the selection does not depend on it).
#define PCK_T 128
template <bool SAMPLE>
__global__ void __launch_bounds__(256) pf_idx_cand_k(const float *iq, const __nv_bfloat16 *bk, int nq, int p0, int nbmax, int rb, float *sample,
                                                     int64_t lds, const uint32_t *thr, int *cnt, uint2 *cand) {
    extern __shared__ __align__(16) uint8_t pck_raw[];
    __nv_bfloat16 (*kt)[PCK_T][PIS_RS] = (__nv_bfloat16 (*)[PCK_T][PIS_RS])pck_raw;   // [2][PCK_T][PIS_RS]
    const int tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, g = lane >> 2, tq = lane & 3;
    const int q0 = blockIdx.y * 64, qw = q0 + 8 * w, nqt = min(64, nq - q0);
    const int ks = SAMPLE ? PC_STRIDE : 1, ko = ks - 1;   // the key of column b: block ks b + ko
    const int rb0 = blockIdx.x * rb, rb1 = min(nbmax, rb0 + rb);
    if ((int64_t)rb0 * ks + ko >= (p0 + q0 + nqt) / 4) return;   // past every query's blocks
    auto load = [&](int tb, int buf) {
        for (int i = tid; i < PCK_T * 16; i += 256) {
            int r = i / 16, c = i % 16;
            cp16(&kt[buf][r][c * 8], bk + ((int64_t)min(tb + r, nbmax - 1) * ks + ko) * 128 + c * 8, tb + r < rb1 ? 16 : 0);
        }
        cp_commit();
    };
    load(rb0, 0);
    // B fragments: query qw + g, head h, dims 16 ks + 2 tq + (0, 1) and + 8; hi, and (candidates) lo
    constexpr int NP = SAMPLE ? 1 : 2;
    uint32_t qb[NP][4][8][2];
    {
        const float *qr = iq + ((int64_t)min(qw + g, nq - 1) * 4) * 128 + 2 * tq;
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int s = 0; s < 8; s++) {
                float2 x0 = *(const float2 *)(qr + h * 128 + 16 * s), x1 = *(const float2 *)(qr + h * 128 + 16 * s + 8);
                uint32_t h0, l0, h1, l1;
                split_bf16(x0.x, x0.y, &h0, &l0);
                split_bf16(x1.x, x1.y, &h1, &l1);
                qb[0][h][s][0] = h0;
                qb[0][h][s][1] = h1;
                if (!SAMPLE) {
                    qb[NP - 1][h][s][0] = l0;
                    qb[NP - 1][h][s][1] = l1;
                }
            }
    }
    // this thread's two query columns 2 tq, 2 tq + 1: valid, causal block limit, threshold
    int lim[2];
    uint32_t th[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int q = qw + 2 * tq + j;
        lim[j] = q < q0 + nqt ? (p0 + q + 1) / 4 : 0;
        th[j] = !SAMPLE && q < q0 + nqt ? thr[q] : 0u;
    }
    for (int tb = rb0, buf = 0; tb < rb1; tb += PCK_T, buf ^= 1) {
        if (tb + PCK_T < rb1) {
            load(tb + PCK_T, buf ^ 1);
            cp_wait<1>();
        } else cp_wait<0>();
        __syncthreads();
#pragma unroll 1
        for (int mt = 0; mt < PCK_T / 16; mt++) {
            float acc[4][4] = {};
#pragma unroll
            for (int s = 0; s < 8; s++) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, &kt[buf][16 * mt + (lane & 15)][16 * s + (lane >> 4) * 8]);
#pragma unroll
                for (int h = 0; h < 4; h++)
#pragma unroll
                    for (int pl = 0; pl < NP; pl++) mma_bf16(acc[h], a0, a1, a2, a3, qb[pl][h][s][0], qb[pl][h][s][1]);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {   // c0, c1: block row g, queries 2 tq, 2 tq + 1; c2, c3: block row g + 8
                float sc = 0.f;   // relu summed over the heads in order (as pf_idx_score_k's tot)
#pragma unroll
                for (int h = 0; h < 4; h++) sc += fmaxf(acc[h][i], 0.f);
                sc *= rsqrtf(128.f);
                const int b = tb + 16 * mt + g + 8 * (i >> 1), j = i & 1, q = qw + 2 * tq + j;
                if (SAMPLE) {
                    if (b < rb1 && q < q0 + nqt) sample[(int64_t)q * lds + b] = sc;
                    continue;
                }
                const uint32_t key = pf_fkey(sc);
                if ((int64_t)b < lim[j] && key >= th[j]) {
                    int at = atomicAdd(&cnt[q], 1);
                    if (at < PC_CAP) cand[(int64_t)q * PC_CAP + at] = make_uint2(key, b);
                }
            }
        }
        __syncthreads();   // the buffer is loaded again two tiles on
    }
}
// top IDX_TOP of a query's scores: radix select on the order-preserving keys in three digits (11, 11, 10 bits), then
// the keys above the result and the first of the keys equal to it in index order. Two passes over the scores: the
// first digit's histogram, then the keys of its picked digit (up to PSEL_CAND) into shared memory, which the other
// digits and the ties work on, and the selection as a bitmap in (dynamic) shared memory; more candidates take every
// pass over the scores.
#define PSEL_CAND 3072
__global__ void __launch_bounds__(256) pf_idx_select_k(const float *score, int64_t lds, int p0, uint32_t *sel, int sw) {
    int t = blockIdx.x, p = p0 + t, nbt = (p + 1) / 4;
    const float *s = score + t * lds;
    uint32_t *m = sel + (int64_t)t * sw;
    if (nbt <= IDX_TOP) return;
    const int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, nw = (nbt + 31) / 32;
    __shared__ int hist[2048], wtot[8], pick, need, ncand, wcnt[8], tbase;
    __shared__ uint32_t ck[PSEL_CAND];
    __shared__ int cb[PSEL_CAND];
    extern __shared__ uint32_t bm[];   // [nw]
    auto key = [&](int b) { return pf_fkey(s[b]); };
    // the digit (of dm << shift, among the keys with mask = prefix) where the count from the top reaches `need`
    auto cross = [&]() {
        int loc = 0;   // thread i owns digits 8i .. 8i + 7
        for (int i = 0; i < 8; i++) loc += hist[8 * threadIdx.x + i];
        int suf = loc;   // inclusive suffix sum over the warp's lanes l ..
        for (int o = 1; o < WARP; o <<= 1) {
            int v = __shfl_down_sync(0xffffffff, suf, o);
            if (lane + o < WARP) suf += v;
        }
        const int nd = need;   // read before the barrier: the crossing thread rewrites it below
        if (lane == 0) wtot[w] = suf;
        __syncthreads();
        for (int i = w + 1; i < 8; i++) suf += wtot[i];
        if (suf >= nd && suf - loc < nd) {   // the one thread whose digits hold the crossing
            int cum = suf - loc, d = 8 * threadIdx.x + 7;
            for (; d > 8 * (int)threadIdx.x; d--) {
                if (cum + hist[d] >= nd) break;
                cum += hist[d];
            }
            pick = d;
            need = nd - cum;
        }
        __syncthreads();
    };
    auto add = [&](bool in, int dig) {   // hist[dig] += 1 for the lanes in (one atomic per group of equal digits)
        if (!in) dig = -1 - lane;
        unsigned peers = __match_any_sync(0xffffffff, dig);
        if (in && lane == __ffs(peers) - 1) atomicAdd(&hist[dig], __popc(peers));
    };
    uint32_t prefix = 0, mask = 0;
    if (threadIdx.x == 0) { need = IDX_TOP; ncand = 0; }
    for (int pass = 0; pass < 3; pass++) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const uint32_t dm = pass < 2 ? 2047u : 1023u;
        for (int i = threadIdx.x; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
        const int nc = ncand;
        if (pass > 0 && nc <= PSEL_CAND) {   // the candidates
            for (int i = threadIdx.x; i < (nc + 31) / 32 * 32; i += 256) {
                bool in = i < nc && (ck[i] & mask) == prefix;
                add(in, in ? (int)((ck[i] >> shift) & dm) : 0);
            }
        } else
            for (int b0 = 0; b0 < nbt; b0 += 1024) {   // whole warps iterate together (for __match_any_sync), 4 loads first
                uint32_t k[4];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int b = b0 + 256 * i + threadIdx.x;
                    k[i] = b < nbt ? key(b) : 0;
                }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    bool in = b0 + 256 * i + (int)threadIdx.x < nbt && (k[i] & mask) == prefix;
                    add(in, in ? (int)((k[i] >> shift) & dm) : 0);
                }
            }
        __syncthreads();
        cross();
        prefix |= (uint32_t)pick << shift;
        mask |= dm << shift;
        if (pass == 0) {   // the keys above the digit into the bitmap, the keys of the digit into the candidates
            for (int i = threadIdx.x; i < nw; i += 256) bm[i] = 0;
            __syncthreads();
            for (int b0 = 0; b0 < nw * 32; b0 += 256) {
                int b = b0 + threadIdx.x;
                uint32_t k = b < nbt ? key(b) : 0;
                bool hi = b < nbt && (k & mask) > prefix, eq = b < nbt && (k & mask) == prefix;
                unsigned word = __ballot_sync(0xffffffff, hi), be = __ballot_sync(0xffffffff, eq);
                if (lane == 0 && word) bm[b / 32] = word;
                int base = 0;
                if (lane == 0 && be) base = atomicAdd(&ncand, __popc(be));
                base = __shfl_sync(0xffffffff, base, 0) + __popc(be & ((1u << lane) - 1));
                if (eq && base < PSEL_CAND) { ck[base] = k; cb[base] = b; }
            }
            __syncthreads();
        }
    }
    const int nc = ncand, ties = need;
    if (nc <= PSEL_CAND) {   // the candidates above the result, and the ties of lowest index
        for (int i = threadIdx.x; i < nc; i += 256) {
            bool in = ck[i] > prefix;
            if (ck[i] == prefix) {
                int r = 0;
                for (int j = 0; j < nc; j++) r += ck[j] == prefix && cb[j] < cb[i];
                in = r < ties;
            }
            if (in) atomicOr(&bm[cb[i] / 32], 1u << (cb[i] % 32));
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nw; i += 256) m[i] = bm[i];
        return;
    }
    // keys above the pick are in, and the first `ties` keys equal to it in index order
    if (threadIdx.x == 0) tbase = 0;
    __syncthreads();
    for (int b0 = 0; b0 < nw * 32; b0 += blockDim.x) {
        int b = b0 + threadIdx.x;
        uint32_t k = b < nbt ? key(b) : 0;
        bool eq = b < nbt && k == prefix;
        unsigned be = __ballot_sync(0xffffffff, eq);
        if (lane == 0) wcnt[w] = __popc(be);
        __syncthreads();
        int rank = tbase + __popc(be & ((1u << lane) - 1));
        for (int i = 0; i < w; i++) rank += wcnt[i];
        bool in = b < nbt && (k > prefix || (eq && rank < ties));
        unsigned word = __ballot_sync(0xffffffff, in);
        if (lane == 0 && b0 + 32 * w < nbt) m[(b0 + 32 * w) / 32] = word;
        __syncthreads();
        if (threadIdx.x == 0) for (int i = 0; i < 8; i++) tbase += wcnt[i];
        __syncthreads();
    }
}
// radix select over n keys key(i) by a block of 256 threads, 8 bits a pass: the key K of the `rank`-th largest
// (1-based) and in *need how many of the keys equal to K complete the top `rank`. hist: 256 ints of shared memory.
template <typename F>
__device__ uint32_t pf_radix(F key, int n, int rank, int *hist, int *need) {
    __shared__ uint32_t sh_pick;
    __shared__ int sh_need;
    uint32_t prefix = 0, mask = 0;
    if (threadIdx.x == 0) sh_need = rank;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += 256) {
            uint32_t k = key(i);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {   // the highest digit whose count from the top reaches the need
            int cum = 0, nd = sh_need, d = 255;
            for (; d > 0; d--) {
                if (cum + hist[d] >= nd) break;
                cum += hist[d];
            }
            sh_pick = d;
            sh_need = nd - cum;
        }
        __syncthreads();
        prefix |= sh_pick << shift;
        mask |= 255u << shift;
    }
    *need = sh_need;
    return prefix;
}
// the candidates' threshold of each query: the PC_RANK-th largest of its sample (none below PC_CAP blocks: thr = 0)
__global__ void __launch_bounds__(256) pf_idx_thr_k(const float *sample, int64_t lds, int p0, uint32_t *thr) {
    __shared__ int hist[256];
    const int t = blockIdx.x, nbt = (p0 + t + 1) / 4, ns = nbt / PC_STRIDE;
    if (nbt <= PC_CAP) {
        if (threadIdx.x == 0) thr[t] = 0;
        return;
    }
    const float *sr = sample + t * lds;
    int need;
    uint32_t k = pf_radix([&](int i) { return pf_fkey(sr[i]); }, ns, PC_RANK, hist, &need);
    if (threadIdx.x == 0) thr[t] = k;
}
// top IDX_TOP of a query from its candidates (every block whose key reaches the threshold), as pf_idx_select_k: the keys
// above the IDX_TOP-th largest and the first of the keys equal to it in index order. A query with fewer than IDX_TOP
// candidates or more than PC_CAP (a sample far from the scores) takes the fallback: its scores recomputed on the CUDA
// cores (fp32) in every pass of a radix select over all its blocks (slow, rare; QWEN4_IDX_FB=1 counts them).
__global__ void __launch_bounds__(256) pf_idx_csel_k(const int *cnt, const uint2 *cand, const float *iq, const __nv_bfloat16 *bk, int p0,
                                                     uint32_t *sel, int sw, int *nfb) {
    const int t = blockIdx.x, nbt = (p0 + t + 1) / 4, nw = (nbt + 31) / 32, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    if (nbt <= IDX_TOP) return;
    extern __shared__ uint32_t bm[];   // [nw]
    __shared__ uint32_t ck[PC_CAP];
    __shared__ int cb[PC_CAP], hist[256], wcnt[8], tbase;
    __shared__ float qs[512];
    uint32_t *m = sel + (int64_t)t * sw;
    const int n = cnt[t];
    int need;
    if (n >= IDX_TOP && n <= PC_CAP) {
        for (int i = threadIdx.x; i < n; i += 256) {
            uint2 c = cand[(int64_t)t * PC_CAP + i];
            ck[i] = c.x;
            cb[i] = c.y;
        }
        for (int i = threadIdx.x; i < nw; i += 256) bm[i] = 0;
        __syncthreads();
        const uint32_t K = pf_radix([&](int i) { return ck[i]; }, n, IDX_TOP, hist, &need);
        // above K: in; the ties (equal to K) by block index: the `need` lowest
        for (int i = threadIdx.x; i < n; i += 256) {
            bool in = ck[i] > K;
            if (ck[i] == K) {
                int r = 0;
                for (int j = 0; j < n; j++) r += ck[j] == K && cb[j] < cb[i];
                in = r < need;
            }
            if (in) atomicOr(&bm[cb[i] / 32], 1u << (cb[i] % 32));
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nw; i += 256) m[i] = bm[i];
        return;
    }
    if (nfb && threadIdx.x == 0) atomicAdd(nfb, 1);
    for (int i = threadIdx.x; i < 512; i += 256) qs[i] = iq[(int64_t)t * 512 + i];
    __syncthreads();
    auto key = [&](int b) {   // sum over the 4 heads of relu(q_h . key_b) / sqrt(128)
        const uint4 *kr = (const uint4 *)(bk + (int64_t)b * 128);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        for (int c = 0; c < 16; c++) {
            uint4 u = kr[c];
            const __nv_bfloat162 *h2 = (const __nv_bfloat162 *)&u;
            for (int e = 0; e < 4; e++) {
                float2 kv = __bfloat1622float2(h2[e]);
                for (int h = 0; h < 4; h++) d[h] += qs[h * 128 + 8 * c + 2 * e] * kv.x + qs[h * 128 + 8 * c + 2 * e + 1] * kv.y;
            }
        }
        return pf_fkey((fmaxf(d[0], 0.f) + fmaxf(d[1], 0.f) + fmaxf(d[2], 0.f) + fmaxf(d[3], 0.f)) * rsqrtf(128.f));
    };
    const uint32_t K = pf_radix(key, nbt, IDX_TOP, hist, &need);
    if (threadIdx.x == 0) tbase = 0;
    __syncthreads();
    for (int b0 = 0; b0 < nw * 32; b0 += 256) {   // index order: the first `need` keys equal to K
        int b = b0 + threadIdx.x;
        uint32_t k = b < nbt ? key(b) : 0;
        bool eq = b < nbt && k == K;
        unsigned be = __ballot_sync(0xffffffff, eq);
        if (lane == 0) wcnt[w] = __popc(be);
        __syncthreads();
        int rank = tbase + __popc(be & ((1u << lane) - 1));
        for (int i = 0; i < w; i++) rank += wcnt[i];
        bool in = b < nbt && (k > K || (eq && rank < need));
        unsigned word = __ballot_sync(0xffffffff, in);
        if (lane == 0 && b0 + 32 * w < nbt) m[(b0 + 32 * w) / 32] = word;
        __syncthreads();
        if (threadIdx.x == 0) for (int i = 0; i < 8; i++) tbase += wcnt[i];
        __syncthreads();
    }
}
// bkc: the layer's block keys; score: scratch of score_n floats; sel: [T][sw]. Past PC_LDS blocks a row (64K tokens)
// the scores are not stored: a strided sample sets each query's threshold, the scores reaching it become candidates
// (PC_ROWS queries a pass, cbuf: k_pf_cbuf_bytes()), and the top IDX_TOP is selected from those: the same blocks as the
// stored scores would give (unless a query takes pf_idx_csel_k's fallback).
#define PC_ROWS 1024
#define PC_LDS 16384
extern "C" size_t k_pf_cbuf_bytes(int max_ctx) { return max_ctx / 4 > PC_LDS ? (size_t)PC_ROWS * (8 + PC_CAP * 8) : 0; }
extern "C" void k_pf_indexer(const float *iq, const void *bkc, float *score, int64_t score_n, void *cbuf, uint32_t *sel, int sw, int p0,
                             int T, cudaStream_t st) {
    static int init, *nfb, nfb_calls;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(pf_idx_score_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PisSmem));
        cudaFuncSetAttribute(pf_idx_cand_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * PCK_T * PIS_RS * 2);
        cudaFuncSetAttribute(pf_idx_cand_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * PCK_T * PIS_RS * 2);
        cudaFuncSetAttribute(pf_idx_select_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sw * 4);
        cudaFuncSetAttribute(pf_idx_csel_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sw * 4);
        if (getenv("QWEN4_IDX_FB")) cudaMallocManaged(&nfb, 4);
    }
    const __nv_bfloat16 *bk = (const __nv_bfloat16 *)bkc;
    const int64_t lds = ((p0 + T) / 4 + 3) & ~3;
    if (!cbuf || lds <= PC_LDS) {
        const int qp = (int)(score_n / lds);   // queries a pass
        for (int q0 = 0; q0 < T; q0 += qp) {
            int nq = T - q0 < qp ? T - q0 : qp, nbq = (p0 + q0 + nq) / 4;
            if (nbq <= IDX_TOP) continue;
            pf_idx_score_k<<<dim3((nbq + PIS_B - 1) / PIS_B, (nq + PIS_Q - 1) / PIS_Q), 256, sizeof(PisSmem), st>>>(
                iq + (int64_t)q0 * 512, bk, score, lds, nq, p0 + q0, nbq);
            pf_idx_select_k<<<nq, 256, (lds + 31) / 32 * 4, st>>>(score, lds, p0 + q0, sel + (int64_t)q0 * sw, sw);
        }
        return;
    }
    uint32_t *thr = (uint32_t *)cbuf;
    int *cnt = (int *)(thr + PC_ROWS);
    uint2 *cand = (uint2 *)(cnt + PC_ROWS);
    const int64_t ldss = (lds / PC_STRIDE + 3) & ~3;   // a sample row
    const int qp = (int)(score_n / ldss < PC_ROWS ? score_n / ldss : PC_ROWS);
    for (int q0 = 0; q0 < T; q0 += qp) {
        int nq = T - q0 < qp ? T - q0 : qp, nbq = (p0 + q0 + nq) / 4, nsq = nbq / PC_STRIDE;
        if (nbq <= IDX_TOP) continue;
        // blocks a CTA: about 1024 CTAs a launch (the shorter ranges cost more q loads), 32 tiles at most
        const int gy = (nq + 63) / 64, smem = 2 * PCK_T * PIS_RS * 2;
        auto range = [&](int nb) { int r = (int)(((int64_t)nb * gy / 1024 + PCK_T - 1) / PCK_T * PCK_T); return r < PCK_T ? PCK_T : r > 32 * PCK_T ? 32 * PCK_T : r; };
        const int rs = range(nsq), rc = range(nbq);
        if (nbq > PC_CAP)
            pf_idx_cand_k<true><<<dim3((nsq + rs - 1) / rs, gy), 256, smem, st>>>(iq + (int64_t)q0 * 512, bk, nq, p0 + q0, nsq, rs, score, ldss,
                                                                              NULL, NULL, NULL);
        pf_idx_thr_k<<<nq, 256, 0, st>>>(score, ldss, p0 + q0, thr);
        cudaMemsetAsync(cnt, 0, nq * 4, st);
        pf_idx_cand_k<false><<<dim3((nbq + rc - 1) / rc, gy), 256, smem, st>>>(iq + (int64_t)q0 * 512, bk, nq, p0 + q0, nbq, rc, NULL, 0, thr,
                                                                               cnt, cand);
        pf_idx_csel_k<<<nq, 256, (nbq + 31) / 32 * 4, st>>>(cnt, cand, iq + (int64_t)q0 * 512, bk, p0 + q0, sel + (int64_t)q0 * sw, sw, nfb);
    }
    if (nfb && ++nfb_calls % 100 == 0) {
        cudaStreamSynchronize(st);
        fprintf(stderr, "indexer fallbacks: %d\n", *nfb);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Prompt attention: block (PA_G consecutive tokens; kv head), warp w < PA_G = token t0 + w, bf16 tensor cores
// (m16n8k16, fp32 accumulation) in the transposed form: S^T = K . q^T (16 keys x the kv head's 8 query heads) and
// O^T += V^T . P^T (16 dims x 8 heads), so every mma row is a key or a dim the token uses. q and p enter as bf16 (as
// FlashAttention), against the exact bf16 keys and values. The block loads the keys of
// the union of its tokens' 4-key blocks (each token: 0 .. p, or once past IDX_TOP blocks its selected blocks plus the
// incomplete tail block) once: the block lists the union (in global scratch), and warp PA_G streams it, PA_CB blocks a
// chunk, into a PA_NS-slot ring (cp.async; rows XOR-swizzled by 16 bytes; an mbarrier per slot for full and one for
// empty). Each token warp runs at its own pace: it gathers its token's blocks from the ring (ldmatrix with a row
// address per lane), four at a time, so its mmas cover only keys it sees, and frees a slot once it used that slot's
// blocks (a group may take blocks of several chunks). Online softmax per head in fp32. Output as attn_merge_k:
// o * sigmoid(gate), and its int8 copy.
// ---------------------------------------------------------------------------------------------------------------
#define PA_G 11     // tokens (warps) per block, plus the loader warp (12 warps: the register allocation's unit is 4)
#define PA_GQ 8     // quantized K/V: tokens per block, plus 4 loader warps (dequantizing is the loaders' work)
#define PA_CB 4     // union blocks per chunk (16 keys)
#define PA_NS 6     // ring slots
#define PA_LIST (PA_G * (IDX_TOP + 1) + 8)
#define PA_BB 19    // union entry: block index in the low PA_BB bits, token bits above
static_assert(CTX_LIMIT / 4 <= 1 << PA_BB && PA_BB + PA_G <= 31, "a union entry holds a block index and a bit per token");
struct PaSmem {
    union {
        struct {   // ring rows: slot s, union block j, key r at 4 (PA_CB s + j) + r; 16-byte piece c at c ^ (row & 7)
            __nv_bfloat16 k[PA_NS * 4 * PA_CB][256];
            __nv_bfloat16 v[PA_NS * 4 * PA_CB][256];
        };
        float o[PA_G][8][256];   // the normalized outputs, after the loop
    };
    int ent[PA_NS][PA_CB];   // the slots' union blocks: block index | 1 << (PA_BB + w) for each token w that sees it
    uint64_t full[PA_NS], empty[PA_NS];
    int wq[PA_G][16];   // per token warp: queue of its blocks in the ring, ring row | block index << 8
    int wsum[PA_G + 1];
};
__device__ __forceinline__ void mbar_init(uint64_t *b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(pf_s32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(pf_s32(b)) : "memory"); }
__device__ __forceinline__ void mbar_cp_arrive(uint64_t *b) {   // arrives once this thread's earlier cp.async are done
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(pf_s32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *b, int parity) {
    asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}" ::"r"(pf_s32(b)), "r"(parity)
                 : "memory");
}
// the 4-key blocks of word i (blocks 32i ..) that a token with n keys sees
__device__ __forceinline__ uint32_t pa_need(const uint32_t *sel, bool sparse, int n, int i) {
    int nb = n / 4, lim = sparse ? nb : (n + 3) / 4;   // dense: every block with a key below n
    uint32_t x = sparse ? (32 * i < nb ? sel[i] : 0u) : 0xffffffffu;
    if (32 * i + 32 > lim) x &= 32 * i >= lim ? 0u : (1u << (lim - 32 * i)) - 1;
    if (sparse && 4 * nb < n && nb / 32 == i) x |= 1u << (nb % 32);   // the tail block
    return x;
}
// Quantized K/V (FMT != KV_BF16): PA_GQ tokens a block and 12 - PA_GQ loader warps, which read the codes into
// registers (a chunk ahead) and write them to the ring as fp16 (each lane arrives on the slot's barrier after its
// stores); q and p then enter the mmas as fp16. The rotated format turns each output row back.
template <int FMT> __device__ __forceinline__ uint32_t pa_pack(float lo, float hi) {   // bf16 or (quantized K/V) fp16 pair
    if (FMT == KV_BF16) return pack_bf16(lo, hi);
    __half2 h = __floats2half2_rn(lo, hi);
    return *(uint32_t *)&h;
}
template <int FMT> __device__ __forceinline__ float2 pa_unpack(uint32_t u) {
    if (FMT == KV_BF16) return __bfloat1622float2(*(__nv_bfloat162 *)&u);
    return __half22float2(*(__half2 *)&u);
}
template <int FMT>
__device__ __forceinline__ void pa_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    if (FMT == KV_BF16) mma_bf16(c, a0, a1, a2, a3, b0, b1);
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int FMT>
__global__ void __launch_bounds__(WARP * (PA_G + 1), 1) pf_attn_k(const float *q, KV kvc, int p0, int T, const uint32_t *sel, int sw,
                                                                  int use_sel, const float *qg, int *ws, float *out, QX xq) {
    extern __shared__ __align__(16) uint8_t pa_raw[];
    PaSmem &S = *(PaSmem *)pa_raw;
    constexpr int G = FMT == KV_BF16 ? PA_G : PA_GQ, NL = PA_G + 1 - G;   // token warps, loader warps
    const int t0 = G * blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, g = lane >> 2, tq = lane & 3;
    const int nt = min(G, T - t0), nkey = p0 + T;   // keys written so far
    const int n = w < nt ? p0 + t0 + w + 1 : 0;        // this warp's token sees keys 0 .. n - 1
    if (tid < PA_NS) { mbar_init(&S.full[tid], WARP + 1); mbar_init(&S.empty[tid], G); }
    // the union of the tokens' blocks, in order, with who sees each: list[] in global scratch
    int *list = ws + (int64_t)(blockIdx.y * gridDim.x + blockIdx.x) * PA_LIST;
    {
        const int nth = WARP * (PA_G + 1), nw = ((p0 + t0 + nt + 3) / 4 + 31) / 32, per = (nw + nth - 1) / nth, w0 = tid * per;
        auto need = [&](int tk, int i) {
            int nn = p0 + t0 + tk + 1;
            return pa_need(sel + (int64_t)(t0 + tk) * sw, use_sel && nn / 4 > IDX_TOP, nn, i);
        };
        int cnt = 0;
        for (int i = w0; i < min(nw, w0 + per); i++) {
            uint32_t x = 0;
            for (int tk = 0; tk < nt; tk++) x |= need(tk, i);
            cnt += __popc(x);
        }
        int incl = cnt;
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffff, incl, o); if (lane >= o) incl += v; }
        if (lane == 31) S.wsum[w] = incl;
        __syncthreads();
        int base = incl - cnt;
        for (int i = 0; i < w; i++) base += S.wsum[i];
        for (int i = w0; i < min(nw, w0 + per); i++) {
            uint32_t m[PA_G], x = 0;
            for (int tk = 0; tk < G; tk++) { m[tk] = tk < nt ? need(tk, i) : 0u; x |= m[tk]; }
            while (x) {
                int j = __ffs(x) - 1, e = 32 * i + j;
                x &= x - 1;
                for (int tk = 0; tk < G; tk++) e |= (int)((m[tk] >> j) & 1) << (PA_BB + tk);
                list[base++] = e;
            }
        }
    }
    __syncthreads();
    int nblk = 0;
    for (int i = 0; i <= PA_G; i++) nblk += S.wsum[i];
    const int nch = (nblk + PA_CB - 1) / PA_CB;
    if (FMT != KV_BF16 && w >= G) {   // the loaders of quantized K/V: chunks li, li + NL, .. (lane: dims 8 lane .. of each K and V row)
        const int li = w - G;
        uint2 qk[4 * PA_CB], qv[4 * PA_CB];
        uint16_t dk[4 * PA_CB], dv[4 * PA_CB];
        auto fetch = [&](int c) {   // chunk c's codes and scales into registers (zeros past the context)
            const int b = c * PA_CB + lane, en = lane < PA_CB && b < nblk ? list[b] : -1;
            int ej[PA_CB];
#pragma unroll
            for (int j = 0; j < PA_CB; j++) ej[j] = __shfl_sync(0xffffffff, en, j);
#pragma unroll
            for (int row = 0; row < 4 * PA_CB; row++) {
                const int k = ej[row / 4] >= 0 ? 4 * (ej[row / 4] & ((1 << PA_BB) - 1)) + row % 4 : nkey;
                qk[row] = qv[row] = make_uint2(0, 0);
                dk[row] = dv[row] = 0;
                if (k < nkey) {
                    kv_raw<FMT>(kvc.k, kvc.ks, (int64_t)k * 2 + kvh, lane, qk[row], dk[row]);
                    kv_raw<FMT>(kvc.v, kvc.vs, (int64_t)k * 2 + kvh, lane, qv[row], dv[row]);
                }
            }
        };
        if (li < nch) fetch(li);
        for (int c = li; c < nch; c += NL) {
            const int sl = c % PA_NS, r0 = sl * 4 * PA_CB, b = c * PA_CB + lane;
            const int en = lane < PA_CB && b < nblk ? list[b] : 0;
            if (c >= PA_NS) mbar_wait(&S.empty[sl], (c / PA_NS - 1) & 1);
            if (lane < PA_CB) S.ent[sl][lane] = en;
#pragma unroll
            for (int row = 0; row < 4 * PA_CB; row++) {
                const int rr = r0 + row, pc = (lane ^ (rr & 7)) * 8;
                *(uint4 *)&S.k[rr][pc] = kv_cvt16<FMT>(qk[row], dk[row]);
                *(uint4 *)&S.v[rr][pc] = kv_cvt16<FMT>(qv[row], dv[row]);
            }
            mbar_arrive(&S.full[sl]);   // after this lane's stores
            if (c + NL < nch) fetch(c + NL);   // in flight while this warp waits for its next slot
            __syncwarp();
            if (lane == 0) mbar_arrive(&S.full[sl]);   // the entries
        }
        __syncthreads();
        return;
    }
    if (w == PA_G) {   // the loader: chunk c into slot c % PA_NS once every token warp freed it
        int en = lane < PA_CB && lane < nblk ? list[lane] : 0;   // entries of the next chunk
        for (int c = 0; c < nch; c++) {
            const int sl = c % PA_NS, r0 = sl * 4 * PA_CB, b = (c + 1) * PA_CB + lane;
            int e[PA_CB];
#pragma unroll
            for (int j = 0; j < PA_CB; j++) e[j] = __shfl_sync(0xffffffff, en, j);
            en = lane < PA_CB && b < nblk ? list[b] : 0;
            if (c >= PA_NS) mbar_wait(&S.empty[sl], (c / PA_NS - 1) & 1);
#pragma unroll
            for (int j = 0; j < PA_CB; j++) {   // lane: 16 bytes of each K and V row
                const int o = c * PA_CB + j;
                if (lane == 0) S.ent[sl][j] = o < nblk ? e[j] : 0;
                const int k0 = o < nblk ? 4 * (e[j] & ((1 << PA_BB) - 1)) : nkey;
                const int64_t ofs = ((int64_t)k0 * 2 + kvh) * 256 + lane * 8;
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const int sz = k0 + r < nkey ? 16 : 0, row = r0 + 4 * j + r, pc = (lane ^ (row & 7)) * 8;
                    cp16(&S.k[row][pc], (const __nv_bfloat16 *)kvc.k + (sz ? ofs + r * 512 : 0), sz);
                    cp16(&S.v[row][pc], (const __nv_bfloat16 *)kvc.v + (sz ? ofs + r * 512 : 0), sz);
                }
            }
            mbar_cp_arrive(&S.full[sl]);
            __syncwarp();
            if (lane == 0) mbar_arrive(&S.full[sl]);   // the entries
        }
        __syncthreads();
        return;
    }
    // q^T as B fragments (dims 16 ks + 2 tq .., head g), bf16 of q / sqrt(256)
    uint32_t qh[16][2];
    {
        const float *qr = q + ((int64_t)(t0 + min(w, nt - 1)) * 16 + kvh * 8 + g) * 256 + 2 * tq;
#pragma unroll
        for (int ks = 0; ks < 16; ks++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                float2 x = *(const float2 *)(qr + 16 * ks + 8 * hf);
                qh[ks][hf] = pa_pack<FMT>(x.x * 0.0625f, x.y * 0.0625f);
            }
    }
    float acc[16][4];   // O^T: dims 16 i + g (+ 8), heads 2 tq, 2 tq + 1
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    float mrow[2] = {-1e30f, -1e30f}, lrow[2] = {0.f, 0.f};   // heads 2 tq, 2 tq + 1 (l: this lane's keys only)
    int qhd = 0, qn = 0, qold = 0, rel = 0;   // queue head, length, chunk of its oldest entry; chunks < rel freed
    // one group: the queue's first min(qn, 4) blocks as 16 keys (key k = 4 j + r: block j, key r)
    auto group = [&]() {
        const int m = min(qn, 4);
        auto ent = [&](int j) { return j < m ? S.wq[w][(qhd + j) & 15] : 0; };
        // ldmatrix rows of this lane: K (key 8 (mi & 1) + l % 8, dims + 8 (mi >> 1)), V (key 8 (mi >> 1) + l % 8, dims + 8 (mi & 1))
        const int mi = lane >> 3, kk = (lane & 7) + 8 * (mi & 1), kv = (lane & 7) + 8 * (mi >> 1);
        const int ek = ent(kk >> 2), ev = ent(kv >> 2);
        const int rk = (ek & 255) + (kk & 3), rv = (ev & 255) + (kv & 3);   // rows; 16-byte pieces swizzled by row & 7
        const __nv_bfloat16 *pk = S.k[rk], *pv = S.v[rv];
        float s[4][4] = {};   // k-steps 4 i + j into s[j]
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, pk + 8 * ((2 * ks + (mi >> 1)) ^ (rk & 7)));
            pa_mma<FMT>(s[ks & 3], a0, a1, a2, a3, qh[ks][0], qh[ks][1]);
        }
        // scores: c0 / c1 key g, c2 / c3 key g + 8; heads 2 tq, 2 tq + 1
        float sc[4];
        bool ok[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {   // key g + 8 u: block 2 u + g / 4, key g % 4
            int j = 2 * u + g / 4;
            ok[u] = j < m && 4 * (ent(j) >> 8) + (g & 3) < n;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) sc[i] = ok[i >> 1] ? (s[0][i] + s[1][i]) + (s[2][i] + s[3][i]) : -1e30f;
        float alpha[2];
        uint32_t pb[2];   // bf16 p of keys g, g + 8 (heads 2 tq, 2 tq + 1)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float mx = fmaxf(sc[h], sc[2 + h]);
            for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
            mx = fmaxf(mrow[h], mx);
            alpha[h] = __expf(mrow[h] - mx);
            mrow[h] = mx;
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            pb[u] = pa_pack<FMT>(ok[u] ? __expf(sc[2 * u] - mrow[0]) : 0.f, ok[u] ? __expf(sc[2 * u + 1] - mrow[1]) : 0.f);
            float2 pr = pa_unpack<FMT>(pb[u]);
            lrow[0] = (u ? lrow[0] : lrow[0] * alpha[0]) + pr.x;   // l of the rounded p
            lrow[1] = (u ? lrow[1] : lrow[1] * alpha[1]) + pr.y;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) { acc[i][0] *= alpha[0]; acc[i][1] *= alpha[1]; acc[i][2] *= alpha[0]; acc[i][3] *= alpha[1]; }
        // P^T as B fragments: rows (key g / g + 8, heads 2 tq ..) transposed to (head g, keys 2 tq ..)
        const uint32_t b0 = movm_t(pb[0]), b1 = movm_t(pb[1]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4_t(a0, a1, a2, a3, pv + 8 * ((2 * i + (mi & 1)) ^ (rv & 7)));
            pa_mma<FMT>(acc[i], a0, a1, a2, a3, b0, b1);
        }
        qhd = (qhd + m) & 15;
        qn -= m;
    };
    auto release = [&](int upto) {   // free the slots of chunks < upto
        __syncwarp();
        for (; rel < upto; rel++)
            if (lane == 0) mbar_arrive(&S.empty[rel % PA_NS]);
    };
    for (int c = 0; c < nch; c++) {
        // the loader refills the slot of chunk c - PA_NS for chunk c: blocks left from it go first
        if (qn > 0 && qold <= c - PA_NS) group();
        release(qn > 0 ? qold : c);
        mbar_wait(&S.full[c % PA_NS], (c / PA_NS) & 1);
        // this token's blocks of chunk c into its queue
        int b = c * PA_CB + lane, e = lane < PA_CB && b < nblk ? S.ent[c % PA_NS][lane] : 0;
        bool in = w < nt && ((e >> (PA_BB + w)) & 1);
        unsigned bal = __ballot_sync(0xffffffff, in);
        if (qn == 0) qold = c;
        if (in) S.wq[w][(qhd + qn + __popc(bal & ((1u << lane) - 1))) & 15] = ((c % PA_NS) * PA_CB + lane) * 4 | (e & ((1 << PA_BB) - 1)) << 8;
        qn += __popc(bal);
        __syncwarp();
        while (qn >= 4) { group(); qold = c; }
    }
    if (qn > 0) group();
    // l over the warp's keys; O / l into shared memory (over the ring)
#pragma unroll
    for (int h = 0; h < 2; h++)
        for (int o = 4; o < 32; o <<= 1) lrow[h] += __shfl_xor_sync(0xffffffff, lrow[h], o);
    __syncthreads();
    {
        float il[2] = {1.f / lrow[0], 1.f / lrow[1]};
#pragma unroll
        for (int i = 0; i < 16; i++)
#pragma unroll
            for (int r = 0; r < 4; r++) S.o[w][2 * tq + (r & 1)][16 * i + g + 8 * (r >> 1)] = acc[i][r] * il[r & 1];
    }
    __syncwarp();
    if (w >= nt) return;
    if (FMT == KV_Q4)
        for (int h = 0; h < 8; h++) {
            float v[8];
            for (int i = 0; i < 8; i++) v[i] = S.o[w][h][lane + 32 * i];
            warp_fwht256(v);
            for (int i = 0; i < 8; i++) S.o[w][h][lane + 32 * i] = v[i];
        }
    __syncwarp();
    const int t = t0 + w;
    for (int i = 0; i < 64; i++) {   // heads i / 8, 32 columns a step
        int h = i / 8, d = (i % 8) * 32 + lane, col = (kvh * 8 + h) * 256 + d;
        float v = S.o[w][h][d] * pf_sigm(qg[(int64_t)t * ATT_LD + (kvh * 8 + h) * 512 + 256 + d]);
        out[(int64_t)t * 4096 + col] = v;
        pf_quant32(v, xq, t, 4096, col);
    }
}
// ws: scratch of k_pf_attn_ws_bytes(T) (the blocks' lists)
extern "C" size_t k_pf_attn_ws_bytes(int T) { return (size_t)2 * ((T + PA_GQ - 1) / PA_GQ) * PA_LIST * 4; }
extern "C" void k_pf_attention(const float *q, KV c, int p0, const uint32_t *sel, int sw, int use_sel, const float *qg, void *ws, float *out,
                               QX xq, int T, cudaStream_t st) {
    static int init;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(pf_attn_k<KV_BF16>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PaSmem));
        cudaFuncSetAttribute(pf_attn_k<KV_I8>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PaSmem));
        cudaFuncSetAttribute(pf_attn_k<KV_Q4>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PaSmem));
    }
    auto k = c.fmt == KV_I8 ? pf_attn_k<KV_I8> : c.fmt == KV_Q4 ? pf_attn_k<KV_Q4> : pf_attn_k<KV_BF16>;
    const int G = c.fmt == KV_BF16 ? PA_G : PA_GQ;
    k<<<dim3((T + G - 1) / G, 2), WARP * (PA_G + 1), sizeof(PaSmem), st>>>(q, c, p0, T, sel, sw, use_sel, qg, (int *)ws, out, xq);
}

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connections over a chunk (as hc_norm_k / hc_mix_k, without the normalized copy xn: the mix rebuilds it from
// h and the per-stream norm factors rn). Block = token, 256 threads: warps 2s, 2s + 1 hold stream s, a lane 4
// consecutive columns of each 128; the int8 groups of 32 columns are 8 lanes.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void pf_quant4(const float *v, QX q, int64_t r, int cols, int c) {   // c: first of 4 columns
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    float d = mx / 127.f;
    int x[4], sum = 0;
    for (int i = 0; i < 4; i++) { x[i] = d > 0.f ? __float2int_rn(v[i] / d) : 0; sum += x[i]; }
    *(char4 *)(q.q + r * cols + c) = make_char4(x[0], x[1], x[2], x[3]);
    for (int o = 1; o < 4; o <<= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    if (q.s && (c & 15) == 0) q.s[r * (cols / 16) + c / 16] = d * (float)sum;   // (s may be NULL: no Q4_K reader)
    if ((c & 31) == 0) q.d[r * (cols / 32) + c / 32] = d;
}
// h += inject(o_prev) * y (y may be NULL; with ye (bf16): the MoE combine sigmoid(lg[256]) * y + sum_k wts[k] * ye[8t + k],
// in the order of hc_norm_k); rn = per-stream norm factors; xq = int8 of norm(h) * w (if xq.q).
// Deferred write: with yp, h is first += inject(op) * yp, the write a step before left out (hout = 0): the same
// operations in the same order as storing and reloading h, one write of h a layer fewer.
// h in fp16 (hin / hout = 1): the row keeps its fp32 stride and holds the 8192 values as halves in its first half,
// stream s scaled by 2^k (hs[t][s] = 2^-k, max |h_s| 2^k in [2^14, 2^15)) - half of this kernel's bytes. h is the
// prompt's transient residual (the decode path keeps fp32); the sums stay fp32, a store rounds to 11 bits. hout = 2
// writes fp32 (the reads before the writes: a row may change its format in place).
template <int hin, int hout>
__global__ void __launch_bounds__(256) pf_hc_norm_k(float *__restrict__ h, float *__restrict__ hs,
                                                    const float *__restrict__ y, const __nv_bfloat16 *__restrict__ ye,
                                                    const float *__restrict__ wts, const float *__restrict__ lg, const float *__restrict__ o,
                                                    const float *__restrict__ w, float *__restrict__ rn, QX xq, float eps,
                                                    const float *__restrict__ yp, const float *__restrict__ op) {
    __shared__ float ssum[8], smax[8];
    int t = blockIdx.x, wp = threadIdx.x / WARP, lane = threadIdx.x % WARP, s = wp / 2;
    float *hr = h + (int64_t)t * 8192;
    __half *h16 = (__half *)hr;
    float inj = y ? 2.f * pf_sigm(o[(int64_t)t * HC_O + HC_RANK + s] * 0.25f) : 0.f;
    float injp = yp ? 2.f * pf_sigm(op[(int64_t)t * HC_O + HC_RANK + s] * 0.25f) : 0.f;
    float gsh = ye ? pf_sigm(lg[(int64_t)t * 257 + 256]) : 1.f, wk[8], hsc = hin ? hs[(int64_t)t * 4 + s] : 1.f;
    if (ye)
        for (int k = 0; k < 8; k++) wk[k] = wts[(int64_t)t * 8 + k];
    float4 v[8];
    float ss = 0.f, mx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int c = (wp & 1) * 1024 + 128 * i + 4 * lane;   // column within the stream
        if (hin) {
            const uint2 u = *(const uint2 *)(h16 + s * 2048 + c);
            const float2 a = __half22float2(*(const __half2 *)&u.x), b = __half22float2(*(const __half2 *)&u.y);
            v[i] = make_float4(a.x * hsc, a.y * hsc, b.x * hsc, b.y * hsc);
        } else v[i] = *(const float4 *)(hr + s * 2048 + c);
        if (yp) {
            const float4 a = *(const float4 *)(yp + (int64_t)t * 2048 + c);
            v[i].x += injp * a.x; v[i].y += injp * a.y; v[i].z += injp * a.z; v[i].w += injp * a.w;
        }
        if (y) {
            float4 a = *(const float4 *)(y + (int64_t)t * 2048 + c);
            a.x *= gsh; a.y *= gsh; a.z *= gsh; a.w *= gsh;
            if (ye)
                for (int k = 0; k < 8; k++) {
                    const uint2 u = *(const uint2 *)(ye + ((int64_t)t * 8 + k) * 2048 + c);
                    const float2 e0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.x), e1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.y);
                    a.x += wk[k] * e0.x; a.y += wk[k] * e0.y; a.z += wk[k] * e1.x; a.w += wk[k] * e1.y;
                }
            v[i].x += inj * a.x; v[i].y += inj * a.y; v[i].z += inj * a.z; v[i].w += inj * a.w;
        }
        ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    ss = pf_warp_sum(ss);
    mx = pf_warp_max(mx);
    if (lane == 0) ssum[wp] = ss, smax[wp] = mx;
    __syncthreads();
    float r = rsqrtf((ssum[2 * s] + ssum[2 * s + 1]) / 2048 + eps);
    if (threadIdx.x < 4) rn[(int64_t)t * 4 + threadIdx.x] = rsqrtf((ssum[2 * threadIdx.x] + ssum[2 * threadIdx.x + 1]) / 2048 + eps);
    if (hout == 1) {
        int e;
        frexpf(fmaxf(smax[2 * s], smax[2 * s + 1]), &e);   // max < 2^e (e = 0 for 0)
        e = min(max(e, -100), 100);
        const float up = __int_as_float((127 + 15 - e) << 23);
        if (threadIdx.x % 64 == 0) hs[(int64_t)t * 4 + s] = __int_as_float((127 - 15 + e) << 23);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int c = (wp & 1) * 1024 + 128 * i + 4 * lane;
            __half2 a = __floats2half2_rn(v[i].x * up, v[i].y * up), b = __floats2half2_rn(v[i].z * up, v[i].w * up);
            *(uint2 *)(h16 + s * 2048 + c) = make_uint2(*(uint32_t *)&a, *(uint32_t *)&b);
        }
    } else if (hout == 2)
#pragma unroll
        for (int i = 0; i < 8; i++) *(float4 *)(hr + s * 2048 + (wp & 1) * 1024 + 128 * i + 4 * lane) = v[i];
    if (!xq.q) return;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int c = s * 2048 + (wp & 1) * 1024 + 128 * i + 4 * lane;
        float4 nw = *(const float4 *)(w + c);
        float x[4] = {v[i].x * r * nw.x, v[i].y * r * nw.y, v[i].z * r * nw.z, v[i].w * r * nw.w};
        pf_quant4(x, xq, t, 8192, c);
    }
}
// x = mean_s sigmoid(mix_s) * norm(h_s) * w_s, and its int8 copy. Block = token, 256 threads x 8 columns.
__global__ void __launch_bounds__(256) pf_hc_mix_k(const float *h, const float *rn, const float *w, const float *mix, float *x, QX xq) {
    int t = blockIdx.x;
    float r[4];
    for (int s = 0; s < 4; s++) r[s] = rn[(int64_t)t * 4 + s];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int c = 1024 * i + 4 * threadIdx.x;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; s++) {
            int64_t o = (int64_t)t * 8192 + s * 2048 + c;
            float4 hv = *(const float4 *)(h + o), mv = *(const float4 *)(mix + o), nw = *(const float4 *)(w + s * 2048 + c);
            a[0] += pf_sigm(mv.x) * (hv.x * r[s] * nw.x);
            a[1] += pf_sigm(mv.y) * (hv.y * r[s] * nw.y);
            a[2] += pf_sigm(mv.z) * (hv.z * r[s] * nw.z);
            a[3] += pf_sigm(mv.w) * (hv.w * r[s] * nw.w);
        }
        for (int k = 0; k < 4; k++) a[k] *= 1.f / HC;
        *(float4 *)(x + (int64_t)t * 2048 + c) = make_float4(a[0], a[1], a[2], a[3]);
        pf_quant4(a, xq, t, 2048, c);
    }
}
// hc up fused with the mix: mix = up . xq (Q8_0 [8192][256] against the int8 silu(o / 4), the products and order of
// pf_gemm_k), then x = mean_s sigmoid(mix_s) * xn_s with xn = norm(h) * w as its int8 copy (the hc down input), so
// neither mix nor h goes through memory again. Block = 32 columns c0 .., their weight rows (s * 2048 + c0 .. of the
// 4 streams) in shared memory in fragment order; each warp takes tiles of 16 tokens on its own (blockIdx.y * 8 + warp,
// + gridDim.y * 8, ..), tokens as the mma's rows: n-tile 4q + s holds stream s of the columns 8 (n / 2) + 2q + n % 2,
// so lane (g, t) ends up with all 4 streams of the columns 8t .. 8t + 7 of tokens g, g + 8 and makes x and its int8
// group (the lane quad) in registers. The tile's rows of oq and xn are loaded before the products.
#define PU_TM 16
struct PuSmem {
    uint2 wf[16][8][32];    // n-tile, block of 32, lane: the weight fragment
    float4 dw[16][8][4];    // n-tile, block of 32, t: the scales of the rows n = 2t, 2t + 1, and -PG_MAGIC_F times them
};
__device__ __forceinline__ int pu_row(int c0, int j, int n) { return (j & 3) * 2048 + c0 + 8 * (n >> 1) + 2 * (j >> 2) + (n & 1); }
__global__ void __launch_bounds__(256, 2) pf_hc_upmix_k(QW W, QX oq, QX nq, int T, float *x, QX xq) {
    extern __shared__ __align__(16) uint8_t pu_raw[];
    PuSmem &S = *(PuSmem *)pu_raw;
    const int c0 = blockIdx.x * 32, tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, g = lane >> 2, t = lane & 3;
    for (int i = tid; i < 16 * 8 * 32; i += 256) {
        const int j = i / 256, kb = i / 32 % 8, l = i % 32;
        S.wf[j][kb][l] = *(const uint2 *)((const int8_t *)W.w + (int64_t)pu_row(c0, j, l >> 2) * HC_RANK + 32 * kb + 8 * (l & 3));
    }
    for (int i = tid; i < 16 * 8 * 4; i += 256) {
        const int j = i / 32, kb = i / 4 % 8, tt = i % 4;
        const __half *d = (const __half *)W.s;
        const float d0 = __half2float(d[(int64_t)pu_row(c0, j, 2 * tt) * (HC_RANK / 32) + kb]);
        const float d1 = __half2float(d[(int64_t)pu_row(c0, j, 2 * tt + 1) * (HC_RANK / 32) + kb]);
        S.dw[j][kb][tt] = make_float4(d0, d1, d0 * -PG_MAGIC_F, d1 * -PG_MAGIC_F);
    }
    __syncthreads();
    for (int tile = blockIdx.y * 8 + w; tile * PU_TM < T; tile += gridDim.y * 8) {
        const int r[2] = {tile * PU_TM + g, tile * PU_TM + g + 8}, nx = (tile + gridDim.y * 8) * PU_TM + lane / 2;
        if (nx < T)   // the next tile's xn into L2 meanwhile (token lane / 2, streams lane % 2 and 2 + lane % 2)
            for (int s = lane & 1; s < 4; s += 2) asm volatile("prefetch.global.L2 [%0];" ::"l"(nq.q + (int64_t)nx * 8192 + s * 2048 + c0));
        uint32_t a[8][4];
        float dx[2][8], nd[2][4];
        uint2 nv[2][4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int64_t rr = min(r[h], T - 1);
#pragma unroll
            for (int kb = 0; kb < 8; kb++) {
                const uint2 v = *(const uint2 *)(oq.q + rr * HC_RANK + 32 * kb + 8 * t);
                a[kb][h] = v.x; a[kb][h + 2] = v.y;
            }
            const float4 d0 = *(const float4 *)(oq.d + rr * 8), d1 = *(const float4 *)(oq.d + rr * 8 + 4);
            dx[h][0] = d0.x; dx[h][1] = d0.y; dx[h][2] = d0.z; dx[h][3] = d0.w; dx[h][4] = d1.x; dx[h][5] = d1.y; dx[h][6] = d1.z; dx[h][7] = d1.w;
#pragma unroll
            for (int s = 0; s < 4; s++) nv[h][s] = *(const uint2 *)(nq.q + rr * 8192 + s * 2048 + c0 + 8 * t);
#pragma unroll
            for (int s = 0; s < 4; s++) nd[h][s] = nq.d[rr * 256 + s * 64 + c0 / 32];
        }
        float xo[2][8];   // x of tokens g, g + 8, columns 8t ..
#pragma unroll
        for (int q = 0; q < 4; q++) {
            float acc[4][4] = {};
#pragma unroll
            for (int kb = 0; kb < 8; kb++)
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    const uint2 b = S.wf[4 * q + s][kb][lane];
                    const float4 d = S.dw[4 * q + s][kb][t];
                    const float n0 = d.z, n1 = d.w;
                    int c[4];
                    pg_mma(c, a[kb], b.x, b.y);
                    acc[s][0] = fmaf(fmaf(__int_as_float(c[0]), d.x, n0), dx[0][kb], acc[s][0]);
                    acc[s][1] = fmaf(fmaf(__int_as_float(c[1]), d.y, n1), dx[0][kb], acc[s][1]);
                    acc[s][2] = fmaf(fmaf(__int_as_float(c[2]), d.x, n0), dx[1][kb], acc[s][2]);
                    acc[s][3] = fmaf(fmaf(__int_as_float(c[3]), d.y, n1), dx[1][kb], acc[s][3]);
                }
#pragma unroll
            for (int i = 0; i < 4; i++) {   // token g + 8 (i >> 1), column 8t + 2q + (i & 1)
                float v = 0.f;
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    const int k = 2 * q + (i & 1);
                    const float xn = (float)(int8_t)((k < 4 ? nv[i >> 1][s].x : nv[i >> 1][s].y) >> (8 * (k % 4))) * nd[i >> 1][s];
                    v += pf_sigm(acc[s][i]) * xn;
                }
                xo[i >> 1][2 * q + (i & 1)] = v * (1.f / HC);
            }
        }
        // the int8 copy as pf_quant32: group of 32 = the quad, sums of 16 = lane pairs
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float mx = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) mx = fmaxf(mx, fabsf(xo[h][k]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float d = mx / 127.f;
            int sum = 0;
            uint32_t pk[2] = {0, 0};
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int v = d > 0.f ? __float2int_rn(xo[h][k] / d) : 0;
                sum += v;
                pk[k / 4] |= (uint32_t)(v & 255) << (8 * (k % 4));
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            if (r[h] >= T) continue;
            const int64_t tt = r[h], c = c0 + 8 * t;
            *(uint2 *)(xq.q + tt * 2048 + c) = make_uint2(pk[0], pk[1]);
            if (!(t & 1)) xq.s[tt * 128 + c / 16] = d * (float)sum;
            if (!t) xq.d[tt * 64 + c / 32] = d;
            if (x) {
                *(float4 *)(x + tt * 2048 + c) = make_float4(xo[h][0], xo[h][1], xo[h][2], xo[h][3]);
                *(float4 *)(x + tt * 2048 + c + 4) = make_float4(xo[h][4], xo[h][5], xo[h][6], xo[h][7]);
            }
        }
    }
}
// 0: not this shape (the caller runs the up GEMM and k_pf_hc_mix)
// nq: the int8 xn (8192 columns); xq: x's int8 copy, apart from oq and nq; x may be NULL (only the int8 copy)
extern "C" int k_pf_hc_upmix_ok(QW up) { return up.type == QT_Q8_0 && up.rows == HC * 2048 && up.cols == HC_RANK; }
extern "C" int k_pf_hc_upmix(QW up, QX oq, QX nq, float *x, QX xq, int T, cudaStream_t st) {
    if (!k_pf_hc_upmix_ok(up)) return 0;
    static int slots;   // blocks resident at once
    if (!slots) {
        int sm, nb;
        cudaFuncSetAttribute(pf_hc_upmix_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PuSmem));
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pf_hc_upmix_k, 256, sizeof(PuSmem));
        slots = sm * nb;
    }
    // one wave: the token tiles spread evenly over the warps of a column range
    const int nb = (T + 8 * PU_TM - 1) / (8 * PU_TM), per = (nb + max(slots / 64, 1) - 1) / max(slots / 64, 1);
    pf_hc_upmix_k<<<dim3(2048 / 32, (nb + per - 1) / per), 256, sizeof(PuSmem), st>>>(up, oq, nq, T, x, xq);
    return 1;
}
extern "C" void k_pf_hc_norm(float *h, float *hs, int hin, int hout, const float *y, const void *ye, const float *wts, const float *lg,
                             const float *o_prev, const float *w, float *rn, QX xq, const float *yp, const float *op, int T, cudaStream_t st) {
    auto k = hin ? hout == 0 ? pf_hc_norm_k<1, 0> : hout == 1 ? pf_hc_norm_k<1, 1> : pf_hc_norm_k<1, 2>
                 : hout == 0 ? pf_hc_norm_k<0, 0> : hout == 1 ? pf_hc_norm_k<0, 1> : pf_hc_norm_k<0, 2>;
    k<<<T, 256, 0, st>>>(h, hs, y, (const __nv_bfloat16 *)ye, wts, lg, o_prev, w, rn, xq, RMS_EPS, yp, op);
}
extern "C" void k_pf_hc_mix(const float *h, const float *rn, const float *w, const float *mix, float *x, QX xq, int T, cudaStream_t st) {
    pf_hc_mix_k<<<T, 256, 0, st>>>(h, rn, w, mix, x, xq);
}

// ---------------------------------------------------------------------------------------------------------------
// BF16 matrices (PLE key / value, indexer q / k): bf16 tensor cores with x as two bf16 planes, hi = bf16(x) and lo =
// bf16(x - hi), so the products keep ~16 bits of x against the exact weights. Block = 128 rows x 64 tokens, K in
// steps of 32 through a two-stage cp.async ring; warps as in pf_gemm_k.
// ---------------------------------------------------------------------------------------------------------------
__global__ void pf_split_k(const float *x, int64_t ldx, int K, __nv_bfloat16 *xh, __nv_bfloat16 *xl) {
    int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float v = x[t * ldx + c];
    __nv_bfloat16 hi = __float2bfloat16(v);
    xh[(int64_t)t * K + c] = hi;
    xl[(int64_t)t * K + c] = __float2bfloat16(v - __bfloat162float(hi));
}
#define PB_BM 128
#define PB_BN 64
#define PB_RS 40   // bf16 row stride of a 32-wide stage (80 bytes: ldmatrix rows on distinct banks)
struct PbStage {
    __nv_bfloat16 w[PB_BM][PB_RS];
    __nv_bfloat16 x[2][PB_BN][PB_RS];
};
__global__ void __launch_bounds__(256) pf_gemm_bf16_k(const __nv_bfloat16 *W, int rows, int K, const __nv_bfloat16 *xh, const __nv_bfloat16 *xl,
                                                      int T, float *y, int64_t ldy) {
    extern __shared__ __align__(16) uint8_t pb_raw[];
    PbStage *sg = (PbStage *)pb_raw;
    const int r0 = blockIdx.x * 128, t0 = blockIdx.y * PB_BN, n = min(PB_BN, T - t0);
    const int tid = threadIdx.x, w = tid / WARP, lane = tid % WARP, g = lane >> 2, tq = lane & 3, wm = w & 3, wn = w >> 2;
    auto issue = [&](int ks, int slot) {
        PbStage &s = sg[slot];
        for (int i = tid; i < PB_BM * 4 + 2 * PB_BN * 4; i += 256) {
            if (i < PB_BM * 4) {
                int r = i / 4, c = i % 4;
                cp16(&s.w[r][c * 8], W + (int64_t)min(r0 + r, rows - 1) * K + ks * 32 + c * 8, 16);
            } else {
                int j = i - PB_BM * 4, pl = j / (PB_BN * 4), r = (j / 4) % PB_BN, c = j % 4;
                cp16(&s.x[pl][r][c * 8], (pl ? xl : xh) + (int64_t)(t0 + min(r, n - 1)) * K + ks * 32 + c * 8, r < n ? 16 : 0);
            }
        }
    };
    float acc[2][4][4] = {};
    const int nks = K / 32;
    issue(0, 0);
    cp_commit();
    for (int ks = 0; ks < nks; ks++) {
        if (ks + 1 < nks) issue(ks + 1, (ks + 1) & 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        const PbStage &s = sg[ks & 1];
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
                ldsm_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &s.w[wm * 32 + mt * 16 + lane % 16][16 * kk + (lane / 16) * 8]);
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int pl = 0; pl < 2; pl++) {
                    uint32_t b0, b1;
                    ldsm_x2(b0, b1, &s.x[pl][wn * 32 + nt * 8 + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) mma_bf16(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int r = r0 + wm * 32 + mt * 16 + g + (i >> 1) * 8, tk = wn * 32 + nt * 8 + 2 * tq + (i & 1);
                if (r < rows && tk < n) y[(int64_t)(t0 + tk) * ldy + r] = acc[mt][nt][i];
            }
}
// y[T][ldy] = W (bf16 [rows][K]) . x (fp32 [T][ldx]); xs: scratch of 2 * T * K bf16
extern "C" void k_pf_gemm_bf16(QW W, const float *x, int64_t ldx, void *xs, int T, float *y, int64_t ldy, cudaStream_t st) {
    static int init;
    if (!init) {
        init = 1;
        cudaFuncSetAttribute(pf_gemm_bf16_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * sizeof(PbStage));
    }
    __nv_bfloat16 *xh = (__nv_bfloat16 *)xs, *xl = xh + (int64_t)T * W.cols;
    pf_split_k<<<dim3((W.cols + 255) / 256, T), 256, 0, st>>>(x, ldx, W.cols, xh, xl);
    pf_gemm_bf16_k<<<dim3((W.rows + 127) / 128, (T + PB_BN - 1) / PB_BN), 256, 2 * sizeof(PbStage), st>>>(
        (const __nv_bfloat16 *)W.w, W.rows, W.cols, xh, xl, T, y, ldy);
}

// *p = v in stream order (a launch argument, so the host value need not outlive the call)
__global__ void pf_set_k(int *p, int v) { *p = v; }
extern "C" void k_pf_set(int *p, int v, cudaStream_t st) { pf_set_k<<<1, 1, 0, st>>>(p, v); }
