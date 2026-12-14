// Shared declarations between the C host code (jade.h and the host modules) and the CUDA kernels (kernels.cu for the
// decode window, prefill_kernels.cu for the batched prompt path, drafter_kernels.cu for the DFlash2 drafter).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#define HIDDEN 2048
#define HC 4            // hyper-connection streams
#define HC_RANK 256
#define HC_O 260        // down (256) + inject (4)
#define RMS_EPS 1e-6f
#define ROPE_DIM 64
#define HC_TMAX 8       // widest window of the one-launch hyper-connection step (k_hc_step)
#define MAXT 16         // max rows in one window (verify width / prefill chunk)
#define MAXG (MAXT * 8) // max distinct experts in a window
#define DN_LD 12352     // DeltaNet in-projection row: qkvz 12288 + beta/alpha 64
#define ATT_LD 9216     // attention in-projection row: q+gate 8192 + k 512 + v 512
#define IDX_TOP 512     // QSA: blocks kept per query (2048 tokens / 4)
#define CTX_DEFAULT 262144   // context limit unless QWEN4_MAX_CTX sets another (sizes the caches at load)
#define CTX_LIMIT (2047 * 1024)   // largest QWEN4_MAX_CTX (idx_select_k counts a rank's blocks in 16 bits)
#define IK_RING 64      // raw indexer keys kept, by position mod IK_RING: only the open block's earlier rows are read
#define DF_RING 16384   // drafter K/V ring (positions mod DF_RING)
#define DF_WIN 2048     // drafter attention window: a draft at position p reads the keys p - DF_WIN + 1 .. p

// K/V cache formats (QWEN4_KV, by default from the context limit): bf16; int8 with an fp16 scale per 64; 4-bit
// (q4_0 codes with an fp16 scale per 32) of K and V rotated by the 256-point Hadamard transform (q is rotated
// alike, and the attention output back)
enum { KV_BF16, KV_I8, KV_Q4 };
typedef struct {
    int fmt;
    void *k, *v;         // codes [ctx][2 kv heads][256 dims]: bf16 | int8 | nibbles (32 bits for dims 8i..: see kv_cvt16)
    uint16_t *ks, *vs;   // fp16 scales [ctx][2][256 / KV_GROUP(fmt)] (quantized formats)
} KV;
#define KV_GROUP(f) ((f) == KV_I8 ? 64 : 32)

enum { QT_Q8_0, QT_Q4_K, QT_Q5_K, QT_Q6_K, QT_BF16, QT_F32, QT_Q4D };   // QT_Q4D: drafter only (k_df_gemv4)
enum { XM_NONE, XM_SWIGLU, XM_SILU4 };   // activation transform applied while reading x

// A weight matrix on the GPU: [experts * rows][cols]. Q8_0 and Q6_K are stored as aligned planes:
//   Q8_0: w = int8 codes [rows][cols], s = fp16 scale per 32
//   Q6_K: w = low nibbles [rows][cols/2], s = high bits [rows][cols/4], s2 = int8 scale per 16, s3 = fp16 d per 256
typedef struct {
    int type, rows, cols;
    const uint8_t *w, *s, *s2, *s3;
    int rowq;   // Q8_0 whose blocks share one scale a row (k_pf_rowq_w): the prefill GEMM takes the whole K in int32
} QW;

// Work list for a gemv launch: group g multiplies matrix `expert[g]` with input rows in_row[g][i] into out_row[g][i].
// Dense matmuls use a single group with the identity pairs.
typedef struct {
    int n_groups;
    int expert[MAXG];
    int np[MAXG];
    short in_row[MAXG][MAXT];
    short out_row[MAXG][MAXT];
} Plan;

// GEMV options. static_plan: the plan is not written by an earlier kernel (dense matmuls), so the CTA may prefetch its
// weights before waiting for the previous kernel. counter set (zeroed device int; F32 router only): the last CTA
// routes the tokens into gu/down/wts.
typedef struct {
    int static_plan;
    unsigned *counter;
    Plan *gu, *down;
    float *wts;
} GemvOpt;

// int8-quantized activations [rows][cols]: q codes, d = scale per 32 columns, s = d * sum(q) per 16 columns
typedef struct {
    int8_t *q;
    float *d, *s;
} QX;

// everything commit() touches: conv histories (8192 channels, len rows, fed from rows[ld]) and DeltaNet states
#define MAX_COMMIT 32
typedef struct {
    int n_conv, n_dn;
    float *hist[MAX_COMMIT];
    const float *rows[MAX_COMMIT];
    int ld[MAX_COMMIT], len[MAX_COMMIT];
    float *S[MAX_COMMIT];
    const float *rec[MAX_COMMIT];
} CommitTab;

// sampling parameters of the running request (device memory, read by the window graphs): temp <= 0 is greedy
typedef struct {
    float temp, top_p;
    int top_k;
    unsigned long long seed;
} SampleP;

// prefill (prefill_kernels.cu): a GEMM tile of up to k_pf_tile_rows() token rows of one expert, rows [start, start + n) of the
// pair lists (xmap / ymap: input / output row of each pair)
typedef struct {
    int expert, start, n;
} PfTile;
#define PF_MAXT 16384   // max tokens in one prefill chunk

typedef struct {
    long long mult[3];
    long long size[16];
    long long offset[16];
    long long eos;
} PleHash;

#ifdef __cplusplus
extern "C" {
#endif
void k_repack_q8_0(const uint8_t *src, int8_t *qs, void *d, int64_t nblocks, cudaStream_t st);
void k_repack_q6_k(const uint8_t *src, uint8_t *ql, uint8_t *qh, int8_t *sc, void *d, int64_t nblocks, cudaStream_t st);
void k_gemv(QW W, const Plan *plan, int ngroups, int np, int mode, const float *x, int64_t ldx, QX xq, float *y, int64_t ldy, int acc,
            GemvOpt ep, cudaStream_t st);
int k_gemv2(QW A, const Plan *pa, int nga, float *ya, int64_t ldya, QW B, const Plan *pb, int ngb, float *yb, int64_t ldyb,
            int np, QX xq, cudaStream_t st);
void k_quant_x(const float *x, int64_t ldx, int mode, int rows, int cols, QX out, cudaStream_t st);
void k_set_table_types(int embed_is_q8, int ple_is_q8);   // token / PLE tables: IQ4_NL (0) or Q8_0 (1)
void k_embed(const uint8_t *table, const int *tokens, const int *pos, float *h, int T, cudaStream_t st);
void k_img_embed(const void *src, float *h, int n, cudaStream_t st);
void k_hc_write_norm(float *h, const float *y, const float *o_prev, const float *w, float *xn, QX xq, int T, cudaStream_t st);
void k_hc_write_norm_moe(float *h, const float *sh, const float *ye, const float *wts, const float *logits,
                         const float *o_prev, const float *w, float *xn, QX xq, int T, cudaStream_t st);
int k_hc_step(const float *h_in, float *h_out, const float *y, const float *ye, const float *wts, const float *logits,
               const float *o_prev, const float *nw, QW down, QW up, float *o, float *x, QX xq, float *ws, unsigned *cnt, int T,
               cudaStream_t st);
void k_hc_up_mix(QW up, const float *o, const float *xn, const float *h, const float *rn, const float *nw, float *x,
                 QX xq, int T, cudaStream_t st);
void k_hc_mix(const float *xn, const float *mix, float *x, QX xq, int T, cudaStream_t st);
void k_dn_window(const float *qkvz, const float *ba, const float *conv_w, const float *conv_hist, const float *A,
                 const float *dt_bias, const float *norm_w, float *S, float *rec, float *out, QX xq, int T, int write_state, cudaStream_t st);
void k_dn_window_ref(const float *qkvz, const float *ba, const float *conv_w, const float *conv_hist, const float *A,
                     const float *dt_bias, const float *norm_w, float *S, float *rec, float *out, QX xq, int T, int write_state, cudaStream_t st);
void k_conv_shift(float *hist, int len, const float *rows, int64_t ld, int ch, const int *n_keep, cudaStream_t st);
void k_attn_prep(const float *qg, const float *kv, const float *iqk, const float *q_norm, const float *k_norm,
                 const float *iq_norm, const float *ik_norm, const int *pos, const float *rope_cs, float *qout, float *iqout,
                 KV c, void *ikc, void *bkc, int ring, int T, cudaStream_t st);
void k_ikc_tail(const float *iqk, void *ikc, int p0, int T, cudaStream_t st);
int k_nsm(void);         // SMs of device 0 (170 on the RTX 5090, 188 on the RTX PRO 6000): sizes grid caps
int k_idx_maxgrid(void);  // the indexer score kernel's grid cap: 4 blocks per SM
void k_indexer(const float *iq, const void *bkc, const int *pos, float *score, int64_t lds, uint32_t *sel, int sw, int T, int max_blocks,
               cudaStream_t st);
void k_attention(const float *q, KV c, const int *pos, const uint32_t *sel, int sw, int use_sel, float *part, const float *qg, float *out,
                 QX xq, int T, cudaStream_t st);
int k_moe_gu(QW A, QW B, const Plan *plan, QX xq, float *gu, int T, cudaStream_t st);
int k_moe_dn(QW A, QW B, const Plan *plan, QX xq, float *ye, float *sh, int T, cudaStream_t st);
void k_sample(const float *logits, int vocab, int *out, int T, const SampleP *sp, const int *pos, cudaStream_t st);
void k_moe_route(const float *logits, int T, Plan *gu, Plan *down, float *wts, cudaStream_t st);
void k_ple_embed(const int *tokens, const int *pos, const uint8_t *table, PleHash hs, float *emb, int T, cudaStream_t st);
void k_ple_mix(float *h, const float *key, const float *value, const float *nk, const float *nq, const float *nc,
               const float *hist, const float *conv_w, float *val, float *vn, int T, cudaStream_t st);
void k_argmax(const float *logits, int vocab, int *out, int T, cudaStream_t st);
void k_commit(const CommitTab *tab, int replay, const int *n_keep, int *pos, cudaStream_t st);
void k_stamp(unsigned long long *t, int i, cudaStream_t st);
// prefill_kernels.cu
int k_pf_gemm_ok(QW W);
void k_pf_gemm_init(void);
void k_pf_gemm_prep(QW W, int grouped, int sw, int nz, cudaStream_t st);
void k_pf_rowq_w(QW *W, cudaStream_t st);
int k_pf_gemm_h(QW W, int T, QX xq, void *y, int64_t ldy, cudaStream_t st);
void k_pf_f2h(const float *x, int64_t ldx, void *y, int64_t ldy, int rows, int cols, cudaStream_t st);
int k_pf_moe_down(QW W, int T, const PfTile *tiles, const int *ntiles, int max_tiles, const int *ymap, QX xq, void *ye, cudaStream_t st);
void k_pf_bf2f(const void *x, float *y, int64_t n, cudaStream_t st);
int k_pf_gemm(QW W, int T, const PfTile *tiles, const int *ntiles, int max_tiles, const int *xmap, const int *ymap, QX xq,
              float *y, int64_t ldy, cudaStream_t st);
int k_pf_gemm_swiglu(QW W, int T, const PfTile *tiles, const int *ntiles, int max_tiles, const int *xmap, QX xq, QX hq,
                     int64_t hrow0, cudaStream_t st);
void k_pf_gemm_bf16(QW W, const float *x, int64_t ldx, void *xs, int T, float *y, int64_t ldy, cudaStream_t st);
void k_pf_hc_norm(float *h, float *hs, int hin, int hout, const float *y, const void *ye, const float *wts, const float *lg,
                  const float *o_prev, const float *w, float *rn, QX xq, const float *yp, const float *op, int T, cudaStream_t st);
void k_pf_hc_mix(const float *h, const float *rn, const float *w, const float *mix, float *x, QX xq, int T, cudaStream_t st);
int k_pf_hc_upmix(QW up, QX oq, QX nq, float *x, QX xq, int T, cudaStream_t st);
int k_pf_hc_upmix_ok(QW up);
int k_pf_tile_rows(void);
void k_pf_gemm_splitk(QW W, int T, QX xq, float *ws, int nz, float *y, int64_t ldy, cudaStream_t st);
void k_pf_route(const float *logits, int T, int *eid, float *wts, int *cnt, int *off, int *fill, PfTile *tiles, int *ntiles,
                int *xmap, int *ymap, cudaStream_t st);
void k_pf_dn_scan(const void *qkvz, const float *conv_w, const float *conv_hist, const float *A, const float *dt_bias, const float *norm_w,
                  void *qkv, float *gb, void *wm, float *S, float *out, QX xq, int T, cudaStream_t st);
void k_pf_dn_conv_shift(float *hist, const void *qkvz, int T, cudaStream_t st);
size_t k_pf_cbuf_bytes(int max_ctx);
void k_pf_indexer(const float *iq, const void *bkc, float *score, int64_t score_n, void *cbuf, uint32_t *sel, int sw, int p0, int T,
                  cudaStream_t st);
size_t k_pf_attn_ws_bytes(int T);
void k_pf_attention(const float *q, KV c, int p0, const uint32_t *sel, int sw, int use_sel, const float *qg, void *ws, float *out, QX xq,
                    int T, cudaStream_t st);
void k_add_pos(int *pos, const int *n, cudaStream_t st);
void k_pf_set(int *p, int v, cudaStream_t st);
#ifdef __cplusplus
}
#endif

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
// 8 cached dims c8 * 8 .. c8 * 8 + 7 of K or V row `row` (= position * 2 + kv head): the codes and their scale
// (kv_raw), then as 8 bf16 (kv_cvt); kv_ld8 = both
template <int FMT>
__device__ __forceinline__ void kv_raw(const void *codes, const uint16_t *sc, int64_t row, int c8, uint2 &q, uint16_t &d) {
    if (FMT == KV_I8) {
        q = __ldg((const uint2 *)((const int8_t *)codes + row * 256 + c8 * 8));
        d = __ldg(sc + row * 4 + c8 / 8);
    } else {
        q.x = __ldg((const uint32_t *)codes + row * 32 + c8);
        d = __ldg(sc + row * 8 + c8 / 4);
    }
}
// as 8 fp16 (each pair: 1024 + code in the mantissa, by byte permute or mask, minus the offset, times the scale). A 4-bit
// word holds the even dims' codes in its low 16 bits and the odd ones' in the high 16 (nibble i: dims 2i, 2i + 1 by mask)
template <int FMT>
__device__ __forceinline__ uint4 kv_cvt16(uint2 q, uint16_t d16) {
    const __half2 d = __half2half2(__ushort_as_half(d16));
    uint32_t h[4];
    if (FMT == KV_I8) {
        const uint32_t x = q.x ^ 0x80808080u, y = q.y ^ 0x80808080u;   // code + 128
        h[0] = __byte_perm(x, 0x64646464u, 0x5140); h[1] = __byte_perm(x, 0x64646464u, 0x7362);
        h[2] = __byte_perm(y, 0x64646464u, 0x5140); h[3] = __byte_perm(y, 0x64646464u, 0x7362);
    } else
        for (int i = 0; i < 4; i++) h[i] = (q.x >> (4 * i) & 0x000f000fu) | 0x64006400u;
    const __half2 off = __float2half2_rn(FMT == KV_I8 ? 1152.f : 1032.f);
    uint4 r;
    uint32_t *u = (uint32_t *)&r;
    for (int i = 0; i < 4; i++) {
        __half2 v = __hmul2(__hsub2(*(__half2 *)&h[i], off), d);
        u[i] = *(uint32_t *)&v;
    }
    return r;
}
// as 8 bf16 (through fp16: the same values as the prompt path's fp16 rows, rounded to bf16)
template <int FMT>
__device__ __forceinline__ uint4 kv_cvt(uint2 q, uint16_t d16) {
    uint4 h = kv_cvt16<FMT>(q, d16), r;
    const __half2 *hp = (const __half2 *)&h;
    uint32_t *u = (uint32_t *)&r;
    for (int i = 0; i < 4; i++) {
        __nv_bfloat162 b = __float22bfloat162_rn(__half22float2(hp[i]));
        u[i] = *(uint32_t *)&b;
    }
    return r;
}
template <int FMT>
__device__ __forceinline__ uint4 kv_ld8(const void *codes, const uint16_t *sc, int64_t row, int c8) {
    if (FMT == KV_BF16) return *(const uint4 *)((const __nv_bfloat16 *)codes + row * 256 + c8 * 8);
    uint2 q;
    uint16_t d;
    kv_raw<FMT>(codes, sc, row, c8, q, d);
    return kv_cvt<FMT>(q, d);
}
// orthonormal 256-point Walsh-Hadamard transform (its own inverse) of a row held by one warp: v[i] = element lane + 32 i
__device__ __forceinline__ void warp_fwht256(float *v) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float o = __shfl_xor_sync(0xffffffff, v[i], h);
            v[i] = lane & h ? o - v[i] : v[i] + o;
        }
#pragma unroll
    for (int s = 1; s < 8; s <<= 1)
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (!(i & s)) {
                float a = v[i], b = v[i + s];
                v[i] = a + b;
                v[i + s] = a - b;
            }
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] *= 0.0625f;
}
#endif
