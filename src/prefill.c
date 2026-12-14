// prefill.c - the batched prompt path (kernels in prefill_kernels.cu).
// ---------------------------------------------------------------------------------------------------------------
// Batched prefill: the prompt in chunks of up to pf_chunk tokens. Every matmul is a tensor-core GEMM over
// the chunk (the MoE grouped by expert), DeltaNet runs the whole chunk in two launches, and every state is written
// once: caches and DeltaNet states by the layers, conv / PLE rows and pos after the chunk (no commit replay).
// QWEN4_PREFILL=0 keeps the MAXT-row windows of step(); QWEN4_PF_CHUNK sets the chunk size.
//
// Two lanes (streams) take the chunks in turn, so chunk c + 1's latency-bound layers (DeltaNet scan, hc steps) run
// beside chunk c's GEMMs; each lane's layer l waits only for the other lane's layer l (events), and every kernel
// computes exactly what it would alone, so the lanes change timing, never values. The lanes' buffers alias wherever
// lifetimes allow (the DeltaNet scratch holds the attention's q rows and bitmaps, the PLE reuses MoE rows), which is
// what makes two 8192-token lanes fit beside the weights. The residual h is fp16 between the hc steps (half the bytes
// of the hc norm's reads). Results depend on where chunks start and end, so prefix checkpoints record the cuts that
// produced them (serve.c, kv_at).
//
// Long contexts: the K/V cache format follows QWEN4_MAX_CTX (bf16 up to 256K, int8 with an fp16 scale per 64 up to
// 512K, Hadamard-rotated 4-bit beyond; kernels.h), and past 512K the chunk drops to 4096 so two lanes still fit.
// ---------------------------------------------------------------------------------------------------------------
#include <string.h>

#include "jade.h"

typedef struct Pf {
    int n;              // chunk tokens at most
    int max_tiles;      // GEMM tiles of a grouped MoE product at most
    int p0;             // first position of the last chunk
    int dr0;            // first row of the chunk whose drafter context is computed (T: none)
    cudaStream_t st;    // the lane's stream
    cudaEvent_t ev[NLAYER + 1];   // layer l's state (caches, DeltaNet state and conv rows) written by the lane's chunk; [NLAYER]: PLE rows
    int *pos;           // device position of the lane's chunk
    int *dpos;          // ... of its row dr0
    float *h, *hs, *rn, *o[2], *mix, *x, *qkvz, *gb, *out, *y, *mlog, *wts, *gu, *sh, *qbuf, *iqbuf, *iqk, *taps, *kvb;
    void *ye;   // MoE down rows t*8 + k (bf16); fp32 scratch between the hc norm and the MoE
    int h16;    // h in fp16 from layer 1's mixer step to the last layer (k_pf_hc_norm; hs: the rows' scales)
    int *eid, *xmap, *ymap, *cnt, *off, *fill, *ntiles, *tdev, *pdev;
    float *score;        // indexer: scores (score_n floats: rows of the widest score row at a time)
    int64_t score_n;
    void *cbuf;          // indexer: candidate lists of the long-context path (k_pf_indexer)
    uint32_t *sel;       // indexer: selected blocks per row [selr][sw]
    int selr;            // rows the indexer and the attention take at a time (n, or PF_SELR at long contexts)
    PfTile *tiles;
    void *dqkv, *dwm;   // DeltaNet: fp16 q | k | v rows; W, M, T of the delta-rule blocks
    QX xq;   // int8 copy of the next matmul's input (widest: the hc step's x, xn and o rows, 10496 columns)
    QX hq;   // int8 MoE hidden rows: the routed pairs in tile order, then the shared expert's T rows (512 columns)
    void *xb;   // bf16 hi / lo planes of a BF16 matmul's input (n x 2048 of each; wider K in fewer rows a call)
} Pf;
#define PF_SCORES (1 << 24)   // indexer scores at a time (64 MB)
#define PF_SELR 2046   // rows of a sub-batch when the bitmaps do not fit the DeltaNet scratch (a multiple of the 11 tokens of
                       // a bf16 prompt attention block: the same blocks as one call)
// chunks in flight (QWEN4_PF_LANES, 1 or 2)
static int pf_lanes(void) {
    static int v = -1;
    if (v < 0) v = getenv("QWEN4_PF_LANES") && atoi(getenv("QWEN4_PF_LANES")) == 1 ? 1 : 2;
    return v;
}
// approximate VRAM bytes of pf_alloc() for `chunk` tokens per lane
size_t pf_bytes(int max_ctx, int chunk, int use_df) {
    size_t per_tok = (size_t)(use_df ? 248000 : 207000);
    size_t sw = (size_t)max_ctx / 128;
    size_t sel = 16 * 256 + 4 * 128 + 640 + sw <= 8192 ? 0 : (size_t)(chunk < PF_SELR ? chunk : PF_SELR) * sw * 4;
    size_t lane = (size_t)chunk * per_tok + (68ULL << 20) + sel + k_pf_cbuf_bytes(max_ctx);
    return (size_t)pf_lanes() * lane + (32ULL << 20);
}
// tokens a chunk (QWEN4_PF_CHUNK; by default 8192, and 4096 past a context limit of 524288 or when physical free VRAM
// cannot hold two 8192-token lanes beside the loaded caches and --serve checkpoints)
int pf_chunk(const Model *m) {
    static int v = -1;
    if (v < 0) {
        if (getenv("QWEN4_PF_CHUNK")) {
            v = atoi(getenv("QWEN4_PF_CHUNK"));
        } else {
            int v0 = m->max_ctx > 524288 ? 4096 : 8192;
            v = v0;
            size_t free_b = gpu_free_bytes();
            size_t post = (m->serve ? ((496ULL + (m->df ? 120ULL : 0)) << 20) : 0) + (448ULL << 20);
            while (v > 2048 && pf_bytes(m->max_ctx, v, m->df != NULL) + post > free_b) v /= 2;
            if (v != v0)
                fprintf(stderr, "VRAM %.1f GiB free: prefill chunk %d -> %d (set QWEN4_PF_CHUNK to override)\n",
                        free_b / 1073741824.0, v0, v);
        }
        if (v > PF_MAXT) v = PF_MAXT;
        if (v < 2 * MAXT) v = 2 * MAXT;
    }
    return v;
}
// whether the batched path covers this model's weight types (else prompts take step())
int pf_supported(Model *m) {
    static int v = -1;
    if (v >= 0) return v;
    v = !getenv("QWEN4_PREFILL") || atoi(getenv("QWEN4_PREFILL"));
    for (int l = 0; l < NLAYER && v; l++) {
        Layer *L = &m->L[l];
        if (L->gate.type != QT_Q4_K && L->gate.type != QT_Q8_0) v = 0;
        if (L->down.type != QT_Q4_K && L->down.type != QT_Q8_0) v = 0;
    }
    if (!m->int8) v = 0;
    return v;
}
// one lane's buffers. Sized for this model's paths: the fallbacks' scratch (fp32 gate/up rows, hc up rows, fp32
// qkvz rows) only when a layer takes them.
static Pf *pf_lane_alloc(Model *m, int n) {
    Pf *F = calloc(1, sizeof(Pf));
    size_t f = 4;
    int swiglu = 1, h16 = 1, upmix = 1;
    for (int l = 0; l < NLAYER; l++) {
        Layer *L = &m->L[l];
        if (!k_pf_gemm_ok(L->sh_gate) || L->sh_gate.rows % 256) swiglu = 0;   // as k_pf_gemm_swiglu
        if (L->recurrent && !k_pf_gemm_ok(L->qkvz)) h16 = 0;
        for (int i = 0; i < 2; i++) upmix &= k_pf_hc_upmix_ok(L->hc_up[i]);
    }
    F->n = n;
    F->max_tiles = n * 8 / k_pf_tile_rows() + 256;
    // mix: the hc down's split-K partials (4 x HC_O a row), else the hc up rows
    // h in fp16 between the hc steps only with the fused mix everywhere (the unfused one reads h)
    F->h = dalloc(n * 8192 * f); F->hs = dalloc(n * 4 * f); F->h16 = upmix;
    F->rn = dalloc(n * 4 * f); F->mix = dalloc(n * (upmix ? 4 * HC_O : 8192) * f);
    F->o[0] = dalloc(n * HC_O * f); F->o[1] = dalloc(n * HC_O * f);
    F->x = dalloc(n * 2048 * f); F->y = dalloc(n * 2048 * f); F->sh = dalloc(n * 2048 * f);
    // qkvz: DeltaNet fp16 rows (DN_LD), the attention's fp32 q | gate | k | v rows (ATT_LD), the PLE's 8192-wide fp32 rows
    F->qkvz = dalloc((size_t)n * (ATT_LD > 8192 ? ATT_LD : 8192) * f);
    size_t n64 = (n + 63) / 64 * 64;   // DeltaNet blocks of 64 tokens
    F->dqkv = dalloc(n64 * 8192 * 4); F->dwm = (char *)F->dqkv + n64 * 8192 * 2; F->gb = dalloc(n64 * 64 * f);   // one block: PLE scratch
    // the DeltaNet scratch dqkv is free in attention layers and the MoE: the attention's q / indexer rows and the
    // selected blocks there, the bf16 planes of a BF16 matmul's input (router, PLE) beside the MoE
    float *dfree = F->dqkv;
    F->qbuf = dfree; dfree += n * 16 * 256; F->iqbuf = dfree; dfree += n * 4 * 128; F->iqk = dfree; dfree += n * 640;
    if (16 * 256 + 4 * 128 + 640 + m->sw <= 8192) {   // n x sw words beside them (contexts up to 376K)
        F->sel = (uint32_t *)dfree;
        F->selr = n;
    } else {   // else their own buffer, for sub-batches of PF_SELR rows
        F->selr = n < PF_SELR ? n : PF_SELR;
        F->sel = dalloc((size_t)F->selr * m->sw * 4);
    }
    F->xb = F->dqkv;
    F->out = dalloc(n * 4096 * f);
    F->mlog = dalloc(n * 257 * f); F->wts = dalloc(n * 8 * f);
    if (!swiglu) F->gu = dalloc((size_t)n * 9 * 1024 * f);
    F->ye = dalloc((size_t)n * (h16 ? 8 * 2048 * 2 : DN_LD * f));   // bf16 rows (also the PLE key: 8192 fp32 a row)
    if (m->df) F->taps = dalloc((size_t)n * 5 * 2048 * f);
    F->kvb = dalloc(n * 512 * f);
    F->eid = dalloc(n * 8 * 4); F->xmap = dalloc(n * 8 * 4); F->ymap = dalloc(n * 8 * 4);
    F->cnt = dalloc(256 * 4); F->off = dalloc(256 * 4); F->fill = dalloc(256 * 4); F->ntiles = dalloc(4); F->tdev = dalloc(4); F->pdev = dalloc(4);
    size_t aws = k_pf_attn_ws_bytes(n);   // also k_pf_attention's scratch
    F->score_n = PF_SCORES;
    if (k_pf_cbuf_bytes(m->max_ctx)) F->cbuf = dalloc(k_pf_cbuf_bytes(m->max_ctx));
    F->score = dalloc(aws > (size_t)F->score_n * f ? aws : (size_t)F->score_n * f);
    F->tiles = dalloc(F->max_tiles * sizeof(PfTile));
    F->xq.q = dalloc((size_t)n * 10496); F->xq.d = dalloc((size_t)n * 10496 / 32 * 4); F->xq.s = dalloc((size_t)n * 10496 / 16 * 4);
    F->hq.q = dalloc((size_t)n * 9 * 512); F->hq.d = dalloc((size_t)n * 9 * 512 / 32 * 4); F->hq.s = dalloc((size_t)n * 9 * 512 / 16 * 4);
    F->pos = dalloc(4); F->dpos = dalloc(4);
    CK(cudaStreamCreateWithFlags(&F->st, cudaStreamNonBlocking));
    for (int l = 0; l <= NLAYER; l++) CK(cudaEventCreateWithFlags(&F->ev[l], cudaEventDisableTiming));
    return F;
}
void pf_alloc(Model *m) {
    int n = pf_chunk(m);
    for (int i = 0; i < pf_lanes(); i++) m->pfl[i] = pf_lane_alloc(m, n);
    m->pf = m->pfl[0];
    k_pf_gemm_init();
    // the dense Q8_0 matrices of the prompt GEMMs to one scale a row (whole-K int32 products; x likewise at each GEMM);
    // not hc down (per-row x over its 4 x 2048 columns costs PPL). The GEMMs' weight descriptors.
    for (int l = 0; l < NLAYER; l++) {
        Layer *L = &m->L[l];
        QW *rq[] = {&L->qkvz, &L->ssm_out, &L->wq, &L->wo, &L->router, &L->sh_gate, &L->sh_down};
        for (int i = 0; i < (int)(sizeof rq / sizeof *rq); i++) {
            k_pf_rowq_w(rq[i], m->st);
            k_pf_gemm_prep(*rq[i], 0, rq[i] == &L->sh_gate, 1, m->st);
        }
        k_pf_gemm_prep(L->gate, 1, 1, 1, m->st);
        k_pf_gemm_prep(L->down, 1, 0, 1, m->st);
        for (int i = 0; i < 2; i++) k_pf_gemm_prep(L->hc_down[i], 0, 0, 4, m->st);
    }
    if (m->df) {   // the drafter's context products (prepared here also because both lanes use them)
        k_pf_gemm_prep(m->df->fc, 0, 0, 1, m->st);
        for (int i = 0; i < DF_LAYERS; i++) k_pf_gemm_prep(m->df->kv[i], 0, 0, 1, m->st);
    }
    CK(cudaStreamSynchronize(m->st));
    fprintf(stderr, "prefill buffers: chunk %d, VRAM %.1f GiB\n", n, vram_used / 1073741824.0);
}
static QX qx_rows(QX q, int64_t r, int cols) {   // rows r.. of an int8 copy with `cols` columns
    QX o = {q.q + r * cols, q.d + r * (cols / 32), q.s + r * (cols / 16)};
    return o;
}
// y[T][ldy] = W . x for the chunk's T rows; the int8 copy of x is in F->xq (W.cols columns), BF16 weights take x in
// fp32. Other weight types go through the window GEMV, MAXT rows at a time (with transform mode where it applies).
static void pf_mm(Model *m, QW W, int T, const float *x, int64_t ldx, int mode, float *y, int64_t ldy) {
    Pf *F = m->pf;
    if (k_pf_gemm(W, T, NULL, NULL, 0, NULL, NULL, F->xq, y, ldy, m->st)) return;
    if (W.type == QT_BF16 && W.cols % 32 == 0) {   // as many rows a call as xb holds
        int rc = (int)((int64_t)F->n * 2048 / W.cols);
        for (int r = 0; r < T; r += rc) k_pf_gemm_bf16(W, x + r * ldx, ldx, F->xb, T - r < rc ? T - r : rc, y + r * ldy, ldy, m->st);
        return;
    }
    GemvOpt ep = {0};
    for (int r = 0; r < T; r += MAXT) {
        int nr = T - r < MAXT ? T - r : MAXT;
        k_gemv(W, m->dense_plan[nr], 1, nr, mode, x + r * ldx, ldx, qx_rows(F->xq, r, W.cols), y + r * ldy, ldy, 0, ep, m->st);
    }
}
// hyper-connection step over the chunk (as hc_step): h += inject(o_prev) * y (ysrc 0: none, 1: the layer output
// F->y, 2: the MoE combine of F->sh / F->ye); o = down(norm(h) * nw); x = mean_s sigmoid(up(silu(o / 4)))_s * (norm(h) * nw)_s.
// pend: h still lacks the previous step's += inject(F->o[0]) * F->y (k_pf_hc_norm adds it first); hin / hout: h's
// format in and out (k_pf_hc_norm; hout = 0 leaves this step's write of h to the next step: the fused mix reads only
// the int8 norm(h) * nw, not h); xf: whether a consumer reads x in fp32 (else the fused mix writes only its int8 copy)
static void pf_hc(Model *m, int ysrc, const float *o_prev, const float *nw, QW down, QW up, float *o, int T, int pend, int hin, int hout,
                  int xf) {
    Pf *F = m->pf;
    cudaStream_t st = m->st;
    // F->xq rows: x's int8 copy (2048 columns), then norm(h) * nw's (8192, the down input), then o's (256, the up input)
    QX nq = {F->xq.q + (int64_t)T * 2048, F->xq.d + (int64_t)T * 64, F->xq.s + (int64_t)T * 128};
    int splitk = down.type == QT_Q8_0 && down.cols % 1024 == 0;
    QX nqw = {nq.q, nq.d, splitk ? NULL : nq.s};   // the sums of 16 only for a Q4_K down (the fused mix reads q and d)
    QX oq = {F->xq.q + (int64_t)T * 10240, F->xq.d + (int64_t)T * 320, F->xq.s + (int64_t)T * 640};
    P("hc_norm", k_pf_hc_norm(F->h, F->hs, hin, hout, ysrc == 1 ? F->y : ysrc == 2 ? F->sh : NULL, ysrc == 2 ? F->ye : NULL, F->wts,
                              F->mlog, o_prev, nw, F->rn, nqw, pend ? F->y : NULL, F->o[0], T, st));
    if (splitk)   // K split in 4 (260 rows: few tiles); partials in F->mix (free here)
        P("hc_down", k_pf_gemm_splitk(down, T, nq, F->mix, 4, o, HC_O, st));
    else P("hc_down", pf_mm(m, down, T, NULL, 0, XM_NONE, o, HC_O));
    // up fused with the mix (x from the int8 norm(h) * nw), else the up GEMM into F->mix and the mix from h
    int fused = 0;
    P("hc_up", k_quant_x(o, HC_O, XM_SILU4, T, HC_RANK, oq, st));
    P("hc_mix", fused = k_pf_hc_upmix(up, oq, nq, xf ? F->x : NULL, F->xq, T, st));
    if (fused) return;
    P("hc_up", k_quant_x(o, HC_O, XM_SILU4, T, HC_RANK, F->xq, st));
    P("hc_up", pf_mm(m, up, T, o, HC_O, XM_SILU4, F->mix, 8192));
    P("hc_mix", k_pf_hc_mix(F->h, F->rn, nw, F->mix, F->x, F->xq, T, st));
}
// one chunk of T tokens (m->tokens at host_pos.., device pos = host_pos): all layers, the caches and states; the
// residual of every row stays in F->h for pf_logits. prev: the lane of the chunk before (else NULL), whose layer l
// writes the caches / states this chunk's layer l reads: waited for right before they are touched.
static void pf_after(Model *m, const Pf *prev, int l) { if (prev && prev != m->pf) CK(cudaStreamWaitEvent(m->st, prev->ev[l], 0)); }
static void pf_forward(Model *m, int T, const Pf *prev) {
    Pf *F = m->pf;
    cudaStream_t st = m->st;
    int p0 = m->host_pos;
    P("embed", k_embed(m->embed, m->tokens, m->pos, F->h, T, st));
    img_inject(m, F->h, p0, T);
    int pend = 0;   // the last hc step's write of h left to the next one
    for (int l = 0; l < NLAYER; l++) {
        Layer *L = &m->L[l];
        if (l == 1) {   // PLE; its buffers alias others that are free here
            float *emb = F->out, *pval = F->out + (size_t)T * 2048, *pkey = F->gu ? F->gu : (float *)F->ye, *pval8 = F->dqkv, *pvn = F->qkvz;
            QX none = {0};
            P("hc_norm", k_pf_hc_norm(F->h, F->hs, 0, 2, F->sh, F->ye, F->wts, F->mlog, F->o[1], L->hc_norm[0], F->rn, none, pend ? F->y : NULL,
                                      F->o[0], T, st));
            pend = 0;
            P("ple", k_ple_embed(m->tokens, m->pos, m->ple_table, m->hash, emb, T, st));
            if (m->ple_key.type <= QT_Q6_K) k_quant_x(emb, 2048, XM_NONE, T, 2048, F->xq, st);
            P("ple", pf_mm(m, m->ple_key, T, emb, 2048, XM_NONE, pkey, 8192));
            P("ple", pf_mm(m, m->ple_value, T, emb, 2048, XM_NONE, pval, 2048));
            pf_after(m, prev, NLAYER);
            P("ple", k_ple_mix(F->h, pkey, pval, m->ple_nk, m->ple_nq, m->ple_nc, m->ple_hist, m->ple_conv, pval8, pvn, T, st));
            P("ple", k_conv_shift(m->ple_hist, 9, pvn, 8192, 8192, F->tdev, st));
            CK(cudaEventRecord(F->ev[NLAYER], st));
        }
        // h: fp32 through layer 1's PLE, fp16 from its mixer step (if F->h16), fp32 again after the last layer. x in
        // fp32 for the taps and the matmuls the int8 GEMM does not take (the indexer's BF16 q / k)
        int tap = m->df && F->dr0 < T && l >= 20 && l <= 36 && l % 4 == 0;
        pf_hc(m, l <= 1 ? 0 : 2, F->o[1], L->hc_norm[0], L->hc_down[0], L->hc_up[0], F->o[0], T, pend, F->h16 && l >= 2,
              l == 0 ? 0 : F->h16 ? 1 : l >= 2 ? 2 : 0,
              tap || (L->recurrent ? !k_pf_gemm_ok(L->qkvz) : !k_pf_gemm_ok(L->wq) || !k_pf_gemm_ok(L->iq)));
        pend = 0;
        if (tap)   // DFlash2 taps of rows dr0..: [T][5][2048]
            CK(cudaMemcpy2DAsync(F->taps + ((size_t)F->dr0 * 5 + (l - 20) / 4) * 2048, 5 * 2048 * 4, F->x + (size_t)F->dr0 * 2048, 2048 * 4,
                                 2048 * 4, T - F->dr0, cudaMemcpyDeviceToDevice, st));
        if (L->recurrent) {
            // qkvz rows in fp16 (in F->qkvz; other weight types through fp32 rows in F->ye, free here)
            int h16 = 0;
            P("dn_qkvz", h16 = k_pf_gemm_h(L->qkvz, T, F->xq, F->qkvz, DN_LD, st));
            if (!h16) {
                P("dn_qkvz", pf_mm(m, L->qkvz, T, F->x, 2048, XM_NONE, (float *)F->ye, DN_LD));
                P("dn_qkvz", k_pf_f2h((float *)F->ye, DN_LD, F->qkvz, DN_LD, T, DN_LD, st));
            }
            // conv + norms + gates, the delta rule (state written), gated norm; then the conv rows of the chunk's end
            pf_after(m, prev, l);
            P("dn_scan", k_pf_dn_scan(F->qkvz, L->conv_w, L->conv_hist, L->A, L->dt_bias, L->ssm_norm, F->dqkv, F->gb, F->dwm, L->S,
                                      k_pf_gemm_ok(L->ssm_out) ? NULL : F->out, F->xq, T, st));
            P("dn_scan", k_pf_dn_conv_shift(L->conv_hist, F->qkvz, T, st));
            CK(cudaEventRecord(F->ev[l], st));
            P("dn_out", pf_mm(m, L->ssm_out, T, F->out, 4096, XM_NONE, F->y, 2048));
        } else {
            float *qg = F->qkvz;
            P("att_qkv", pf_mm(m, L->wq, T, F->x, 2048, XM_NONE, qg, ATT_LD));
            P("att_iq", pf_mm(m, L->iq, T, F->x, 2048, XM_NONE, F->iqk, 640));
            pf_after(m, prev, l);
            P("att_prep", k_attn_prep(qg, qg + 8192, F->iqk, L->q_norm, L->k_norm, L->iq_norm, L->ik_norm, m->pos, m->rope, F->qbuf,
                                      F->iqbuf, L->kv, L->ikc, L->bkc, 0, T, st));
            P("att_prep", k_ikc_tail(F->iqk, L->ikc, p0, T, st));
            CK(cudaEventRecord(F->ev[l], st));
            int idx = p0 + T > IDX_TOP * 4 + 3;
            for (int r = 0; r < T; r += F->selr) {   // the scores and the selection of selr rows, then their attention
                int nr = T - r < F->selr ? T - r : F->selr;
                if (idx) P("att_idx", k_pf_indexer(F->iqbuf + (size_t)r * 512, L->bkc, F->score, F->score_n, F->cbuf, F->sel, m->sw, p0 + r, nr, st));
                P("attention", k_pf_attention(F->qbuf + (size_t)r * 4096, L->kv, p0 + r, F->sel, m->sw, idx, qg + (size_t)r * ATT_LD, F->score,
                                              F->out + (size_t)r * 4096, qx_rows(F->xq, r, 4096), nr, st));   // scratch: the scores
            }
            P("att_o", pf_mm(m, L->wo, T, F->out, 4096, XM_NONE, F->y, 2048));
        }
        pend = l + 1 < NLAYER && k_pf_hc_upmix_ok(L->hc_up[1]);   // (pf_logits reads the last layer's h)
        pf_hc(m, 1, F->o[0], L->hc_norm[1], L->hc_down[1], L->hc_up[1], F->o[1], T, 0, F->h16 && l >= 1, pend ? 0 : 2,
              !k_pf_gemm_ok(L->router) || !k_pf_gemm_ok(L->sh_gate));

        // MoE: router, grouping, then gate/up with SwiGLU and the int8 quantization inside the GEMM: the routed pairs in
        // tile order into hq rows 0.. (the down product reads them contiguously, writes ye rows t*8 + k), the shared
        // expert's into rows T*8 + t (else gate/up rows into gu, then k_quant_x)
        P("moe_router", pf_mm(m, L->router, T, F->x, 2048, XM_NONE, F->mlog, 257));
        P("moe_route", k_pf_route(F->mlog, T, F->eid, F->wts, F->cnt, F->off, F->fill, F->tiles, F->ntiles, F->xmap, F->ymap, st));
        int fused = 0;
        P("moe_shared", fused = k_pf_gemm_swiglu(L->sh_gate, T, NULL, NULL, 0, NULL, F->xq, F->hq, (int64_t)T * 8, st));
        if (fused) P("moe_gate_up", k_pf_gemm_swiglu(L->gate, T, F->tiles, F->ntiles, F->max_tiles, F->xmap, F->xq, F->hq, 0, st));
        else {
            P("moe_shared", pf_mm(m, L->sh_gate, T, F->x, 2048, XM_NONE, F->gu + (size_t)T * 8 * 1024, 1024));
            P("moe_gate_up", k_pf_gemm(L->gate, T, F->tiles, F->ntiles, F->max_tiles, F->xmap, NULL, F->xq, F->gu, 1024, st));
            P("quant", k_quant_x(F->gu, 1024, XM_SWIGLU, T * 9, 512, F->hq, st));
        }
        P("moe_shared", k_pf_gemm(L->sh_down, T, NULL, NULL, 0, NULL, NULL, qx_rows(F->hq, (int64_t)T * 8, 512), F->sh, 2048, st));
        P("moe_down", k_pf_moe_down(L->down, T, F->tiles, F->ntiles, F->max_tiles, F->ymap, F->hq, F->ye, st));   // ye in bf16
    }
}
// logits of chunk rows r0 .. r0 + n - 1 (n <= MAXT) into m->logits, sampled tokens into m->out_tok: the last layer's
// MoE write, the output hyper-connection and the head on the window buffers
void pf_logits(Model *m, int r0, int n) {
    Pf *F = m->pf;
    P("hc_norm", k_pf_bf2f((const uint16_t *)F->ye + (size_t)r0 * 8 * 2048, m->ye, (int64_t)n * 8 * 2048, m->st));   // ye rows in fp32
    P("hc_norm", k_hc_write_norm_moe(F->h + (size_t)r0 * 8192, F->sh + (size_t)r0 * 2048, m->ye, F->wts + r0 * 8,
                                     F->mlog + (size_t)r0 * 257, F->o[1] + (size_t)r0 * HC_O, m->out_norm, m->xn, qx(m), n, m->st));
    P("hc_read", hc_read(m, m->out_down, m->out_up, m->o[0], n));
    P("lm_head", gemv(m, m->lm_head, n, m->logits, VOCAB));
    int p = F->p0 + r0;   // the sampler's position of row 0
    CK(cudaMemcpyAsync(F->pdev, &p, 4, cudaMemcpyHostToDevice, m->st));
    P("argmax", k_sample(m->logits, VOCAB, m->out_tok, n, m->samp, F->pdev, m->st));
}
// the drafter's K/V of the chunk's rows dr0.. (as df_ctx)
static void pf_df_ctx(Model *m, int T) {
    Pf *F = m->pf;
    Drafter *df = m->df;
    int n = T - F->dr0;
    const float *taps = F->taps + (size_t)F->dr0 * 5 * 2048;
    if (n <= 0) return;
    k_pf_set(F->dpos, F->p0 + F->dr0, m->st);
    k_quant_x(taps, 5 * 2048, XM_NONE, n, 5 * 2048, F->xq, m->st);
    pf_mm(m, df->fc, n, taps, 5 * 2048, XM_NONE, F->y, 2048);
    k_df_rms(F->y, 2048, NULL, NULL, df->hidden_norm, F->x, 2048, n, F->xq, m->st);
    for (int i = 0; i < DF_LAYERS; i++) {
        pf_mm(m, df->kv[i], n, F->x, 2048, XM_NONE, F->kvb, 512);
        k_df_qk(F->kvb, 512, 0, NULL, df->k_norm[i], F->dpos, df->Kc[i], df->Vc[i], n, m->st);
    }
}
// one batched chunk on lane F (m->tokens already on the device): forward, drafter context of the positions dlo.., conv /
// PLE rows (done in the layers). m->st and m->pos stand for the lane's stream and position while it is issued.
static void pf_chunk_run(Model *m, int T, Pf *F, const Pf *prev, int dlo) {
    cudaStream_t st0 = m->st;
    int *pos0 = m->pos;
    m->pf = F; m->st = F->st; m->pos = F->pos;
    k_pf_set(F->pos, m->host_pos, m->st);
    k_pf_set(F->tdev, T, m->st);
    F->p0 = m->host_pos;
    F->dr0 = dlo <= F->p0 ? 0 : dlo - F->p0 < T ? dlo - F->p0 : T;
    pf_forward(m, T, prev);
    if (m->df) pf_df_ctx(m, T);
    m->host_pos += T;
    m->st = st0; m->pos = pos0;
    if (prof && prof_n > 3000) prof_collect();
}
// n tokens at host_pos.. in chunks, issued round-robin over the lanes: chunk c + 1's layer l waits only for chunk c's
// layer l (pf_after), so the next chunk's latency-bound layers run beside this one's GEMMs (a wavefront over the
// chunks; every kernel computes what it would alone). Joined into m->st; m->pf = the last chunk's lane; pos += n.
void pf_run(Model *m, const int *toks, int n) {
    cudaStream_t st = m->st;
    int ch = pf_chunk(m), nl = pf_lanes();
    static cudaEvent_t go, done[2];
    if (!go) {
        CK(cudaEventCreateWithFlags(&go, cudaEventDisableTiming));
        for (int i = 0; i < 2; i++) CK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
    }
    CK(cudaMemcpyAsync(m->tokens + m->host_pos, toks, (size_t)n * 4, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(go, st));
    for (int i = 0; i < nl; i++) CK(cudaStreamWaitEvent(m->pfl[i]->st, go, 0));
    // the drafter's context only where drafts can read it: a draft at position p >= the prompt's end attends to the
    // keys p - DF_WIN + 1 .. p
    int dlo = m->host_pos + n - DF_WIN;
    Pf *prev = NULL;
    for (int i = 0, c = 0; i < n; i += ch, c++) {
        Pf *F = m->pfl[c % nl];
        pf_chunk_run(m, n - i < ch ? n - i : ch, F, prev, dlo);
        prev = F;
    }
    for (int i = 0; i < nl; i++) {
        CK(cudaEventRecord(done[i], m->pfl[i]->st));
        CK(cudaStreamWaitEvent(st, done[i], 0));
    }
    k_pf_set(m->pos, m->host_pos, st);
    m->pf = prev;
    CK(cudaStreamSynchronize(st));   // toks may live on the caller's stack
    if (prof) prof_collect();
}
// prefill n prompt tokens at host_pos..: batched chunks (prompts of more than MAXT tokens), else windows of step()
void prefill_to(Model *m, const int *toks, int n) {
    if (n > MAXT && pf_supported(m)) pf_run(m, toks, n);
    else for (int i = 0; i < n; i += MAXT) step(m, toks + i, n - i < MAXT ? n - i : MAXT);
}
// ... and return the token sampled after the last prompt token; *row = its row of m->logits
int prefill(Model *m, const int *toks, int n, int *row) {
    int tok;
    prefill_to(m, toks, n);
    if (n > MAXT && pf_supported(m)) {
        pf_logits(m, (n - 1) % pf_chunk(m), 1);
        *row = 0;
    } else *row = (n - 1) % MAXT;
    CK(cudaMemcpyAsync(&tok, m->out_tok + *row, 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    return tok;
}
