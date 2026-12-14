// forward.c - the decode window: one forward over T <= MAXT rows (the pending token and up to MAXT - 1 drafts), the
// commit that folds the kept rows into the recurrent state, and the CUDA graphs that replay both.
//
// Why windows and graphs: at single concurrency a decode step is a chain of ~500 dependent kernels, so the cost is
// latency, not bandwidth. Every kernel of the chain is launched with programmatic dependent launch (PDL, see
// kernels.cu): it starts while its predecessor drains, loads what does not depend on it (weights, static plans) and
// only then waits (griddepcontrol.wait). The whole pass is captured once per (T, indexer grid) and replayed, so the
// host issues one graph launch per verify pass. Verifying T rows costs far less than T steps (TBENCH: T=1 2.8 ms,
// T=8 5.2 ms), which is what speculative decoding buys.
//
// Determinism: for a given window (T, position, inputs) every kernel reduces in a fixed order (no float atomics into
// outputs; split counts depend only on the position), so two runs of the same request give bit-identical logits.
// What does depend on the window width T is the kernel choice (dp4a or tensor cores, fused or not) and so the
// rounding of a row; that is why the draft policy uses a fixed cost table and restarts per request (policy.c,
// serve.c): the window sequence of a request must not depend on timing or on earlier requests.
#include <string.h>

#include "jade.h"

// ---------------------------------------------------------------------------------------------------------------
// Set the input of the following matmuls: rows x cols of x (leading dimension ldx) under transform mode. On the int8
// path it is quantized once here and shared by every consumer. rows = 0: no quantization here, because the producer
// kernel already wrote the int8 copy (see qx()) or only fp32 matrices (BF16/F32) follow.
void input(Model *m, const float *x, int64_t ldx, int mode, int rows, int cols) {
    m->cx = x; m->cldx = ldx; m->cmode = mode;
    if (m->int8 && rows) k_quant_x(x, ldx, mode, rows, cols, m->xq, m->st);
}
// the int8 copy for a producer kernel to fill (none when int8 is off)
QX qx(Model *m) {
    QX none = {0};
    return m->int8 ? m->xq : none;
}
static void mm_opt(Model *m, QW W, const Plan *plan, int ngroups, int np, float *y, int64_t ldy, int static_plan) {
    QX none = {0};
    int q8 = m->int8 && (m->int8 >> (W.type + 1) & 1);   // bit 0: on; bit 1 + type: use int8 for that weight type
    GemvOpt ep = {static_plan};
    k_gemv(W, plan, ngroups, np, m->cmode, m->cx, m->cldx, q8 ? m->xq : none, y, ldy, 0, ep, m->st);
}
void mm(Model *m, QW W, const Plan *plan, int ngroups, int np, float *y, int64_t ldy) { mm_opt(m, W, plan, ngroups, np, y, ldy, 0); }
// dense matmul: static plan, so weights may be read before the PDL wait (k_gemv drops it where it costs)
void gemv(Model *m, QW W, int T, float *y, int64_t ldy) {
    if (W.type == QT_Q4D) { k_df_gemv4(W, m->xq, T, y, ldy, m->st); return; }   // drafter, int8 input, T <= 8
    mm_opt(m, W, m->dense_plan[T], 1, T, y, ldy, !m->noprefetch);
}

// hc_read: xn (already normalized and quantized) -> o = down_inject(xn), mix = up(silu(o/4)), x = mean(sigmoid(mix) * xn)
void hc_read(Model *m, QW down, QW up, float *o, int T) {
    input(m, m->xn, 8192, XM_NONE, 0, 8192);   // quantized by hc_write_norm
    gemv(m, down, T, o, HC_O);
    if (up.type == QT_Q8_0) k_hc_up_mix(up, o, m->xn, NULL, NULL, NULL, m->x, qx(m), T, m->st);
    else {
        input(m, o, HC_O, XM_SILU4, T, HC_RANK);
        gemv(m, up, T, m->mix, 8192);
        k_hc_mix(m->xn, m->mix, m->x, qx(m), T, m->st);
    }
    input(m, m->x, 2048, XM_NONE, 0, 2048);
}

// One hyper-connection step: h += inject(o_prev) * y, then x = hc_read(norm(h) * nw) through down/up. ysrc: 0 no write
// (y = 0), 1 the layer output m->y, 2 the MoE combine of m->sh / m->ye.
static void hc_step(Model *m, int ysrc, const float *o_prev, const float *nw, QW down, QW up, float *o, int T) {
    if (m->fuse && down.type == QT_Q8_0 && up.type == QT_Q8_0 && down.rows <= 260) {
        // the whole step in one launch (k_hc_step; measured faster at every width); h' goes to the other residual buffer
        float *hn = m->h == m->hbuf[0] ? m->hbuf[1] : m->hbuf[0];
        int done = 0;
        P("hc_step", done = k_hc_step(m->h, hn, ysrc == 1 ? m->y : ysrc == 2 ? m->sh : NULL, ysrc == 2 ? m->ye : NULL, m->wts, m->mlog,
                                      o_prev, nw, down, up, o, m->x, qx(m), m->hc_ws, m->hc_cnt, T, m->st));
        if (done) {
            m->h = hn;
            input(m, m->x, 2048, XM_NONE, 0, 2048);
            return;
        }
    }
    if (ysrc == 2) P("hc_norm", k_hc_write_norm_moe(m->h, m->sh, m->ye, m->wts, m->mlog, o_prev, nw, m->xn, qx(m), T, m->st));
    else P("hc_norm", k_hc_write_norm(m->h, ysrc ? m->y : NULL, o_prev, nw, m->xn, qx(m), T, m->st));
    P("hc_read", hc_read(m, down, up, o, T));
}

FILE *taps_file;   // QWEN4_TAPS=file: the DFlash2 taps (hc read of layers 20/24/28/32/36) of every row, [row][5][2048]
float *taps_buf;
FILE *dump_file;   // QWEN4_DUMP=file: the residual after every layer (window path only, for debugging)
static void dump_h(Model *m, int T) {
    if (!dump_file) return;
    float *buf = malloc(T * 8192 * 4);
    CK(cudaStreamSynchronize(m->st));
    CK(cudaMemcpy(buf, m->h, T * 8192 * 4, cudaMemcpyDeviceToHost));
    fwrite(buf, 4, T * 8192, dump_file);
    free(buf);
}

// indexer grid (in 4-token blocks) for a context of n tokens, rounded up to 1024 tokens so that a captured decode graph
// stays valid for many steps (blocks beyond the real context exit on the device); past k_idx_maxgrid() * 64 blocks (43520
// on the 5090) the score kernel's grid is at its cap (it strides over the rest) and the graph no longer changes
int idx_grid(int n) { int g = (n + 1023) / 1024 * 256, cap = k_idx_maxgrid() * 64; return g < cap ? g : cap; }

// One window of T rows at device position *m->pos. indexed: attention reads only the indexer's top IDX_TOP blocks per
// query (QSA, past IDX_TOP * 4 + 3 tokens of context) instead of the whole cache.
void forward(Model *m, int T, int write_state, int indexed) {
    cudaStream_t st = m->st;
    m->h = m->hbuf[0];   // the residual ping-pongs between hbuf[0] and hbuf[1] (fused hc steps write the other one)
    P("embed", k_embed(m->embed, m->tokens, m->pos, m->h, T, st));
    img_inject(m, m->h, m->host_pos, T);
    for (int l = 0; l < NLAYER; l++) {
        Layer *L = &m->L[l];
        // finish the previous layer: h += inject * combine(MoE outputs), then normalize for this layer's first read
        if (l == 1) {   // PLE sits between the two
            P("hc_norm", k_hc_write_norm_moe(m->h, m->sh, m->ye, m->wts, m->mlog, m->o[1], L->hc_norm[0], NULL, qx(m), T, st));
            dump_h(m, T);
            P("ple", k_ple_embed(m->tokens, m->pos, m->ple_table, m->hash, m->emb, T, st));
            input(m, m->emb, 2048, XM_NONE, m->ple_key.type <= QT_Q6_K ? T : 0, 2048);
            P("ple", gemv(m, m->ple_key, T, m->pkey, 8192));
            P("ple", gemv(m, m->ple_value, T, m->pval, 2048));
            P("ple", k_ple_mix(m->h, m->pkey, m->pval, m->ple_nk, m->ple_nq, m->ple_nc, m->ple_hist, m->ple_conv, m->pval8, m->pvn, T, st));
        }
        hc_step(m, l <= 1 ? 0 : 2, m->o[1], L->hc_norm[0], L->hc_down[0], L->hc_up[0], m->o[0], T);
        if (m->df && l >= 20 && l <= 36 && l % 4 == 0)   // DFlash2 taps: [T][5][2048]
            CK(cudaMemcpy2DAsync(m->df->taps + (l - 20) / 4 * 2048, 5 * 2048 * 4, m->x, 2048 * 4, 2048 * 4, T, cudaMemcpyDeviceToDevice, st));
        if (taps_file && l >= 20 && l <= 36 && l % 4 == 0) {
            CK(cudaStreamSynchronize(st));
            for (int t = 0; t < T; t++) CK(cudaMemcpy(taps_buf + (t * 5 + (l - 20) / 4) * 2048, m->x + t * 2048, 2048 * 4, cudaMemcpyDeviceToHost));
            if (l == 36) fwrite(taps_buf, 4, T * 5 * 2048, taps_file);
        }
        if (l != 1) dump_h(m, T);

        if (L->recurrent) {
            // Gated DeltaNet: in-projection, then the window kernel (conv, norms, delta rule over the T rows from the
            // committed state; the state itself is written only when write_state), then the out-projection
            P("dn_qkvz", gemv(m, L->qkvz, T, L->qkvz_buf, DN_LD));
            P("dn_window", k_dn_window(L->qkvz_buf, L->qkvz_buf + 12288, L->conv_w, L->conv_hist, L->A, L->dt_bias, L->ssm_norm,
                                       L->S, write_state ? NULL : L->rec, m->dn_out, qx(m), T, write_state, st));
            input(m, m->dn_out, 4096, XM_NONE, 0, 4096);
            P("dn_out", gemv(m, L->ssm_out, T, m->y, 2048));
        } else {
            P("att_qkv", gemv(m, L->wq, T, m->qg, ATT_LD));
            P("att_idx", gemv(m, L->iq, T, m->iqk, 640));
            P("att_prep", k_attn_prep(m->qg, m->qg + 8192, m->iqk, L->q_norm, L->k_norm, L->iq_norm, L->ik_norm, m->pos, m->rope, m->qbuf, m->iqbuf, L->kv, L->ikc, L->bkc, 1, T, st));
            if (indexed) P("att_idx", k_indexer(m->iqbuf, L->bkc, m->pos, m->score, m->ss, m->sel, m->sw, T, idx_grid(m->host_pos + T), st));
            P("attention", k_attention(m->qbuf, L->kv, m->pos, m->sel, m->sw, indexed, m->part, m->qg, m->attn_out, qx(m), T, st));
            input(m, m->attn_out, 4096, XM_NONE, 0, 4096);
            P("att_o", gemv(m, L->wo, T, m->y, 2048));
        }
        hc_step(m, 1, m->o[0], L->hc_norm[1], L->hc_down[1], L->hc_up[1], m->o[1], T);

        // MoE: router (+ shared gate logit), dedup plan, shared expert, routed experts, weighted sum
        int ng = T * 8 < 256 ? T * 8 : 256;
        if (m->fuse && (L->router.type != QT_Q8_0 || (m->int8 && T <= 8))) {   // router GEMV + routing in one launch
            GemvOpt ep = {!m->noprefetch, m->route_counter, m->plan_gu, m->plan_down, m->wts};
            QX none = {0};
            P("moe_router", k_gemv(L->router, m->dense_plan[T], 1, T, XM_NONE, m->x, 2048, L->router.type == QT_Q8_0 ? m->xq : none,
                                   m->mlog, 257, 0, ep, st));
        } else {
            P("moe_router", mm_opt(m, L->router, m->dense_plan[T], 1, T, m->mlog, 257, 0));
            P("moe_route", k_moe_route(m->mlog, T, m->plan_gu, m->plan_down, m->wts, st));
        }
        // gu rows: [T*8 routed (token*8 + slot) | T shared]; one SwiGLU quantization covers both
        float *shgu = m->gu + (size_t)T * 8 * 1024;
        // shared + routed experts: one launch each for gate/up and down when possible (the tensor-core MoE kernels
        // k_moe_gu / k_moe_dn where they take the width, else the two-matrix dp4a GEMV k_gemv2)
        int pair = m->fuse && m->int8 == ~0;
        if (pair) P("moe_gate_up", pair = k_moe_gu(L->gate, L->sh_gate, m->plan_gu, m->xq, m->gu, T, st) ||
                                          k_gemv2(L->gate, m->plan_gu, ng, m->gu, 1024, L->sh_gate, m->dense_plan[T], 1, shgu, 1024, T, m->xq, st));
        if (!pair) {
            P("moe_shared", gemv(m, L->sh_gate, T, shgu, 1024));
            P("moe_gate_up", mm(m, L->gate, m->plan_gu, ng, T, m->gu, 1024));
        }
        P("quant", input(m, m->gu, 1024, XM_SWIGLU, T * 9, 512));
        pair = m->fuse && m->int8 == ~0;
        if (pair) P("moe_down", pair = k_moe_dn(L->down, L->sh_down, m->plan_down, m->xq, m->ye, m->sh, T, st) || k_gemv2(L->down, m->plan_down, ng, m->ye, 2048, L->sh_down, m->shared_plan[T], 1, m->sh, 2048, T, m->xq, st));
        if (!pair) {
            P("moe_shared", mm(m, L->sh_down, m->shared_plan[T], 1, T, m->sh, 2048));
            P("moe_down", mm(m, L->down, m->plan_down, ng, T, m->ye, 2048));
        }
    }
    hc_step(m, 2, m->o[1], m->out_norm, m->out_down, m->out_up, m->o[0], T);
    dump_h(m, T);
    P("lm_head", gemv(m, m->lm_head, T, m->logits, VOCAB));
    P("argmax", k_sample(m->logits, VOCAB, m->out_tok, T, m->samp, m->pos, st));
}

// fold the first n_keep window rows into the recurrent state and advance pos (n_keep is read from m->nkeep). The
// window kernels never write the conv histories or the DeltaNet states of a verify window (write_state = 0): they
// leave per-row records (rec), and the commit replays the kept rows only, so a rejected draft leaves no trace.
void commit(Model *m, int write_state) {
    k_commit(&m->ctab, !write_state, m->nkeep, m->pos, m->st);
}

// one window with all rows accepted (a prompt chunk of the window path, or plain decode)
void step(Model *m, const int *toks, int T) {
    CK(cudaMemcpyAsync(m->tokens + m->host_pos, toks, T * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaMemcpyAsync(m->nkeep, &T, 4, cudaMemcpyHostToDevice, m->st));
    forward(m, T, 1, m->host_pos + T > IDX_TOP * 4 + 3);
    if (m->df) df_ctx(m, T);
    commit(m, 1);
    m->host_pos += T;
    if (prof) { prof_n = 0; memset(prof_ms, 0, sizeof prof_ms); }   // profile decode steps only
}

// ---------------------------------------------------------------------------------------------------------------
// Speculative decoding. A pass is one CUDA graph: commit the rows kept by the previous pass, then run a verification
// window of T = 1 + k rows (the pending token and k drafted tokens) with write_state = 0, then the drafter's context
// K/V of those rows. Drafted tokens are accepted while they equal the model's own choice (greedy, or the sampled
// token: k_sample draws row t with a uniform from (seed, position), so a re-verified position draws the same token
// and the loop samples exactly from the target); the first mismatch is replaced by the model's token, so a pass always
// yields at least one token. Graphs are cached per (T, indexer grid).
// ---------------------------------------------------------------------------------------------------------------
#define NGRAPH 64
static struct { int key; cudaGraphExec_t g; } gcache[NGRAPH];
static int ngcache, gnext;
cudaGraphExec_t pass_graph(Model *m, int T, int indexed) {
    int key = T * 1000000 + (indexed ? idx_grid(m->host_pos + T) : 0);
    for (int i = 0; i < ngcache; i++)
        if (gcache[i].key == key) return gcache[i].g;
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
    commit(m, 0);
    forward(m, T, 0, indexed);
    if (m->df) df_ctx(m, T);
    CK(cudaStreamEndCapture(m->st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaGraphDestroy(g);
    int slot;
    if (ngcache < NGRAPH) slot = ngcache++;
    else {   // full: replace round-robin
        slot = gnext++ % NGRAPH;
        cudaGraphExecDestroy(gcache[slot].g);
    }
    gcache[slot].key = key;
    gcache[slot].g = ge;
    return ge;
}
