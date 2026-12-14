// drafter.c - the DFlash2 block drafter (docs/drafters-spec.md section 2). One draft is one CUDA graph: the pending
// token and 7 mask tokens through 5 small layers that attend to the drafter's own K/V of the context (computed from the
// target's hc reads of layers 20, 24, 28, 32 and 36, the "taps", inside every verify pass), then the target's head on
// a reduced draft vocabulary, top-16 candidates per slot and a learned selector that picks a path. It proposes 7 tokens
// and a confidence for each; the draft policy (policy.c) decides how many of them to verify.
//
// Weights: BF16 safetensors (QWEN4_DF_WEIGHTS), converted at load: the MLP matrices of the draft block to QT_Q4D
// (4-bit, k_df_gemv4), the rest to Q8_0, vectors to fp32. The drafter's precision only changes how often its drafts
// are accepted, never the output.
#include <string.h>

#include "jade.h"
#include "requant.h"

static float *df_vec(const SafeT *f, const char *name, int64_t n) {
    char dt[8];
    int64_t sh[4];
    int nd;
    const uint16_t *src = safet_get(f, name, dt, sh, &nd);
    if (!src || strcmp(dt, "BF16")) { fprintf(stderr, "dflash2: %s missing or not BF16\n", name); exit(1); }
    float *tmp = malloc(n * 4);
    for (int64_t i = 0; i < n; i++) { uint32_t u = (uint32_t)src[i] << 16; memcpy(&tmp[i], &u, 4); }
    float *d = upload(tmp, n * 4);
    free(tmp);
    return d;
}
// rows of several BF16 matrices (same cols) stacked, as Q8_0 (or QWEN4_DF_Q=q4k|q5k|q6k: the drafter's precision only
// changes how often its drafts are accepted, never the output); by default the draft block's matrices are QT_Q4D
static int df_qtype = GGML_Q8_0, df_q4 = 0;
// QT_Q4D copy of a row-major float matrix (rows padded to the 16-row tile)
static QW q4d_upload(const float *x, int64_t rows, int64_t cols) {
    int64_t pr = (rows + 15) / 16 * 16;
    uint8_t *w = calloc(pr * cols / 2, 1);
    uint16_t *sc = calloc(pr * cols / 32, 2);
#pragma omp parallel for
    for (int64_t r = 0; r < rows; r++) q4d_put(w, sc, r, (int)cols, x + r * cols);
    QW q = {QT_Q4D, (int)rows, (int)cols};
    q.w = upload(w, pr * cols / 2);
    q.s = upload(sc, pr * cols / 32 * 2);
    free(w); free(sc);
    return q;
}
// q4: the matrix may be QT_Q4D (only matrices of the 8-row draft block: k_df_gemv4 takes T <= 8). Used for the MLP
// (the bulk of the bytes); the smaller q/k/v, o and conv projections are faster as Q8_0 on the target's GEMV
static QW df_mat(Model *m, const SafeT *f, int n, const char **names, int q4) {
    int64_t rows = 0, cols = 0, r0[8];
    const uint16_t *src[8];
    for (int k = 0; k < n; k++) {
        char dt[8];
        int64_t sh[4];
        int nd;
        src[k] = safet_get(f, names[k], dt, sh, &nd);
        if (!src[k] || strcmp(dt, "BF16") || nd != 2) { fprintf(stderr, "dflash2: %s missing / not a BF16 matrix\n", names[k]); exit(1); }
        r0[k] = sh[0];
        cols = sh[1];
        rows += sh[0];
    }
    if (q4 && df_q4 && cols % 64 == 0) {
        float *x = malloc(rows * cols * 4);
        int64_t base = 0;
        for (int k = 0; k < n; k++) {
#pragma omp parallel for
            for (int64_t i = 0; i < r0[k] * cols; i++) { uint32_t u = (uint32_t)src[k][i] << 16; memcpy(&x[base * cols + i], &u, 4); }
            base += r0[k];
        }
        QW w = q4d_upload(x, rows, cols);
        free(x);
        return w;
    }
    int qt = cols % 256 ? GGML_Q8_0 : df_qtype;
    size_t rb = ggml_row_bytes(qt, cols);
    uint8_t *q = malloc(rows * rb);
    int64_t base = 0;
    for (int k = 0; k < n; k++) {
#pragma omp parallel
        {
            float *x = malloc(cols * 4);
#pragma omp for
            for (int64_t r = 0; r < r0[k]; r++) {
                for (int64_t c = 0; c < cols; c++) { uint32_t u = (uint32_t)src[k][r * cols + c] << 16; memcpy(&x[c], &u, 4); }
                quant_row(qt, x, q + (base + r) * rb, cols);
            }
            free(x);
        }
        base += r0[k];
    }
    QW w = mat_from(m, names[0], qt, q, rows, cols, (int)rows);
    free(q);
    return w;
}
// path: the safetensors checkpoint; vocab_path: the draft vocabulary list (NULL or missing: the full vocabulary)
void df_load(Model *m, const char *path, const char *vocab_path) {
    const char *dq = getenv("QWEN4_DF_Q");
    df_q4 = m->int8 && (!dq || !strcmp(dq, "q4d"));   // default: QT_Q4D for the draft block's matrices (QWEN4_DF_Q=q8: Q8_0)
    if (df_q4) k_df_gemv4_init();
    if (dq) df_qtype = !strcmp(dq, "q4k") ? GGML_Q4_K : !strcmp(dq, "q5k") ? GGML_Q5_K : !strcmp(dq, "q6k") ? GGML_Q6_K : GGML_Q8_0;
    SafeT f;
    if (safet_open(&f, path)) exit(1);
    Drafter *df = calloc(1, sizeof(Drafter));
    char a[DF_LAYERS][8][96];
#define NM(i, k, fmt) (snprintf(a[i][k], 96, "layers.%d." fmt, i), a[i][k])
    df->fc = df_mat(m, &f, 1, (const char *[]){"fc.weight"}, 0);
    df->hproj = df_mat(m, &f, 1, (const char *[]){"candidate_selector.hidden_projection.weight"}, 0);
    df->hidden_norm = df_vec(&f, "hidden_norm.weight", 2048);
    df->norm = df_vec(&f, "norm.weight", 2048);
    for (int i = 0; i < DF_LAYERS; i++) {
        df->kv[i] = df_mat(m, &f, 2, (const char *[]){NM(i, 0, "self_attn.k_proj.weight"), NM(i, 1, "self_attn.v_proj.weight")}, 0);
        df->qkv[i] = df_mat(m, &f, 3, (const char *[]){NM(i, 2, "self_attn.q_proj.weight"), a[i][0], a[i][1]}, 0);
        df->o[i] = df_mat(m, &f, 1, (const char *[]){NM(i, 3, "self_attn.o_proj.weight")}, 0);
        df->aconv[i] = df_mat(m, &f, 1, (const char *[]){NM(i, 4, "attention_conv.kernel_projection.weight")}, 0);
        df->mconv[i] = df_mat(m, &f, 1, (const char *[]){NM(i, 5, "mlp_conv.kernel_projection.weight")}, 0);
        df->gu[i] = df_mat(m, &f, 2, (const char *[]){NM(i, 6, "mlp.gate_proj.weight"), NM(i, 7, "mlp.up_proj.weight")}, 1);
        df->down[i] = df_mat(m, &f, 1, (const char *[]){NM(i, 0, "mlp.down_proj.weight")}, 1);
        df->in_norm[i] = df_vec(&f, NM(i, 0, "input_layernorm.weight"), 2048);
        df->post_norm[i] = df_vec(&f, NM(i, 0, "post_attention_layernorm.weight"), 2048);
        df->q_norm[i] = df_vec(&f, NM(i, 0, "self_attn.q_norm.weight"), 128);
        df->k_norm[i] = df_vec(&f, NM(i, 0, "self_attn.k_norm.weight"), 128);
        df->abase[i] = df_vec(&f, NM(i, 0, "attention_conv.base_kernel"), 2 * 2 * 2048);
        df->mbase[i] = df_vec(&f, NM(i, 0, "mlp_conv.base_kernel"), 2 * 2 * 2048);
        df->Kc[i] = dalloc((size_t)DF_RING * 256 * 2);
        df->Vc[i] = dalloc((size_t)DF_RING * 256 * 2);
    }
#undef NM
    char dt[8];
    int64_t sh[4];
    int nd;
    df->A = upload(safet_get(&f, "candidate_selector.predecessor_codebook", dt, sh, &nd), (size_t)VOCAB * 256 * 2);
    df->B = upload(safet_get(&f, "candidate_selector.successor_codebook", dt, sh, &nd), (size_t)VOCAB * 256 * 2);
    df->taps = dalloc(MAXT * 5 * 2048 * 4); df->craw = dalloc(MAXT * 2048 * 4); df->c = dalloc(MAXT * 2048 * 4);
    df->kvb = dalloc(MAXT * 512 * 4);
    df->x0 = dalloc(8 * 2048 * 4); df->res = dalloc(8 * 2048 * 4); df->h = dalloc(8 * 2048 * 4); df->t1 = dalloc(8 * 2048 * 4);
    df->t2 = dalloc(8 * 2048 * 4); df->d = dalloc(8 * 512 * 4); df->qkvb = dalloc(8 * 2560 * 4); df->att = dalloc(8 * 2048 * 4);
    df->gub = dalloc(8 * 12288 * 4); df->out = dalloc(8 * 2048 * 4); df->logits = dalloc((size_t)7 * VOCAB * 4);
    df->cv = dalloc(7 * 128 * 16 * 4); df->ci = dalloc(7 * 128 * 16 * 4);   // top-k stage 1: up to 128 chunks of 2048
    df->unary = dalloc(7 * 16 * 4); df->cand = dalloc(7 * 16 * 4);
    df->hid = dalloc(7 * 256 * 4); df->conf = dalloc(8 * 4); df->path = dalloc(8 * 4); df->ids = dalloc(8 * 4); df->dpos = dalloc(4);
    df->part = dalloc(df_part_floats(8) * 4);
    FILE *vf = vocab_path ? fopen(vocab_path, "r") : NULL;
    if (vf && !getenv("QWEN4_DF_FULLVOCAB")) {
        char line[4096];
        df->base = malloc(VOCAB * 4);
        int prev = -1, done = 0;
        while (!done && fgets(line, sizeof line, vf)) {
            if (line[0] == '#') continue;
            for (char *q = line; *q;) {
                char *e;
                long v = strtol(q, &e, 10);
                if (e == q) { q++; continue; }
                if (v < prev) { done = 1; break; }
                df->base[df->nbase++] = prev = (int)v;
                q = e;
            }
        }
        fclose(vf);
        // plus our own frequency supplement (tokens of local Chinese / English text and code the list lacks)
        char xp[600];
        snprintf(xp, sizeof xp, "%s/dflash2/extra_vocab.txt", model_dir);
        FILE *xf = fopen(xp, "r");
        int v;
        while (xf && fscanf(xf, "%d", &v) == 1 && df->nbase < VOCAB) df->base[df->nbase++] = v;
        if (xf) fclose(xf);
    }
    m->df = df;
    fprintf(stderr, "DFlash2 drafter loaded, VRAM %.1f GiB\n", vram_used / 1073741824.0);
}
// The draft vocabulary: the base list (data/dflash2/qwen4-mtp.txt: ids by frequency tier; the base ends
// where the ids stop increasing), the prompt's tokens, and every later draft anchor the list lacks. The head copy has
// DF_SPARE free rows (zero weights, map -1: skipped by the top-k) so tokens join without recapturing the draft graph.
#define DF_SPARE 4096
void df_set_vocab(Model *m, const int *extra, int n) {
    Drafter *df = m->df;
    if (!df->in) df->in = calloc(VOCAB, 1);
    for (int i = 0; i < df->nbase; i++) df->in[df->base[i]] = 1;
    for (int i = 0; i < n; i++) if (extra[i] >= 0 && extra[i] < VOCAB) df->in[extra[i]] = 1;
    int *ids = malloc((size_t)(VOCAB + DF_SPARE) * 4), nv = 0;
    for (int i = 0; i < VOCAB; i++) if (df->in[i]) ids[nv++] = i;
    int cap = nv + DF_SPARE;
    const GTensor *t = tensor(m, "output.weight");
    // QWEN4_DF_HEADQ=q6k: the copy keeps the file's type (q4k: Q4_K on the generic GEMV; no faster than the file's Q6_K)
    const char *hq = getenv("QWEN4_DF_HEADQ");
    if (m->int8 && (!hq || !strcmp(hq, "q4d"))) {   // default: QT_Q4D planes (k_df_gemv4), host copies kept for df_add_token
        size_t rs = ggml_row_bytes(t->type, 2048);
        int64_t pr = (cap + 15) / 16 * 16;
        float *x = malloc((size_t)pr * 2048 * 4);
        memset(x, 0, (size_t)pr * 2048 * 4);
#pragma omp parallel for
        for (int i = 0; i < nv; i++) dequant_row(t->type, t->data + (size_t)ids[i] * rs, x + (size_t)i * 2048, 2048);
        df->h4w = calloc(pr * 1024, 1);
        df->h4s = calloc(pr * 64, 2);
#pragma omp parallel for
        for (int64_t r = 0; r < pr; r++) q4d_put(df->h4w, df->h4s, r, 2048, x + r * 2048);
        free(x);
        df->head = (QW){QT_Q4D, cap, 2048};
        df->head.w = upload(df->h4w, pr * 1024);
        df->head.s = upload(df->h4s, pr * 64 * 2);
        df->headq = -1;
        for (int i = nv; i < cap; i++) ids[i] = -1;
        df->vmap = upload(ids, cap * 4);
        df->nv = df->nv0 = nv;
        df->cap = cap;
        df->rowid = ids;
        return;
    }
    df->headq = hq && !strcmp(hq, "q4k") ? GGML_Q4_K : t->type;
    size_t rs = ggml_row_bytes(t->type, 2048), rb = ggml_row_bytes(df->headq, 2048);
    uint8_t *rows = calloc((size_t)cap, rb);
#pragma omp parallel
    {
        float x[2048];
#pragma omp for
        for (int i = 0; i < nv; i++) {
            if (df->headq == t->type) memcpy(rows + (size_t)i * rb, t->data + (size_t)ids[i] * rs, rb);
            else {
                dequant_row(t->type, t->data + (size_t)ids[i] * rs, x, 2048);
                quant_row(df->headq, x, rows + (size_t)i * rb, 2048);
            }
        }
    }
    for (int i = nv; i < cap; i++) ids[i] = -1;
    df->head = mat_from(m, "draft head", df->headq, rows, cap, 2048, cap);
    df->vmap = upload(ids, cap * 4);
    df->nv = df->nv0 = nv;
    df->cap = cap;
    df->rowtmp = dalloc(rs);
    df->rowid = ids;
    free(rows);
}
// add token id to the draft vocabulary (a Q6_K row of output.weight into the next spare row)
static void df_add_token(Model *m, int id) {
    Drafter *df = m->df;
    if (!df->in || df->in[id] || df->nv >= df->cap) return;
    const GTensor *t = tensor(m, "output.weight");
    size_t rs = ggml_row_bytes(t->type, 2048);
    int r = df->nv++, nb = 2048 / 256;
    df->in[id] = 1;
    df->rowid[r] = id;
    if (df->headq < 0) {   // QT_Q4D: the row into the host planes, then its tile's (contiguous) code and scale ranges
        float x[2048];
        dequant_row(t->type, t->data + (size_t)id * rs, x, 2048);
        q4d_put(df->h4w, df->h4s, r, 2048, x);
        int64_t tile = r / 16;
        CK(cudaMemcpyAsync((uint8_t *)df->head.w + tile * 16 * 1024, df->h4w + tile * 16 * 1024, 16 * 1024, cudaMemcpyHostToDevice, m->st));
        CK(cudaMemcpyAsync((uint8_t *)df->head.s + tile * 16 * 128, (uint8_t *)df->h4s + tile * 16 * 128, 16 * 128, cudaMemcpyHostToDevice, m->st));
    } else if (df->headq == GGML_Q6_K) {   // the file's row, split into the repacked planes
        CK(cudaMemcpyAsync(df->rowtmp, t->data + (size_t)id * rs, rs, cudaMemcpyHostToDevice, m->st));
        k_repack_q6_k(df->rowtmp, (uint8_t *)df->head.w + (size_t)r * nb * 128, (uint8_t *)df->head.s + (size_t)r * nb * 64,
                      (int8_t *)df->head.s2 + (size_t)r * nb * 16, (uint8_t *)df->head.s3 + (size_t)r * nb * 2, nb, m->st);
    } else {   // requantized on the CPU, uploaded as is (Q4_K rows need no repacking)
        float x[2048];
        static uint8_t q[2048];
        dequant_row(t->type, t->data + (size_t)id * rs, x, 2048);
        quant_row(df->headq, x, q, 2048);
        CK(cudaMemcpyAsync((uint8_t *)df->head.w + (size_t)r * ggml_row_bytes(df->headq, 2048), q, ggml_row_bytes(df->headq, 2048),
                           cudaMemcpyHostToDevice, m->st));
    }
    CK(cudaMemcpyAsync(df->vmap + r, &id, 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaStreamSynchronize(m->st));   // id lives on the host stack
}

// the tokens of ids[0, n) that the vocabulary lacks, in order. For the QT_Q4D head the rows go into the host planes
// first and their tiles are uploaded together (one sync for a whole prompt instead of one per token)
void df_add_tokens(Model *m, const int *ids, int n) {
    Drafter *df = m->df;
    if (!df->in) return;
    if (df->headq >= 0) {
        for (int i = 0; i < n; i++) if (ids[i] >= 0 && ids[i] < VOCAB) df_add_token(m, ids[i]);
        return;
    }
    const GTensor *t = tensor(m, "output.weight");
    size_t rs = ggml_row_bytes(t->type, 2048);
    int r0 = df->nv;
    for (int i = 0; i < n && df->nv < df->cap; i++) {
        int id = ids[i];
        if (id < 0 || id >= VOCAB || df->in[id]) continue;
        int r = df->nv++;
        df->in[id] = 1;
        df->rowid[r] = id;
        float x[2048];
        dequant_row(t->type, t->data + (size_t)id * rs, x, 2048);
        q4d_put(df->h4w, df->h4s, r, 2048, x);
    }
    if (df->nv == r0) return;
    int64_t t0 = r0 / 16, t1 = (df->nv - 1) / 16 + 1;   // the tiles holding rows [r0, nv)
    CK(cudaMemcpyAsync((uint8_t *)df->head.w + t0 * 16 * 1024, df->h4w + t0 * 16 * 1024, (t1 - t0) * 16 * 1024, cudaMemcpyHostToDevice, m->st));
    CK(cudaMemcpyAsync((uint8_t *)df->head.s + t0 * 16 * 128, (uint8_t *)df->h4s + t0 * 16 * 128, (t1 - t0) * 16 * 128,
                       cudaMemcpyHostToDevice, m->st));
    CK(cudaMemcpyAsync(df->vmap + r0, df->rowid + r0, (size_t)(df->nv - r0) * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaStreamSynchronize(m->st));
}
// back to the loaded vocabulary: the rows added since are unmapped (-1, skipped by the top-k) and free again. A serve
// request starts here, so its drafts (and through them the verify windows and their rounding) do not depend on the
// requests before it
void df_vocab_reset(Model *m) {
    Drafter *df = m->df;
    if (!df->in || df->nv == df->nv0) return;
    for (int r = df->nv0; r < df->nv; r++) {
        df->in[df->rowid[r]] = 0;
        df->rowid[r] = -1;
    }
    CK(cudaMemcpyAsync(df->vmap + df->nv0, df->rowid + df->nv0, (size_t)(df->nv - df->nv0) * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaStreamSynchronize(m->st));
    df->nv = df->nv0;
}

// draft K/V of the T rows of the window just run (positions *m->pos ..): taps -> fc -> norm -> per layer k, v
void df_ctx(Model *m, int T) {
    Drafter *df = m->df;
    input(m, df->taps, 5 * 2048, XM_NONE, T, 5 * 2048);
    gemv(m, df->fc, T, df->craw, 2048);
    k_df_rms(df->craw, 2048, NULL, NULL, df->hidden_norm, df->c, 2048, T, qx(m), m->st);
    input(m, df->c, 2048, XM_NONE, 0, 2048);
    for (int i = 0; i < DF_LAYERS; i++) {
        gemv(m, df->kv[i], T, df->kvb, 512);
        k_df_qk(df->kvb, 512, 0, NULL, df->k_norm[i], m->pos, df->Kc[i], df->Vc[i], T, m->st);
    }
}
// one draft block: ids = [anchor, MASK x 7] at positions *dpos ..; result: 7 tokens in path, confidences in conf.
// The producers of every GEMV input (rms, conv, attention merge) also write its int8 copy (qx), so input(.., 0, ..)
// only names the fp32 source.
void df_block(Model *m) {
    Drafter *df = m->df;
    cudaStream_t st = m->st;
    QX q = qx(m);
    P("df_embed", k_df_embed(m->embed, df->ids, df->x0, 8, st));
    P("df_rms", k_df_rms(df->x0, 2048, NULL, df->res, df->in_norm[0], df->h, 2048, 8, q, st));
    for (int i = 0; i < DF_LAYERS; i++) {
        // attention sub-block, conv on its input and output (the output conv fused with the residual add + next norm)
        input(m, df->h, 2048, XM_NONE, 0, 2048);
        P("df_gemv_small", gemv(m, df->aconv[i], 8, df->d, 512));
        P("df_conv", k_df_conv(df->h, df->d, df->abase[i], 0, df->t1, 8, q, st));
        input(m, df->t1, 2048, XM_NONE, 0, 2048);
        P("df_gemv_qkv", gemv(m, df->qkv[i], 8, df->qkvb, 2560));
        P("df_qk", k_df_qk(df->qkvb, 2560, 1, df->q_norm[i], df->k_norm[i], df->dpos, df->Kc[i], df->Vc[i], 8, st));
        P("df_attn", k_df_attention(df->qkvb, 2560, df->Kc[i], df->Vc[i], df->dpos, df->part, df->att, 8, q, st));
        input(m, df->att, 2048, XM_NONE, 0, 2048);
        P("df_gemv_o", gemv(m, df->o[i], 8, df->t1, 2048));
        P("df_conv", k_df_conv_rms(df->t1, df->d, df->abase[i], 1, df->res, df->res, df->post_norm[i], df->h, 8, q, st));
        // MLP sub-block, same pattern; its output conv also feeds the next layer's input norm (or the final norm)
        input(m, df->h, 2048, XM_NONE, 0, 2048);
        P("df_gemv_small", gemv(m, df->mconv[i], 8, df->d, 512));
        P("df_conv", k_df_conv(df->h, df->d, df->mbase[i], 0, df->t1, 8, q, st));
        input(m, df->t1, 2048, XM_NONE, 0, 2048);
        P("df_gemv_mlp", gemv(m, df->gu[i], 8, df->gub, 12288));
        P("df_quant", input(m, df->gub, 12288, XM_SWIGLU, 8, 6144));
        P("df_gemv_mlp", gemv(m, df->down[i], 8, df->t2, 2048));
        if (i + 1 < DF_LAYERS) P("df_conv", k_df_conv_rms(df->t2, df->d, df->mbase[i], 1, df->res, df->res, df->in_norm[i + 1], df->h, 8, q, st));
        else P("df_conv", k_df_conv_rms(df->t2, df->d, df->mbase[i], 1, df->res, NULL, df->norm, df->out, 8, q, st));
    }
    // candidates: the target head on the 7 mask rows (row r of out is int8 row r of q: skip row 0 by pointer), top 16
    // each; then the selector
    QX q7 = {q.q + 2048, q.d + 2048 / 32, q.s + 2048 / 16};
    QX save = m->xq;
    m->xq = q7;
    input(m, df->out + 2048, 2048, XM_NONE, 0, 2048);
    P("df_head", gemv(m, df->hproj, 7, df->hid, 256));
    if (df->cap) {   // draft vocabulary (all allocated rows; spare ones are skipped)
        P("df_head", gemv(m, df->head, 7, df->logits, df->cap));
        P("df_topk", k_df_topk(df->logits, df->cap, df->vmap, df->cv, df->ci, df->unary, df->cand, 7, st));
    } else {
        gemv(m, m->lm_head, 7, df->logits, VOCAB);
        k_df_topk(df->logits, VOCAB, NULL, df->cv, df->ci, df->unary, df->cand, 7, st);
    }
    m->xq = save;
    P("df_select", k_df_select(df->unary, df->cand, df->hid, df->A, df->B, df->ids, df->path, df->conf, st));
}
// draft after the pending token `anchor` at position p: up to 7 tokens and their confidences (host)
void df_draft(Model *m, int anchor, int p, int *tok, float *conf) {
    Drafter *df = m->df;
    df_add_token(m, anchor);
    int ids[8] = {anchor, DF_MASK, DF_MASK, DF_MASK, DF_MASK, DF_MASK, DF_MASK, DF_MASK};
    CK(cudaMemcpyAsync(df->ids, ids, 32, cudaMemcpyHostToDevice, m->st));
    CK(cudaMemcpyAsync(df->dpos, &p, 4, cudaMemcpyHostToDevice, m->st));
    if (!df->graph) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
        df_block(m);
        CK(cudaStreamEndCapture(m->st, &g));
        CK(cudaGraphInstantiate(&df->graph, g, 0));
        cudaGraphDestroy(g);
    }
    CK(cudaGraphLaunch(df->graph, m->st));
    CK(cudaMemcpyAsync(tok, df->path, 28, cudaMemcpyDeviceToHost, m->st));
    CK(cudaMemcpyAsync(conf, df->conf, 28, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
}
