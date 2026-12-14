// jade.h - the host side's shared types, constants and module interfaces.
//
// jade is a single-session inference engine for Qwen4-35B-A3B (GGUF "qwen4exp") on one RTX 5090. The model, per layer
// (h is the 4-stream hyper-connection residual, 4 x 2048 floats per token):
//   [layer 1 only] h += PLE(h, n-gram embedding of the last 1..3 tokens)
//   x = hc_read(h);  y = DeltaNet(x) or Attention(x);  h = hc_write(h, y)
//   x = hc_read(h);  y = MoE(x);                       h = hc_write(h, y)
// then logits = lm_head(mixer(h)).
//
// Every forward call processes a "window" of T <= MAXT tokens at positions pos..pos+T-1. A window may later be
// partially rejected (speculative decoding), so it does not advance recurrent state by itself unless told to
// (write_state); commit() then folds in the first n rows. Prompt chunks and plain decode use write_state = 1.
//
// Host modules (docs/ARCHITECTURE.md has the full picture):
//   model.c    weights: GGUF load, repacking, requantization, K/V caches, activation buffers, detokenization
//   forward.c  the decode window: forward(), commit(), step(), the verify-window CUDA graphs
//   image.c    image input: vision rows over the prompt's image pads, M-RoPE table rows
//   prefill.c  the batched prompt path: chunked GEMM prefill over two lanes (kernels in prefill_kernels.cu)
//   drafter.c  the DFlash2 block drafter: weights, draft vocabulary, context K/V, the draft graph
//   policy.c   the prompt-lookup (n-gram) drafter and the draft-window policy
//   serve.c    --serve: protocol v1 over stdin / stdout, prefix checkpoints, cancel (docs/serve-protocol.md)
//   prof.c     QWEN4_PROF / QWEN4_STAMP / QWEN4_SKIP / QWEN4_SYNC instrumentation and the clock
//   tools.c    QWEN4_BENCH, QWEN4_CHECK, QWEN4_TBENCH, --ppl, --dfeval and the drafter timelines
//   main.c     command line, the CLI generation loops (plain and speculative)
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "gguf.h"
#include "kernels.h"
#include "safet.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define NLAYER 40
#define VOCAB 248320
#define TOK_EOS 248044      // <|endoftext|>
#define TOK_IM_END 248046   // <|im_end|>

// ---------------------------------------------------------------------------------------------------------------
// drafter_kernels.cu
// ---------------------------------------------------------------------------------------------------------------
void k_df_set_embed_q8(int q8);
void k_df_embed(const uint8_t *table, const int *ids, float *out, int n, cudaStream_t st);
void k_df_rms(const float *x, int64_t ldx, const float *res, float *res_out, const float *w, float *out, int64_t ldo, int n, QX xq,
              cudaStream_t st);
void k_df_conv(const float *x, const float *d, const float *base, int side, float *out, int n, QX xq, cudaStream_t st);
void k_df_conv_rms(const float *x, const float *d, const float *base, int side, const float *res, float *res_out, const float *w, float *out,
                   int n, QX xq, cudaStream_t st);
void k_df_qk(float *qkv, int ld, int has_q, const float *q_norm, const float *k_norm, const int *pos, void *Kc, void *Vc, int n, cudaStream_t st);
void k_df_attention(const float *qkv, int ld, const void *Kc, const void *Vc, const int *pos, float *part, float *out, int n, QX xq,
                    cudaStream_t st);
size_t df_part_floats(int n);
void k_df_attn_only(const float *qkv, int ld, const void *Kc, const void *Vc, const int *pos, float *part, int which, cudaStream_t st);
void k_df_topk(const float *logits, int vocab, const int *map, float *cv, int *ci, float *val, int *idx, int n, cudaStream_t st);
void k_df_gemv4(QW W, QX xq, int T, float *y, int64_t ldy, cudaStream_t st);
void k_df_gemv4_init(void);
void k_df_select(const float *unary, const int *cand, const float *hid, const void *A, const void *B, const int *anchor, int *out_tok,
                 float *out_conf, cudaStream_t st);

// ---------------------------------------------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------------------------------------------
// DFlash2 block drafter (docs/drafters-spec.md section 2): 5 layers fed by the target's hc reads of layers 20..36
#define DF_LAYERS 5
#define DF_MASK 248077
typedef struct {
    QW fc, hproj, kv[DF_LAYERS], qkv[DF_LAYERS], o[DF_LAYERS], aconv[DF_LAYERS], mconv[DF_LAYERS], gu[DF_LAYERS], down[DF_LAYERS];
    float *hidden_norm, *norm, *in_norm[DF_LAYERS], *post_norm[DF_LAYERS], *q_norm[DF_LAYERS], *k_norm[DF_LAYERS], *abase[DF_LAYERS], *mbase[DF_LAYERS];
    void *A, *B;   // selector codebooks, bf16 [VOCAB][256]
    uint16_t *Kc[DF_LAYERS], *Vc[DF_LAYERS];   // draft KV cache, bf16 [DF_RING][2][128], by position mod DF_RING
    float *taps, *craw, *c, *kvb, *x0, *res, *h, *t1, *t2, *d, *qkvb, *att, *gub, *out, *logits, *cv, *unary, *hid, *conf, *part;
    int *ci, *cand, *ids, *dpos, *path;
    cudaGraphExec_t graph;
    // draft vocabulary: the candidates' head rows come from a copy of these rows of output.weight only
    int *base, nbase;   // the base frequency list (host)
    QW head;            // [nv][2048] rows of output.weight
    int *vmap, nv, cap; // device: token id of each row (-1: spare); rows in use, rows allocated
    int nv0, *rowid;    // rows of the loaded vocabulary (df_vocab_reset goes back to them); host: token id of each row
    uint8_t *in;        // host: token is in the vocabulary
    int headq;          // GGUF type of the copy (-1: QT_Q4D)
    uint8_t *h4w;       // QT_Q4D: host copies of the planes
    uint16_t *h4s;
    uint8_t *rowtmp;
} Drafter;

// Image input (serve: G ... img=): the vision tower's rows replace the embeddings of the prompt's <|image_pad|> runs,
// which take M-RoPE positions (img_rope). PLE keeps reading the pad token ids, as the reference model does.
#define IMG_TOKEN 248056
#define IMG_MAX 256
typedef struct {
    int n;                                           // images of the prompt being prefilled (0 outside prefill)
    int start[IMG_MAX], gh[IMG_MAX], gw[IMG_MAX];    // first cell, merged grid (gh * gw rows)
    size_t off[IMG_MAX];                             // first row in emb
    uint64_t hash[IMG_MAX];                          // content hash (prefix checkpoints compare it)
    uint16_t *emb, *emb_dev;                         // bf16 rows [][2048], host-mapped, and their device view
    size_t cap;                                      // rows emb holds
    int tn, tstart[IMG_MAX], tgh[IMG_MAX], tgw[IMG_MAX];   // the runs the RoPE table rows are built for
    float *stage;                                    // pinned: gathered RoPE rows on their way to the table
    size_t stage_cap;
} Img;

typedef struct {
    int recurrent;
    QW hc_down[2], hc_up[2];      // [0] before the mixer, [1] before the MoE
    float *hc_norm[2];
    // Gated DeltaNet
    QW qkvz, ssm_out;            // qkvz = [qkv z beta alpha]
    float *conv_w, *A, *dt_bias, *ssm_norm;
    float *S, *conv_hist, *qkvz_buf, *rec;
    // attention
    QW wq, wo, iq;               // wq = [q+gate k v], iq = indexer [q; k]
    float *q_norm, *k_norm, *iq_norm, *ik_norm;
    KV kv;                       // K/V cache [max_ctx]
    void *ikc, *bkc;             // indexer: raw keys (ring of IK_RING rows), block keys [max_ctx / 4]
    // MoE
    QW router, gate, down, sh_gate, sh_down;   // gate = [gate; up] per expert, sh_gate = [gate; up]
} Layer;

typedef struct {
    GGUF g[2];
    Layer L[NLAYER];
    const uint8_t *embed;
    QW out_down, out_up, lm_head;
    float *out_norm;
    // PLE (layer 1)
    QW ple_key, ple_value;
    float *ple_nk, *ple_nq, *ple_nc, *ple_conv, *ple_hist;
    uint8_t *ple_table;           // device pointer to the host-mapped table
    PleHash hash;
    float *rope;                  // [max_ctx][32 cos | 32 sin] by cell: plain positions, M-RoPE ones for image prompts
    float *rope_host;             // the plain table (pinned)
    Img img;
    // activations
    float *hc_ws;
    unsigned *hc_cnt;
    float *h, *hbuf[2], *rn, *xn, *o[2], *mix, *x, *y, *dn_out, *qg, *iqk, *qbuf, *iqbuf, *part, *attn_out, *score;
    uint32_t *sel;
    float *mlog, *wts, *gu, *ye, *sh, *emb, *pkey, *pval, *pval8, *pvn, *logits;
    CommitTab ctab;
    Drafter *df;
    struct Pf *pf, *pfl[2];       // batched prefill: the chunk being issued; the buffers of each lane (see prefill.c)
    Plan *dense_plan[MAXT + 1], *shared_plan[MAXT + 1], *plan_gu, *plan_down;
    // current matmul input (see input()): fp32 source with its transform, and the int8 copy when int8 is on
    int int8, fuse, noprefetch, serve;        // fuse: QWEN4_NOFUSE=1 turns off the multi-op launches (for A/B checks)
    unsigned *route_counter;
    SampleP *samp;   // the running request's sampling (zeroed: greedy)
    QX xq;
    const float *cx;
    int64_t cldx;
    int cmode;
    int *tokens, *pos, *nkeep, *out_tok;
    int host_pos;
    int max_ctx;      // context limit (QWEN4_MAX_CTX, a multiple of 1024): sizes the caches, the scores and the bitmaps
    int kvfmt;        // K/V cache format (KV_*)
    int ple_vram;     // the PLE table in VRAM (GPUs with room: 48 GB or more) instead of pinned host memory
    int sw;           // words of a selection bitmap row (max_ctx / 128)
    int64_t ss;       // floats of a decode score row (max_ctx / 4)
    cudaStream_t st;
    const char *vocab_str[VOCAB];
    int vocab_len[VOCAB];
} Model;

// ---------------------------------------------------------------------------------------------------------------
// model.c
// ---------------------------------------------------------------------------------------------------------------
extern size_t vram_used;
extern const char *requant_dir;   // its subdirectory of requantized matrices
extern const char *model_dir;   // the data directory: GGUF shards, requant/ cache, dflash2/, vision/
void *dalloc(size_t n);
void *upload(const void *src, size_t n);
const GTensor *tensor(Model *m, const char *fmt, ...);
QW mat_from(Model *m, const char *name, int type, const uint8_t *src, int64_t rows, int64_t cols, int erows);
void parse_quant(const char *spec);
size_t kv_code_bytes(int f);
size_t kv_scale_bytes(int f);
size_t gpu_free_bytes(void);
void load(Model *m, const char *shard1, const char *shard2);
void init_bytes(void);
void print_token(Model *m, int id);

// ---------------------------------------------------------------------------------------------------------------
// forward.c
// ---------------------------------------------------------------------------------------------------------------
extern FILE *taps_file;   // QWEN4_TAPS
extern float *taps_buf;
extern FILE *dump_file;   // QWEN4_DUMP
void input(Model *m, const float *x, int64_t ldx, int mode, int rows, int cols);
QX qx(Model *m);
void mm(Model *m, QW W, const Plan *plan, int ngroups, int np, float *y, int64_t ldy);
void gemv(Model *m, QW W, int T, float *y, int64_t ldy);
void hc_read(Model *m, QW down, QW up, float *o, int T);
int idx_grid(int n);
void forward(Model *m, int T, int write_state, int indexed);
void commit(Model *m, int write_state);
void step(Model *m, const int *toks, int T);
cudaGraphExec_t pass_graph(Model *m, int T, int indexed);

// ---------------------------------------------------------------------------------------------------------------
// image.c
// ---------------------------------------------------------------------------------------------------------------
void img_inject(Model *m, float *h, int p0, int T);
int img_load(Model *m, const char *path, const int *ids, int n, const char **err);
void img_rope(Model *m);

// ---------------------------------------------------------------------------------------------------------------
// drafter.c
// ---------------------------------------------------------------------------------------------------------------
void df_load(Model *m, const char *path, const char *vocab_path);
void df_set_vocab(Model *m, const int *extra, int n);
void df_add_tokens(Model *m, const int *ids, int n);
void df_vocab_reset(Model *m);
void df_ctx(Model *m, int T);
void df_block(Model *m);
void df_draft(Model *m, int anchor, int p, int *tok, float *conf);

// ---------------------------------------------------------------------------------------------------------------
// prefill.c
// ---------------------------------------------------------------------------------------------------------------
size_t pf_bytes(int max_ctx, int chunk, int use_df);
int pf_chunk(const Model *m);
int pf_supported(Model *m);
void pf_alloc(Model *m);
void pf_run(Model *m, const int *toks, int n);
void pf_logits(Model *m, int r0, int n);
void prefill_to(Model *m, const int *toks, int n);
int prefill(Model *m, const int *toks, int n, int *row);

// ---------------------------------------------------------------------------------------------------------------
// policy.c: the prompt-lookup drafter and the draft-window policy
// ---------------------------------------------------------------------------------------------------------------
typedef struct {
    int *tok, n, cap, *head, *next;
} Ngram;
void ng_init(Ngram *g, int cap);
void ng_push(Ngram *g, int t);
int ng_draft(const Ngram *g, int kmax, int *out, int *match);

#define POL_MAXT MAXT
#define POL_BINS 9
extern const float pol_edge[POL_BINS - 1];
typedef struct {
    double base[POL_MAXT + 1], scale;
    double c_ok[POL_BINS], c_n[POL_BINS];
    double l_ok[4], l_bad[4];
} Policy;
void pol_init(Policy *p);
double pol_cost(const Policy *p, int t);
int pol_window(const Policy *p, const float *conf, int n);
int pol_lookup(const Policy *p, int n, int match);
void pol_observe(Policy *p, int t, double ms, int accepted, const float *conf, int lookup, int match);

// ---------------------------------------------------------------------------------------------------------------
// serve.c
// ---------------------------------------------------------------------------------------------------------------
void serve(Model *m, int spec, int use_df);

// ---------------------------------------------------------------------------------------------------------------
// prof.c: instrumentation. Every kernel group of the forward is issued through P(name, stmt), which can skip it
// (QWEN4_SKIP), stamp a timestamp kernel before it (QWEN4_STAMP, inside a captured graph), time it with events
// (QWEN4_PROF, uncaptured) or synchronize after it (QWEN4_SYNC). All of it is off by default and costs one branch.
// ---------------------------------------------------------------------------------------------------------------
#define NPROF 64
extern int prof;
extern const char *prof_name[NPROF];
extern double prof_ms[NPROF];
extern int prof_n;
extern const char *skip;
extern unsigned long long *stamp_dev;
extern const char *stamp_name[4096];
extern int stamp_n;
extern int sync_debug;
void prof_mark(Model *m, const char *name, int begin);
void prof_collect(void);
void prof_prefill(int np);
int skipped(const char *name);
void stamp(Model *m, const char *name);
double now(void);
#define P(name, stmt) do { if (skipped(name)) break; stamp(m, name); prof_mark(m, name, 1); stmt; prof_mark(m, name, 0); \
    if (sync_debug < 0) sync_debug = getenv("QWEN4_SYNC") != NULL; \
    if (sync_debug) { cudaError_t e_ = cudaStreamSynchronize(m->st); if (e_) { fprintf(stderr, "fault in %s: %s\n", name, cudaGetErrorString(e_)); exit(1); } } } while (0)

// ---------------------------------------------------------------------------------------------------------------
// tools.c
// ---------------------------------------------------------------------------------------------------------------
void bench(Model *m);
void check(Model *m);
int tbench(Model *m, const int *prompt, int np);
int dfeval(Model *m, const int *prompt, int np, int start);
int ppl(Model *m, const int *prompt, int np);
void df_timeline(Model *m);
void df_bench(Model *m);
