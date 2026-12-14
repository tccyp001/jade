// model.c - weights and buffers: the two GGUF shards are mapped, every matrix is uploaded in the layout its kernels
// read (Q8_0 / Q6_K split into aligned planes, matrices that share an input stacked into one), optionally requantized
// on the CPU first (QWEN4_QUANT, cached under <data>/requant/), and every activation buffer is allocated once at load:
// nothing is allocated per request.
#include <dlfcn.h>
#include <math.h>
#include <stdarg.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "jade.h"
#include "requant.h"

size_t vram_used;
// Physical free VRAM on CUDA device 0. Queries NVML by PCI bus ID so CUDA_VISIBLE_DEVICES is respected and WSL2
// reports real host-free VRAM rather than WDDM's virtualized 32 GB quota (which pages over PCIe once physical VRAM fills).
size_t gpu_free_bytes(void) {
    typedef struct { unsigned long long total, free, used; } NvmlMem;
    static void *dev;
    static int (*mem_fn)(void *, NvmlMem *);
    static int init_done;
    CK(cudaFree(0));
    if (!init_done) {
        init_done = 1;
        void *h = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!h) h = dlopen("/usr/lib/wsl/lib/libnvidia-ml.so.1", RTLD_LAZY);
        if (h) {
            int (*nv_init)(void) = (int (*)(void))dlsym(h, "nvmlInit_v2");
            int (*by_bus)(const char *, void **) = (int (*)(const char *, void **))dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2");
            int (*mfn)(void *, NvmlMem *) = (int (*)(void *, NvmlMem *))dlsym(h, "nvmlDeviceGetMemoryInfo");
            char bus[32] = {0};
            if (nv_init && by_bus && mfn && cudaDeviceGetPCIBusId(bus, sizeof bus, 0) == cudaSuccess &&
                nv_init() == 0 && by_bus(bus, &dev) == 0)
                mem_fn = mfn;
        }
    }
    NvmlMem nm = {0};
    if (mem_fn && mem_fn(dev, &nm) == 0 && nm.total > 0) return (size_t)nm.free;
    size_t cf = 0, ct = 0;
    CK(cudaMemGetInfo(&cf, &ct));
    if (access("/dev/dxg", F_OK) == 0) return cf > (2ULL << 30) ? cf - (2ULL << 30) : 0;
    return cf;
}
void *dalloc(size_t n) {
    void *p;
    CK(cudaMalloc(&p, n));
    CK(cudaMemset(p, 0, n));
    vram_used += n;
    return p;
}
void *upload(const void *src, size_t n) {
    void *p = dalloc(n);
    CK(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice));
    return p;
}

const GTensor *tensor(Model *m, const char *fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    for (int i = 0; i < 2; i++) {
        const GTensor *t = gguf_tensor(&m->g[i], name);
        if (t) return t;
    }
    fprintf(stderr, "missing tensor %s\n", name);
    exit(1);
}

// a 1-D (or small) tensor as fp32 on the device
static float *vec(const GTensor *t) {
    int64_t n = t->ne[0] * t->ne[1] * t->ne[2];
    float *tmp = malloc(n * 4);
    for (int64_t i = 0; i < n; i++) {
        if (t->type == GGML_F32) tmp[i] = ((const float *)t->data)[i];
        else if (t->type == GGML_F16) {   // IEEE half -> float
            uint16_t hb = ((const uint16_t *)t->data)[i];
            uint32_t s = (hb >> 15) << 31, e = (hb >> 10) & 31, f = hb & 1023, u;
            if (e == 0) { float v = ldexpf((float)f, -24); tmp[i] = s ? -v : v; continue; }
            u = s | ((e + 112) << 23) | (f << 13);
            memcpy(&tmp[i], &u, 4);
        } else { fprintf(stderr, "vec: type %d\n", t->type); exit(1); }
    }
    float *d = upload(tmp, n * 4);
    free(tmp);
    return d;
}

// a weight matrix of `rows` GGUF rows of type `type` at src (host), repacked into an aligned layout where needed;
// erows = rows per expert for expert stacks (= rows otherwise)
QW mat_from(Model *m, const char *name, int type, const uint8_t *src, int64_t rows, int64_t cols, int erows) {
    QW w = {0};
    size_t rb = ggml_row_bytes(type, cols);
    w.cols = (int)cols;
    w.rows = erows;
    switch (type) {
    case GGML_Q8_0: {
        w.type = QT_Q8_0;
        int64_t nb = rows * cols / 32;
        uint8_t *tmp = upload(src, rows * rb);
        w.w = dalloc(rows * cols);
        w.s = dalloc(nb * 2);
        k_repack_q8_0(tmp, (int8_t *)w.w, (void *)w.s, nb, 0);
        CK(cudaDeviceSynchronize());
        cudaFree(tmp); vram_used -= rows * rb;
        break;
    }
    case GGML_Q6_K: {
        w.type = QT_Q6_K;
        int64_t nb = rows * cols / 256;
        uint8_t *tmp = upload(src, rows * rb);
        w.w = dalloc(nb * 128); w.s = dalloc(nb * 64); w.s2 = dalloc(nb * 16); w.s3 = dalloc(nb * 2);
        k_repack_q6_k(tmp, (uint8_t *)w.w, (uint8_t *)w.s, (int8_t *)w.s2, (void *)w.s3, nb, 0);
        CK(cudaDeviceSynchronize());
        cudaFree(tmp); vram_used -= rows * rb;
        break;
    }
    case GGML_Q4_K: w.type = QT_Q4_K; w.w = upload(src, rows * rb); break;
    case GGML_Q5_K: w.type = QT_Q5_K; w.w = upload(src, rows * rb); break;
    case GGML_BF16: w.type = QT_BF16; w.w = upload(src, rows * rb); break;
    case GGML_F32: w.type = QT_F32; w.w = upload(src, rows * rb); break;
    default: fprintf(stderr, "%s: unsupported type %d\n", name, type); exit(1);
    }
    return w;
}
// a whole tensor (rows = ne[1] * ne[2] for expert stacks)
static QW mat(Model *m, const GTensor *t, int row_lo, int row_hi) {
    int64_t cols = t->ne[0], allrows = t->ne[1] * t->ne[2];
    if (row_hi < 0) row_hi = (int)allrows;
    int64_t rows = row_hi - row_lo;
    return mat_from(m, t->name, t->type, t->data + row_lo * ggml_row_bytes(t->type, cols), rows, cols,
                    (int)(t->ne[2] > 1 ? t->ne[1] : rows));
}

// Weight precision overrides (QWEN4_QUANT="dn=q4k,attn=q5k,..."): tensors of a group are requantized on the CPU at load
// time into the given GGUF type (cached under <model dir>/requant/). Groups: dn attn hcd hcu sh exp lm.
enum { G_DN, G_ATTN, G_HCD, G_HCU, G_SH, G_EXP, G_LM, G_N };
static const char *group_name[G_N] = {"dn", "attn", "hcd", "hcu", "sh", "exp", "lm"};
static int group_type[G_N];   // 0 = keep the file's type
const char *model_dir;
const char *requant_dir = "requant";   // requant-<file> for a file other than UD-Q4_K_XL: the cache is keyed by tensor name
static int router_bf16;   // rt=bf16 (1) or rt=q8 (2): the router (+ shared gate row) in bf16, or Q8_0 for the int8 path
void parse_quant(const char *spec) {
    for (const char *p = spec; p && *p;) {
        char key[16] = {0}, val[16] = {0};
        sscanf(p, "%15[^=]=%15[^,]", key, val);
        if (!strcmp(key, "rt")) router_bf16 = !strcmp(val, "bf16") ? 1 : !strcmp(val, "q8") ? 2 : 0;
        int t = !strcmp(val, "q4k") ? GGML_Q4_K : !strcmp(val, "q5k") ? GGML_Q5_K : !strcmp(val, "q6k") ? GGML_Q6_K
              : !strcmp(val, "q8") ? GGML_Q8_0 : 0;   // q8: Q8_0, which the prefill GEMMs take (Q5_K / Q6_K they do not)
        for (int g = 0; g < G_N; g++)
            if (!strcmp(key, group_name[g])) group_type[g] = t;
        p = strchr(p, ',');
        if (p) p++;
    }
}
// rows of type `from` -> type `to` (rows of `cols` values), in parallel; cached by name
static uint8_t *requant(const char *name, int from, int to, const uint8_t *src, int64_t rows, int64_t cols) {
    size_t rb = ggml_row_bytes(to, cols), total = rows * rb;
    char path[600];
    snprintf(path, sizeof path, "%s/%s/%s-%d.bin", model_dir, requant_dir, name, to);
    uint8_t *dst = malloc(total);
    FILE *f = fopen(path, "rb");
    if (f) {
        size_t got = fread(dst, 1, total, f);
        fclose(f);
        if (got == total) return dst;
    }
    size_t rs = ggml_row_bytes(from, cols);
#pragma omp parallel
    {
        float *x = malloc(cols * 4);
#pragma omp for schedule(dynamic, 64)
        for (int64_t r = 0; r < rows; r++) {
            dequant_row(from, src + r * rs, x, cols);
            quant_row(to, x, dst + r * rb, cols);
        }
        free(x);
    }
    snprintf(path, sizeof path, "%s/%s", model_dir, requant_dir);
    mkdir(path, 0755);
    snprintf(path, sizeof path, "%s/%s/%s-%d.bin", model_dir, requant_dir, name, to);
    if ((f = fopen(path, "wb"))) { fwrite(dst, 1, total, f); fclose(f); }
    return dst;
}

// several tensors of one type stacked along rows into one matrix, so that one GEMV computes all of them; expert
// stacks are interleaved per expert (expert e = [rows of t0 for e; rows of t1 for e; ...]). group: the QWEN4_QUANT
// group whose override applies (-1: none)
static QW mat_cat_g(Model *m, int group, int n, const GTensor **t) {
    int64_t cols = t[0]->ne[0], ne = t[0]->ne[2], erows = 0;
    size_t rb = ggml_row_bytes(t[0]->type, cols);
    for (int k = 0; k < n; k++) {
        if (t[k]->type != t[0]->type || t[k]->ne[0] != cols || t[k]->ne[2] != ne) { fprintf(stderr, "mat_cat: %s mismatch\n", t[k]->name); exit(1); }
        erows += t[k]->ne[1];
    }
    uint8_t *buf = malloc(ne * erows * rb), *d = buf;
    for (int64_t e = 0; e < ne; e++)
        for (int k = 0; k < n; k++) {
            size_t n_b = t[k]->ne[1] * rb;
            memcpy(d, t[k]->data + e * n_b, n_b);
            d += n_b;
        }
    int type = t[0]->type;
    if (group >= 0 && group_type[group] && group_type[group] != type) {
        uint8_t *q = requant(t[0]->name, type, group_type[group], buf, ne * erows, cols);
        free(buf);
        buf = q;
        type = group_type[group];
    }
    QW w = mat_from(m, t[0]->name, type, buf, ne * erows, cols, (int)erows);
    free(buf);
    return w;
}
#define CATG(g, ...) mat_cat_g(m, g, sizeof((const GTensor *[]){__VA_ARGS__}) / sizeof(const GTensor *), (const GTensor *[]){__VA_ARGS__})
#define CAT(...) CATG(-1, __VA_ARGS__)
static QW M(Model *m, const char *name) { return mat(m, tensor(m, "%s", name), 0, -1); }

// K/V cache bytes of one position (both kv heads) in format f: codes, scales
size_t kv_code_bytes(int f) { return f == KV_BF16 ? 1024 : f == KV_I8 ? 512 : 256; }
size_t kv_scale_bytes(int f) { return f == KV_BF16 ? 0 : 2 * 256 / KV_GROUP(f) * 2; }
static KV kv_alloc(int f, int ctx) {
    KV c = {f};
    c.k = dalloc((size_t)ctx * kv_code_bytes(f));
    c.v = dalloc((size_t)ctx * kv_code_bytes(f));
    if (f != KV_BF16) {
        c.ks = dalloc((size_t)ctx * kv_scale_bytes(f));
        c.vs = dalloc((size_t)ctx * kv_scale_bytes(f));
    }
    return c;
}

void load(Model *m, const char *shard1, const char *shard2) {
    if (gguf_open(&m->g[0], shard1) || gguf_open(&m->g[1], shard2)) exit(1);
    char n[128];
    int64_t rec[64];
    gguf_ints(&m->g[0], "qwen4exp.attention.recurrent_layers", rec, 64);
    for (int l = 0; l < NLAYER; l++) {
        Layer *L = &m->L[l];
        L->recurrent = (int)rec[l];
        const char *hcn[2] = {"attn", "ffn"};
        for (int k = 0; k < 2; k++) {
            snprintf(n, sizeof n, "blk.%d.hc_%s_down_inject.weight", l, hcn[k]); L->hc_down[k] = CATG(G_HCD, tensor(m, "%s", n));
            snprintf(n, sizeof n, "blk.%d.hc_%s_up.weight", l, hcn[k]); L->hc_up[k] = CATG(G_HCU, tensor(m, "%s", n));
            L->hc_norm[k] = vec(tensor(m, "blk.%d.hc_%s_norm.weight", l, hcn[k]));
        }
        if (L->recurrent) {
            L->qkvz = CATG(G_DN, tensor(m, "blk.%d.attn_qkv_gate.weight", l), tensor(m, "blk.%d.ssm_beta_alpha.weight", l));
            L->ssm_out = CATG(G_DN, tensor(m, "blk.%d.ssm_out.weight", l));
            L->conv_w = vec(tensor(m, "blk.%d.ssm_conv1d.weight", l));
            L->A = vec(tensor(m, "blk.%d.ssm_a", l));
            L->dt_bias = vec(tensor(m, "blk.%d.ssm_dt.bias", l));
            L->ssm_norm = vec(tensor(m, "blk.%d.ssm_norm.weight", l));
            L->S = dalloc(32 * 128 * 128 * 4);
            L->conv_hist = dalloc(3 * 8192 * 4);
            L->qkvz_buf = dalloc(MAXT * DN_LD * 4);
            L->rec = dalloc(MAXT * 32 * 258 * 4);
        } else {
            L->wq = CATG(G_ATTN, tensor(m, "blk.%d.attn_q.weight", l), tensor(m, "blk.%d.attn_k.weight", l), tensor(m, "blk.%d.attn_v.weight", l));
            L->wo = CATG(G_ATTN, tensor(m, "blk.%d.attn_output.weight", l));
            L->iq = CAT(tensor(m, "blk.%d.indexer.q_proj.weight", l), tensor(m, "blk.%d.indexer.k_proj.weight", l));   // [q 512; k 128]
            L->q_norm = vec(tensor(m, "blk.%d.attn_q_norm.weight", l));
            L->k_norm = vec(tensor(m, "blk.%d.attn_k_norm.weight", l));
            L->iq_norm = vec(tensor(m, "blk.%d.indexer.q_norm.weight", l));
            L->ik_norm = vec(tensor(m, "blk.%d.indexer.k_norm.weight", l));
            L->kv = kv_alloc(m->kvfmt, m->max_ctx);
            L->ikc = dalloc((size_t)IK_RING * 128 * 2);
            L->bkc = dalloc((size_t)m->max_ctx / 4 * 128 * 2);
        }
        // router [256][2048] + shared-expert gate [2048] -> one F32 matrix of 257 rows
        {
            const GTensor *r = tensor(m, "blk.%d.ffn_gate_inp.weight", l), *s = tensor(m, "blk.%d.ffn_gate_inp_shexp.weight", l);
            if (router_bf16 == 2) {   // Q8_0 rows
                size_t rb = ggml_row_bytes(GGML_Q8_0, 2048);
                uint8_t *q = malloc(257 * rb);
                quant_row(GGML_Q8_0, (const float *)r->data, q, 256 * 2048);   // rows are whole blocks: one call per matrix
                quant_row(GGML_Q8_0, (const float *)s->data, q + 256 * rb, 2048);
                L->router = mat_from(m, "router", GGML_Q8_0, q, 257, 2048, 257);
                free(q);
            } else if (router_bf16) {   // round to bf16 (nearest even): half the bytes
                uint16_t *hb = malloc(257 * 2048 * 2);
                for (int i = 0; i < 257 * 2048; i++) {
                    uint32_t u;
                    memcpy(&u, i < 256 * 2048 ? (const float *)r->data + i : (const float *)s->data + i - 256 * 2048, 4);
                    hb[i] = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                }
                L->router = (QW){QT_BF16, 257, 2048, upload(hb, 257 * 2048 * 2), 0, 0, 0};
                free(hb);
            } else {
                float *buf = dalloc(257 * 2048 * 4);
                CK(cudaMemcpy(buf, r->data, 256 * 2048 * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(buf + 256 * 2048, s->data, 2048 * 4, cudaMemcpyHostToDevice));
                L->router = (QW){QT_F32, 257, 2048, (const uint8_t *)buf, 0, 0, 0};
            }
        }
        L->gate = CATG(G_EXP, tensor(m, "blk.%d.ffn_gate_exps.weight", l), tensor(m, "blk.%d.ffn_up_exps.weight", l));   // [gate; up]
        L->down = CATG(G_EXP, tensor(m, "blk.%d.ffn_down_exps.weight", l));
        L->sh_gate = CATG(G_SH, tensor(m, "blk.%d.ffn_gate_shexp.weight", l), tensor(m, "blk.%d.ffn_up_shexp.weight", l));
        L->sh_down = CATG(G_SH, tensor(m, "blk.%d.ffn_down_shexp.weight", l));
        fprintf(stderr, "\rloading layer %d/%d  vram %.1f GiB", l + 1, NLAYER, vram_used / 1073741824.0);
    }
    m->out_norm = vec(tensor(m, "output_hc_norm.weight"));
    m->out_down = CATG(G_HCD, tensor(m, "output_hc_down.weight"));
    m->out_up = CATG(G_HCU, tensor(m, "output_hc_up.weight"));
    m->lm_head = CATG(G_LM, tensor(m, "output.weight"));
    const GTensor *e = tensor(m, "token_embd.weight");
    if (e->type != GGML_IQ4_NL && e->type != GGML_Q8_0) { fprintf(stderr, "token_embd: type %d, not IQ4_NL or Q8_0\n", e->type); exit(1); }
    m->embed = upload(e->data, e->nbytes);

    // PLE: the 11.5 GB n-gram table lives in pinned host memory, where the GPU reads its rows over PCIe, or in VRAM on a
    // GPU with room for it (m->ple_vram: 48 GB or more, QWEN4_PLE=vram|host overrides)
    m->ple_key = M(m, "blk.1.ple_key.weight");
    m->ple_value = M(m, "blk.1.ple_value.weight");
    m->ple_nk = vec(tensor(m, "blk.1.ple_norm_key.weight"));
    m->ple_nq = vec(tensor(m, "blk.1.ple_norm_query.weight"));
    m->ple_nc = vec(tensor(m, "blk.1.ple_norm_conv.weight"));
    m->ple_conv = vec(tensor(m, "blk.1.ple_conv1d.weight"));
    m->ple_hist = dalloc(9 * 8192 * 4);
    const GTensor *pt = tensor(m, "per_layer_token_embd.weight");
    if (pt->type != GGML_IQ4_NL && pt->type != GGML_Q8_0) { fprintf(stderr, "per_layer_token_embd: type %d, not IQ4_NL or Q8_0\n", pt->type); exit(1); }
    k_set_table_types(e->type == GGML_Q8_0, pt->type == GGML_Q8_0);
    k_df_set_embed_q8(e->type == GGML_Q8_0);
    if (m->ple_vram) {
        fprintf(stderr, "\nloading PLE table (%.1f GB) into VRAM...", pt->nbytes / 1e9);
        m->ple_table = dalloc(pt->nbytes);
        for (size_t off = 0; off < pt->nbytes; off += 1 << 30) {
            size_t n = pt->nbytes - off < (1u << 30) ? pt->nbytes - off : (1u << 30);
            CK(cudaMemcpy(m->ple_table + off, pt->data + off, n, cudaMemcpyHostToDevice));
        }
    } else {
        fprintf(stderr, "\nloading PLE table (%.1f GB) into pinned RAM...", pt->nbytes / 1e9);
        uint8_t *host;
        CK(cudaHostAlloc((void **)&host, pt->nbytes, cudaHostAllocMapped));
        for (size_t off = 0; off < pt->nbytes; off += 1 << 30) {
            size_t n = pt->nbytes - off < (1u << 30) ? pt->nbytes - off : (1u << 30);
            memcpy(host + off, pt->data + off, n);
        }
        CK(cudaHostGetDevicePointer((void **)&m->ple_table, host, 0));
    }
    int64_t tmp[16];
    gguf_ints(&m->g[0], "qwen4exp.ple.layer_multipliers", tmp, 3);
    for (int i = 0; i < 3; i++) m->hash.mult[i] = tmp[i];
    gguf_ints(&m->g[0], "qwen4exp.ple.head_vocab_sizes", tmp, 16);
    for (int i = 0; i < 16; i++) m->hash.size[i] = tmp[i];
    gguf_ints(&m->g[0], "qwen4exp.ple.head_offsets", tmp, 16);
    for (int i = 0; i < 16; i++) m->hash.offset[i] = tmp[i];
    m->hash.eos = gguf_int(&m->g[0], "qwen4exp.ple.eos_token_id", 248044);

    // RoPE table (partial rotary: 64 of 256 dims, theta 1e7)
    double theta = gguf_float(&m->g[0], "qwen4exp.rope.freq_base", 1e7);
    float *rope;
    CK(cudaHostAlloc((void **)&rope, (size_t)m->max_ctx * ROPE_DIM * 4, cudaHostAllocDefault));
    for (int p = 0; p < m->max_ctx; p++)
        for (int i = 0; i < ROPE_DIM / 2; i++) {
            double f = p / pow(theta, 2.0 * i / ROPE_DIM);
            rope[(size_t)p * ROPE_DIM + i] = (float)cos(f);
            rope[(size_t)p * ROPE_DIM + ROPE_DIM / 2 + i] = (float)sin(f);
        }
    m->rope = upload(rope, (size_t)m->max_ctx * ROPE_DIM * 4);
    m->rope_host = rope;

    // activation buffers
    m->hbuf[0] = dalloc(MAXT * 8192 * 4); m->hbuf[1] = dalloc(MAXT * 8192 * 4); m->h = m->hbuf[0];
    m->rn = dalloc(MAXT * HC * 4);
    m->hc_ws = dalloc((size_t)MAXT * (260 + 1) * 16 * 4); m->hc_cnt = dalloc(16 * 4); m->xn = dalloc(MAXT * 8192 * 4); m->mix = dalloc(MAXT * 8192 * 4);
    m->o[0] = dalloc(MAXT * HC_O * 4); m->o[1] = dalloc(MAXT * HC_O * 4);
    m->x = dalloc(MAXT * 2048 * 4); m->y = dalloc(MAXT * 2048 * 4); m->dn_out = dalloc(MAXT * 4096 * 4);
    m->qg = dalloc(MAXT * ATT_LD * 4); m->iqk = dalloc(MAXT * 640 * 4);
    m->qbuf = dalloc(MAXT * 16 * 256 * 4); m->iqbuf = dalloc(MAXT * 4 * 128 * 4);
    m->part = dalloc((size_t)MAXT * 16 * 64 * 258 * 4);   // [T][16 heads][splits <= 64][258]
    m->attn_out = dalloc(MAXT * 4096 * 4);
    m->score = dalloc((size_t)MAXT * m->ss * 4); m->sel = dalloc((size_t)MAXT * m->sw * 4);
    m->mlog = dalloc(MAXT * 257 * 4); m->wts = dalloc(MAXT * 8 * 4);
    m->gu = dalloc(MAXT * 9 * 1024 * 4); m->ye = dalloc(MAXT * 8 * 2048 * 4);
    m->sh = dalloc(MAXT * 2048 * 4);
    m->emb = dalloc(MAXT * 2048 * 4); m->pkey = dalloc(MAXT * 8192 * 4); m->pval = dalloc(MAXT * 2048 * 4);
    m->pval8 = dalloc(MAXT * 8192 * 4); m->pvn = dalloc(MAXT * 8192 * 4);
    m->logits = dalloc((size_t)MAXT * VOCAB * 4);
    m->tokens = dalloc((size_t)m->max_ctx * 4); m->pos = dalloc(4); m->nkeep = dalloc(4); m->out_tok = dalloc(MAXT * 4);
    for (int T = 1; T <= MAXT; T++) {   // identity plans for dense matmuls
        Plan *p = calloc(1, sizeof(Plan));
        p->n_groups = 1; p->np[0] = T;
        for (int i = 0; i < T; i++) p->in_row[0][i] = p->out_row[0][i] = (short)i;
        m->dense_plan[T] = upload(p, sizeof(Plan));
        for (int i = 0; i < T; i++) p->in_row[0][i] = (short)(T * 8 + i);   // shared expert rows of gu
        m->shared_plan[T] = upload(p, sizeof(Plan));
        free(p);
    }
    m->plan_gu = dalloc(sizeof(Plan)); m->plan_down = dalloc(sizeof(Plan)); m->route_counter = dalloc(4); m->samp = dalloc(sizeof(SampleP));
    CommitTab *ct = &m->ctab;
    for (int l = 0; l < NLAYER; l++) {
        Layer *L = &m->L[l];
        if (!L->recurrent) continue;
        ct->hist[ct->n_conv] = L->conv_hist; ct->rows[ct->n_conv] = L->qkvz_buf; ct->ld[ct->n_conv] = DN_LD; ct->len[ct->n_conv++] = 3;
        ct->S[ct->n_dn] = L->S; ct->rec[ct->n_dn++] = L->rec;
    }
    ct->hist[ct->n_conv] = m->ple_hist; ct->rows[ct->n_conv] = m->pvn; ct->ld[ct->n_conv] = 8192; ct->len[ct->n_conv++] = 9;
    // int8 activations: up to MAXT rows of 10240 (the DFlash2 taps are the widest input)
    m->xq.q = dalloc(MAXT * 10240); m->xq.d = dalloc(MAXT * 10240 / 32 * 4); m->xq.s = dalloc(MAXT * 10240 / 16 * 4);
    CK(cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking));

    // vocabulary for detokenization
    for (int i = 0; i < VOCAB; i++) m->vocab_len[i] = 0;
    const char *s;
    uint64_t len = gguf_str_at(&m->g[0], "tokenizer.ggml.tokens", 0, &s);
    for (int i = 0; i < VOCAB && len; i++) {   // walk the array once
        m->vocab_str[i] = s;
        m->vocab_len[i] = (int)len;
        s += len;
        len = *(const uint64_t *)s;
        s += 8;
    }
    fprintf(stderr, " done. VRAM %.1f GiB\n", vram_used / 1073741824.0);
}

// ---------------------------------------------------------------------------------------------------------------
// detokenization (the CLI prints text; the server detokenizes itself): GPT-2 byte-level BPE maps every byte to a printable code point; invert that map
static int byte_of_cp[512];
void init_bytes(void) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        byte_of_cp[printable ? b : 256 + n++] = b;
    }
}
void print_token(Model *m, int id) {
    const unsigned char *s = (const unsigned char *)m->vocab_str[id];
    int n = m->vocab_len[id];
    if (n > 2 && s[0] == '<' && s[n - 1] == '>' && s[1] == '|') { fwrite(s, 1, n, stdout); return; }   // special token
    for (int i = 0; i < n;) {   // decode UTF-8 code point, map back to a byte
        int cp, k;
        if (s[i] < 0x80) { cp = s[i]; k = 1; }
        else if ((s[i] & 0xE0) == 0xC0) { cp = ((s[i] & 0x1F) << 6) | (s[i + 1] & 0x3F); k = 2; }
        else { cp = ((s[i] & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); k = 3; }
        putchar(cp < 512 ? byte_of_cp[cp] : '?');
        i += k;
    }
}
