// main.c - command line: load the model, then --serve (production), one of the tools (tools.c), or the CLI generation
// loops below (plain decode with one graph per step, or speculative decode with the drafters and the window policy).
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "jade.h"

static const char *usage =
    "usage: jade --serve [-m DIR]\n"
    "  The inference engine behind jade's OpenAI-compatible server. You normally do not run it yourself: ./run.sh\n"
    "  (or the systemd unit) starts the server, which starts `jade --serve` and talks to it over stdin / stdout.\n"
    "  -m DIR            data directory with the weights (default $JADE_DATA, else ~/jade-data)\n"
    "  -h, --help        this help; --help-dev lists the developer modes\n"
    "settings: docs/ENV.md\n";

// Developer modes (benches, quality checks): docs/DEVELOPMENT.md and docs/BENCHMARKING.md
static const char *usage_dev =
    "usage: jade --ids 1,2,3 | --ids @file [options]   (developer modes)\n"
    "       jade --serve [options]   (protocol v1 on stdin / stdout, docs/serve-protocol.md)\n"
    "  -m DIR            data directory (default $JADE_DATA, else ~/jade-data)\n"
    "  -n N              tokens to generate (default 128)\n"
    "  --spec K          speculative decoding, up to K drafted tokens a pass (serve: 15)\n"
    "  --drafter D       ngram | dflash | hybrid (serve: hybrid)\n"
    "  --dump            write the last prompt row's logits to $QWEN4_LOGITS_OUT (default /tmp/jade-logits.bin)\n"
    "  --ppl             perplexity of the prompt under teacher forcing\n"
    "  --dfeval START    offline DFlash2 acceptance from position START\n"
    "environment: docs/ENV.md, \"Developer and benchmark settings\"\n";

// the data directory: -m, else $JADE_DATA, else ~/jade-data
static const char *data_dir(const char *arg) {
    if (arg) return arg;
    if (getenv("JADE_DATA") && *getenv("JADE_DATA")) return getenv("JADE_DATA");
    static char d[512];
    snprintf(d, sizeof d, "%s/jade-data", getenv("HOME") ? getenv("HOME") : ".");
    return d;
}

// The draft vocabulary list (data/dflash2/qwen4-mtp.txt, installed into the data directory): QWEN4_DF_VOCAB, else
// <data>/dflash2/qwen4-mtp.txt; NULL if it is not readable (full vocabulary)
static const char *draft_vocab_path(const char *dir) {
    if (getenv("QWEN4_DF_VOCAB")) return getenv("QWEN4_DF_VOCAB");
    static char p[600];
    snprintf(p, sizeof p, "%s/dflash2/qwen4-mtp.txt", dir);
    return access(p, R_OK) == 0 ? p : NULL;
}

// --spec: speculative decoding of n_gen tokens after the prompt (tok: the token sampled after it). The CLI version of
// serve()'s loop, with statistics; QWEN4_IDS_OUT, QWEN4_DF_LOG and QWEN4_POL_LOG record what it did.
static void generate_spec(Model *m, const int *prompt, int np, int tok, int n_gen, int spec, const char *drafter, int use_df, double t_prefill) {
    if (spec > MAXT - 1) spec = MAXT - 1;
    Ngram ng = {0};
    ng_init(&ng, m->max_ctx);
    for (int i = 0; i < np; i++) ng_push(&ng, prompt[i]);
    int nkeep = 0, emitted = 0, passes = 0, drafted = 0, accepted = 0, hist[MAXT] = {0}, n_df = 0;
    double t_draft = 0, t_verify = 0;
    int n_tw[MAXT + 1] = {0};
    FILE *dflog = getenv("QWEN4_DF_LOG") ? fopen(getenv("QWEN4_DF_LOG"), "w") : NULL;   // per draft: pos anchor 7 tokens
    FILE *idsf = getenv("QWEN4_IDS_OUT") ? fopen(getenv("QWEN4_IDS_OUT"), "w") : NULL;
    if (idsf) for (int i = 0; i < np; i++) fprintf(idsf, i ? ",%d" : "%d", prompt[i]);
    int win[MAXT], out[MAXT];
    Policy pol;
    pol_init(&pol);
    // every window size's graph and the draft graph are captured before the clock starts (as an engine does at load)
    for (int T = 1; T <= MAXT; T++) pass_graph(m, T, m->host_pos + T > IDX_TOP * 4 + 3);
    if (use_df) {
        int dt[7];
        float dcw[7];
        df_draft(m, tok, m->host_pos, dt, dcw);   // writes the draft K/V of positions host_pos.. (rewritten by the next pass)
    }
    CK(cudaStreamSynchronize(m->st));
    double ts = now();
    while (emitted < n_gen && m->host_pos + MAXT < m->max_ctx) {
        if (tok == TOK_IM_END || tok == TOK_EOS) break;
        print_token(m, tok);
        fflush(stdout);
        emitted++;
        ng_push(&ng, tok);
        if (idsf) fprintf(idsf, ",%d", tok);
        int match = 0, k = !strcmp(drafter, "dflash") ? 0 : ng_draft(&ng, spec, win + 1, &match), lookup = 0;
        float dc[7];
        if (k && !(use_df && match < 8)) {   // a prompt-lookup window: its length by the policy
            k = pol_lookup(&pol, k, match);
            lookup = k > 0;
        } else if (k && match < 4 && k > 3) k = 3;   // (no drafter: short agreement risks fewer rows)
        if (use_df && (k == 0 || match < 8) && !lookup) {   // DFlash2 unless the prompt-lookup match is long
            int dt[7];
            double td = now();
            df_draft(m, tok, m->host_pos, dt, dc);
            t_draft += now() - td;
            if (dflog) {
                fprintf(dflog, "%d %d", m->host_pos, tok);
                for (int i = 0; i < 7; i++) fprintf(dflog, " %d", dt[i]);
                fprintf(dflog, "\n");
            }
            // window length: the policy, from the selector's confidences (max softmax over each slot's candidates)
            for (int i = 0; i < 7; i++) win[1 + i] = dt[i];
            k = pol_window(&pol, dc, spec < 7 ? spec : 7);
            n_df++;
        }
        win[0] = tok;
        int T = 1 + k;
        CK(cudaMemcpyAsync(m->tokens + m->host_pos, win, T * 4, cudaMemcpyHostToDevice, m->st));
        CK(cudaMemcpyAsync(m->nkeep, &nkeep, 4, cudaMemcpyHostToDevice, m->st));
        double tv = now();
        CK(cudaGraphLaunch(pass_graph(m, T, m->host_pos + T > IDX_TOP * 4 + 3), m->st));
        CK(cudaMemcpyAsync(out, m->out_tok, T * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        t_verify += now() - tv;
        n_tw[T]++;
        int a = 0;
        while (a < k && win[1 + a] == out[a]) a++;
        if (getenv("QWEN4_POL_LOG")) fprintf(stderr, "POL %d %.4f %d\n", T, (now() - tv) * 1e3, nkeep);
        pol_observe(&pol, T, (now() - tv) * 1e3, a, lookup ? NULL : dc, lookup, match);
        int stop = 0;
        for (int i = 0; i < a && !stop; i++) {   // accepted drafts
            if (win[1 + i] == TOK_IM_END || win[1 + i] == TOK_EOS) { stop = 1; break; }
            print_token(m, win[1 + i]);
            ng_push(&ng, win[1 + i]);
            if (idsf) fprintf(idsf, ",%d", win[1 + i]);
            emitted++;
        }
        fflush(stdout);
        passes++; drafted += k; accepted += a; hist[a]++;
        nkeep = a + 1;
        m->host_pos += nkeep;
        tok = out[a];
        if (stop) break;
    }
    double te = now();
    if (dflog) fclose(dflog);
    if (idsf) fclose(idsf);
    printf("\n");
    fprintf(stderr, "[prefill %d tok %.3f s = %.0f tok/s | spec decode %d tok %.3f s = %.1f tok/s, %d passes, %.2f tok/pass, "
            "drafted %d accepted %d (%.0f%%)]\n", np, t_prefill, np / t_prefill, emitted, te - ts, emitted / (te - ts), passes,
            (double)emitted / passes, drafted, accepted, drafted ? 100.0 * accepted / drafted : 0.0);
    fprintf(stderr, "dflash drafts: %d of %d passes, %.3f ms each; verify %.3f ms per pass; host %.3f ms per pass\n", n_df, passes,
            n_df ? 1e3 * t_draft / n_df : 0.0, 1e3 * t_verify / passes, 1e3 * ((te - ts) - t_draft - t_verify) / passes);
    fprintf(stderr, "confidence bins (upper edge: accepted/tested):");
    for (int b = 0; b < POL_BINS; b++) fprintf(stderr, " %.3f:%.1f/%.1f", b < POL_BINS - 1 ? pol_edge[b] : 1.0, pol.c_ok[b], pol.c_n[b]);
    fprintf(stderr, "\ncost(t) ms:");
    for (int t = 1; t <= 9; t++) fprintf(stderr, " %d:%.2f", t, pol_cost(&pol, t));
    fprintf(stderr, "\nlookup buckets (ok/bad):");
    for (int b = 0; b < 4; b++) fprintf(stderr, " %.1f/%.1f", pol.l_ok[b], pol.l_bad[b]);
    fprintf(stderr, "\n");
    fprintf(stderr, "window sizes:");
    for (int i = 1; i <= MAXT; i++) if (n_tw[i]) fprintf(stderr, " T%d:%d", i, n_tw[i]);
    fprintf(stderr, "\n");
    if (m->df && getenv("QWEN4_DF_STAMP")) df_timeline(m);
    if (m->df && getenv("QWEN4_DF_BENCH")) df_bench(m);
    fprintf(stderr, "accepted per pass:");
    for (int i = 0; i <= spec; i++) fprintf(stderr, " %d", hist[i]);
    fprintf(stderr, "\n");
}

// plain decode: one CUDA graph per step (T = 1), recaptured only when the indexer grid grows
static void generate_plain(Model *m, const int *prompt, int np, int tok, int n_gen, double t_prefill) {
    // QWEN4_IDS_OUT=file: the prompt and the generated token ids, comma separated
    FILE *ids_out = getenv("QWEN4_IDS_OUT") ? fopen(getenv("QWEN4_IDS_OUT"), "w") : NULL;
    if (ids_out) for (int i = 0; i < np; i++) fprintf(ids_out, i ? ",%d" : "%d", prompt[i]);
    cudaGraphExec_t graph = NULL;
    int ndec = 0, graph_key = -1;
    double t2 = now();
    for (; ndec < n_gen; ndec++) {
        if (tok == TOK_IM_END || tok == TOK_EOS) break;
        print_token(m, tok);
        fflush(stdout);
        if (ids_out) fprintf(ids_out, ",%d", tok);
        if (m->host_pos >= m->max_ctx - 1) break;
        CK(cudaMemcpyAsync(m->tokens + m->host_pos, &tok, 4, cudaMemcpyHostToDevice, m->st));
        int indexed = m->host_pos + 1 > IDX_TOP * 4 + 3;
        if (prof) {
            int one = 1;
            CK(cudaMemcpyAsync(m->nkeep, &one, 4, cudaMemcpyHostToDevice, m->st));
            forward(m, 1, 1, indexed);
            commit(m, 1);
            prof_collect();
        } else if (graph_key != (indexed ? idx_grid(m->host_pos + 1) : 0)) {   // rebuilt when the indexer grid grows
            graph_key = indexed ? idx_grid(m->host_pos + 1) : 0;
            int one = 1;
            CK(cudaMemcpyAsync(m->nkeep, &one, 4, cudaMemcpyHostToDevice, m->st));
            if (graph) { cudaGraphExecDestroy(graph); graph = NULL; }
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
            forward(m, 1, 1, indexed);
            commit(m, 1);
            CK(cudaStreamEndCapture(m->st, &g));
            CK(cudaGraphInstantiate(&graph, g, 0));
            cudaGraphDestroy(g);
        }
        if (!prof) CK(cudaGraphLaunch(graph, m->st));
        m->host_pos++;
        CK(cudaMemcpyAsync(&tok, m->out_tok, 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        if (ndec == 0) t2 = now();   // exclude graph capture
    }
    double t3 = now();
    if (ids_out) fclose(ids_out);
    printf("\n");
    fprintf(stderr, "[prefill %d tok %.3f s = %.0f tok/s | decode %d tok %.3f s = %.1f tok/s]\n", np, t_prefill, np / t_prefill,
            ndec - 1, t3 - t2, (ndec - 1) / (t3 - t2));
    if (prof) {
        double tot = 0;
        for (int k = 0; k < NPROF && prof_name[k]; k++) tot += prof_ms[k];
        fprintf(stderr, "per decode step (GPU time, %d steps): total %.3f ms\n", ndec, tot / ndec);
        for (int k = 0; k < NPROF && prof_name[k]; k++)
            fprintf(stderr, "  %-12s %7.1f us  %5.1f%%\n", prof_name[k], 1000 * prof_ms[k] / ndec, 100 * prof_ms[k] / tot);
    }
}

int main(int argc, char **argv) {
    // every kernel loaded at start: a lazy load at a kernel's first launch can wait for the device to drain, so one first
    // used in the middle of a prompt (the drafter's context) stalled the prefill's queued chunks (~18 ms on a cold 30K)
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    const char *dir_arg = NULL;
    const char *ids_arg = NULL;
    int n_gen = 128, dump = 0, do_ppl = 0, spec = 0;
    const char *drafter = "ngram";
    int serve_mode = 0;   // --serve: requests on stdin (see serve.c)
    int dfeval_start = 0;   // --dfeval PROMPT_LEN: offline DFlash2 acceptance on a prompt + greedy continuation (like dflash_ref.py)
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) dir_arg = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_arg = argv[++i];
        else if (!strcmp(argv[i], "--dump")) dump = 1;
        else if (!strcmp(argv[i], "--ppl")) do_ppl = 1;
        else if (!strcmp(argv[i], "--spec") && i + 1 < argc) spec = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--drafter") && i + 1 < argc) drafter = argv[++i];
        else if (!strcmp(argv[i], "--dfeval") && i + 1 < argc) { dfeval_start = atoi(argv[++i]); spec = 7; drafter = "dflash"; }
        else if (!strcmp(argv[i], "--serve")) { serve_mode = 1; if (!spec) spec = 15; drafter = "hybrid"; ids_arg = "0"; }
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { fputs(usage, stdout); return 0; }
        else if (!strcmp(argv[i], "--help-dev")) { fputs(usage_dev, stdout); return 0; }
    }
    if (!ids_arg) { fputs(usage, stderr); return 1; }
    const char *dir = data_dir(dir_arg);
    // the weights: unsloth's GGUF of this quantization (JADE_GGUF, default UD-Q4_K_XL; UD-Q6_K_XL keeps the experts in
    // Q6_K and the embedding tables in Q8_0, for a GPU with room, like the RTX PRO 6000)
    const char *gq = getenv("JADE_GGUF") && *getenv("JADE_GGUF") ? getenv("JADE_GGUF") : "UD-Q4_K_XL";
    char s1[512], s2[512];
    snprintf(s1, sizeof s1, "%.400s/Qwen4-35B-A3B-%.40s-00001-of-00002.gguf", dir, gq);
    snprintf(s2, sizeof s2, "%.400s/Qwen4-35B-A3B-%.40s-00002-of-00002.gguf", dir, gq);
    struct stat st1, st2;
    if (stat(s1, &st1) || stat(s2, &st2)) { fprintf(stderr, "no weights %s, %s\n", s1, s2); return 1; }
    static Model model;
    Model *m = &model;
    m->serve = serve_mode;
    int use_df = spec > 0 && (!strcmp(drafter, "dflash") || !strcmp(drafter, "hybrid"));
    const char *qspec = getenv("QWEN4_QUANT") ? getenv("QWEN4_QUANT") : !strcmp(gq, "UD-Q4_K_XL") ? "exp=q4k,rt=q8" : "exp=q8,rt=q8";
    // context limit (QWEN4_MAX_CTX, rounded up to 1024) and the K/V format that fits it next to the weights and the prefill
    // buffers. On 32 GB (the 5090): bf16 to 262144, int8 to 524288, 4-bit beyond, stepped down when other processes hold
    // part of VRAM. On a larger GPU (the RTX PRO 6000's 96 GB) the PLE table moves into VRAM and the K/V cache takes the
    // most precise format that fits what is left (bf16 to the 2M limit there). QWEN4_KV=bf16|int8|q4 and QWEN4_PLE=vram|host
    // override.
    m->max_ctx = getenv("QWEN4_MAX_CTX") ? atoi(getenv("QWEN4_MAX_CTX")) : CTX_DEFAULT;
    m->max_ctx = (m->max_ctx + 1023) / 1024 * 1024;
    if (m->max_ctx < 4096) m->max_ctx = 4096;
    if (m->max_ctx > CTX_LIMIT) m->max_ctx = CTX_LIMIT;
    size_t vram_free, vram_total;
    CK(cudaMemGetInfo(&vram_free, &vram_total));
    size_t free_b = gpu_free_bytes();
    const int big = vram_total >= (size_t)48 << 30;
    m->ple_vram = getenv("QWEN4_PLE") ? !strcmp(getenv("QWEN4_PLE"), "vram") : big;
    if (getenv("QWEN4_KV")) {
        const char *k = getenv("QWEN4_KV");
        m->kvfmt = !strcmp(k, "int8") ? KV_I8 : !strcmp(k, "q4") ? KV_Q4 : KV_BF16;
    } else if (!big) {
        m->kvfmt = m->max_ctx <= 262144 ? KV_BF16 : m->max_ctx <= 524288 ? KV_I8 : KV_Q4;
        int pf_on = (!getenv("QWEN4_PREFILL") || atoi(getenv("QWEN4_PREFILL"))) && !getenv("QWEN4_FP32") &&
                    (!getenv("QWEN4_INT8") || atoi(getenv("QWEN4_INT8")));
        int pfc = getenv("QWEN4_PF_CHUNK") ? atoi(getenv("QWEN4_PF_CHUNK")) : 4096;
        if (pfc > PF_MAXT) pfc = PF_MAXT;
        if (pfc < 2 * MAXT) pfc = 2 * MAXT;
        size_t wbytes = !strcmp(gq, "UD-Q4_K_XL")
                      ? ((20582ULL + (strstr(qspec, "exp=q4k") ? 0 : 768ULL)) << 20)
                      : (size_t)st1.st_size;
        size_t base = wbytes + (m->ple_vram ? (size_t)st2.st_size : 0) + (size_t)m->max_ctx * 921 +
                      (use_df ? (576ULL << 20) : 0) + (pf_on ? pf_bytes(m->max_ctx, pfc, use_df) : 0) +
                      (serve_mode ? ((496ULL + (use_df ? 120ULL : 0)) << 20) : 0) + (640ULL << 20);
        int fmt0 = m->kvfmt;
        while (m->kvfmt < KV_Q4) {
            size_t kvb = 20ULL * (size_t)m->max_ctx * (kv_code_bytes(m->kvfmt) + kv_scale_bytes(m->kvfmt));
            if (base + kvb <= free_b) break;
            m->kvfmt++;
        }
        if (m->kvfmt != fmt0)
            fprintf(stderr, "VRAM %.1f GiB free: K/V %s -> %s (set QWEN4_KV to override)\n", free_b / 1073741824.0,
                    (const char *[]){"bf16", "int8", "q4"}[fmt0], (const char *[]){"bf16", "int8", "q4"}[m->kvfmt]);
    } else {
        // what the K/V caches of the 10 attention layers may take: the device's free memory less the weights (the
        // first shard; about the same in VRAM once repacked), ~3 GB of buffers, drafter and graphs (measured: 28 GiB at
        // 256K bf16 with UD-Q4_K_XL, 5.4 GB of it K/V), and the PLE table (the second shard) when it goes into VRAM
        const double room = (double)free_b - (double)st1.st_size - 3e9 - (m->ple_vram ? (double)st2.st_size : 0);
        m->kvfmt = KV_Q4;
        for (int f = KV_BF16; f < KV_Q4; f++)
            if (10.0 * 2 * m->max_ctx * (kv_code_bytes(f) + kv_scale_bytes(f)) <= room) { m->kvfmt = f; break; }
    }
    m->sw = m->max_ctx / 128;
    m->ss = m->max_ctx / 4;
    int *prompt = malloc((size_t)m->max_ctx * 4), np = 0;
    if (ids_arg[0] == '@') {   // --ids @file: the ids from a file (prompts longer than a command line)
        FILE *f = fopen(ids_arg + 1, "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", ids_arg + 1); return 1; }
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        char *buf = malloc(len + 1);
        fseek(f, 0, SEEK_SET);
        buf[fread(buf, 1, len, f)] = 0;
        fclose(f);
        ids_arg = buf;
    }
    for (const char *p = ids_arg; *p && np < m->max_ctx;) {
        prompt[np++] = atoi(p);
        while (*p && *p != ',') p++;
        if (*p) p++;
    }
    init_bytes();
    prof = getenv("QWEN4_PROF") != NULL;
    skip = getenv("QWEN4_SKIP");
    if (getenv("QWEN4_DUMP")) dump_file = fopen(getenv("QWEN4_DUMP"), "wb");
    if (getenv("QWEN4_TAPS")) { taps_file = fopen(getenv("QWEN4_TAPS"), "wb"); taps_buf = malloc(MAXT * 5 * 2048 * 4); }
    double t0 = now();
    model_dir = dir;
    static char rq[64];
    if (strcmp(gq, "UD-Q4_K_XL")) { snprintf(rq, sizeof rq, "requant-%.40s", gq); requant_dir = rq; }
    // default precision overrides: routed experts Q4_K (verify windows read many experts; PPL unchanged within noise)
    // and the router in Q8_0 (int8 path). QWEN4_QUANT="" keeps every tensor as in the file.
    // A larger file's experts (UD-Q6_K_XL: Q6_K) go to Q8_0 instead: next to lossless, and the prefill GEMMs take Q8_0 but
    // not Q6_K (prompts read ~27x slower with Q6_K experts)
    parse_quant(qspec);
    load(m, s1, s2);
    fprintf(stderr, "loaded in %.1f s; context %d, K/V %s\n", now() - t0, m->max_ctx, (const char *[]){"bf16", "int8", "q4"}[m->kvfmt]);
    m->int8 = getenv("QWEN4_FP32") ? 0 : getenv("QWEN4_INT8") ? atoi(getenv("QWEN4_INT8")) : ~0;   // int8 activations + dp4a (default)
    m->fuse = getenv("QWEN4_NOFUSE") == NULL;
    m->noprefetch = getenv("QWEN4_NOPREFETCH") != NULL;
    if (use_df) {
        // QWEN4_DF_WEIGHTS=orig|ft|<file>: the drafter checkpoint; orig (default) is RadixArk's, ft the same fine-tuned on
        // the target's own greedy outputs (taps as this engine computes them) over code, chat, reasoning and pi sessions
        const char *dw = getenv("QWEN4_DF_WEIGHTS");
        char wp[600];
        snprintf(wp, sizeof wp, "%s/dflash2/%s", dir, !dw || !strcmp(dw, "orig") ? "model.safetensors" : "model-ft.safetensors");
        df_load(m, !dw || !strcmp(dw, "orig") || !strcmp(dw, "ft") ? wp : dw, draft_vocab_path(dir));
        if (m->df->nbase) df_set_vocab(m, prompt, np);
    }
    if (pf_supported(m)) pf_alloc(m);   // the batched prefill's buffers (at load, so no prompt pays for them)
    if (serve_mode) {
        if (spec > MAXT - 1) spec = MAXT - 1;
        serve(m, spec, use_df);
        return 0;
    }
    if (getenv("QWEN4_BENCH")) { bench(m); return 0; }
    if (getenv("QWEN4_CHECK")) { check(m); return 0; }
    if (getenv("QWEN4_TBENCH")) return tbench(m, prompt, np);
    if (dfeval_start) return dfeval(m, prompt, np, dfeval_start);
    if (do_ppl) return ppl(m, prompt, np);

    t0 = now();
    int last, tok = prefill(m, prompt, np, &last);
    double t1 = now();
    if (prof && np > MAXT) prof_prefill(np);
    if (dump_file) { fclose(dump_file); dump_file = NULL; }
    if (dump) {   // the last prompt position's logits (fp32 [VOCAB]), for comparing builds and against the reference
        float *lg = malloc(VOCAB * 4);
        CK(cudaMemcpy(lg, m->logits + (size_t)last * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost));
        const char *path = getenv("QWEN4_LOGITS_OUT") ? getenv("QWEN4_LOGITS_OUT") : "/tmp/jade-logits.bin";
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(lg, 4, VOCAB, f); fclose(f); }
        else fprintf(stderr, "--dump: cannot write %s\n", path);
        free(lg);
    }
    if (spec > 0) generate_spec(m, prompt, np, tok, n_gen, spec, drafter, use_df, t1 - t0);
    else generate_plain(m, prompt, np, tok, n_gen, t1 - t0);
    return 0;
}
