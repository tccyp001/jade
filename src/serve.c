// serve.c - the engine's production loop.
// ---------------------------------------------------------------------------------------------------------------
// --serve: the model stays loaded and serves requests over stdin / stdout, protocol v1 (docs/serve-protocol.md):
//   G id=.. max=.. temp=.. top_p=.. top_k=.. seed=.. stop=a,b ck=p,q ids=a,b,...   ->  T id=.. a,b,...  (per verify pass)
//   C id=..  (cancel)                                                          ->  E id=.. reason=.. reused=.. ...
// Requests run one at a time; lines that arrive meanwhile are read between verify passes (a cancel takes effect at
// once, a G waits in a queue). Reuse: after every prefill the recurrent state (everything in the commit table) is
// copied into a checkpoint slot with its tokens; a prompt that extends a slot's tokens restores it and prefills only
// the rest (attention / indexer K/V are positional and stay valid below it; the draft K/V ring does while fewer than
// DF_RING - 2048 positions were written past it, else drafts are worse for the first 2048 new positions). A request
// that reused a slot writes its own checkpoint back into that slot (the conversation moved on), any other into the
// least recently used.
// Shared prefixes: ck= names prompt positions that other sessions share (the end of the system prompt and tools). The
// prefill stops at each one past the restored position and saves it into a prefix slot, kept apart from the
// conversations' LRU, so that a new session restores it and prefills only its own part. It is reused under the same
// rules as any slot, and it also keeps the drafter's K/V of the DF_WIN positions below it: a new session drafts as the
// cold prefill would have, however far the ring has moved on since.
// The draft-window policy starts afresh for every request, so an identical request repeats exactly.
// ---------------------------------------------------------------------------------------------------------------
#include <poll.h>
#include <string.h>
#include <unistd.h>

#include "jade.h"

#define SRV_SLOTS 4    // conversations' checkpoints (LRU)
#define SRV_PREFIX 3   // shared-prefix checkpoints (ck=, their own LRU)
#define SRV_CK 4       // ck= positions of a request at most
typedef struct {
    float *hist[MAX_COMMIT], *S[MAX_COMMIT];
    void *ik[NLAYER];          // the attention layers' raw indexer key rings (the open block's rows below n)
    uint16_t *dk[DF_LAYERS], *dv[DF_LAYERS];   // prefix slots: the drafter's bf16 K/V of positions n - DF_WIN .. n - 1 (else NULL)
    int *tok, n;
    uint64_t at;               // how the state was computed: the hash chain of its prefill's cuts (see kv_at)
    int nimg;                  // the images among the tokens, by content hash
    uint64_t ihash[IMG_MAX];
    long long used;
} SrvSlot;
typedef struct {   // a line reader over fd 0 that can be polled without blocking
    char *buf;
    size_t len, cap;
    int eof;
} SrvIn;
// the next complete line (without '\n', in a malloc'd string), or NULL: none yet (wait = 0) or end of input
static char *srv_line(SrvIn *in, int wait) {
    for (;;) {
        char *nl = in->len ? memchr(in->buf, '\n', in->len) : NULL;
        if (nl) {
            size_t n = nl - in->buf;
            char *l = malloc(n + 1);
            memcpy(l, in->buf, n);
            l[n] = 0;
            memmove(in->buf, nl + 1, in->len - n - 1);
            in->len -= n + 1;
            return l;
        }
        if (in->eof) return NULL;
        if (!wait) {
            struct pollfd pf = {0, POLLIN, 0};
            if (poll(&pf, 1, 0) <= 0) return NULL;
        }
        if (in->cap - in->len < 65536) in->buf = realloc(in->buf, in->cap = in->cap * 2 + 65536);
        ssize_t r = read(0, in->buf + in->len, in->cap - in->len);
        if (r <= 0) in->eof = 1;
        else in->len += r;
    }
}
static const char *srv_val(const char *line, const char *key) {   // the value after " key=" (or at the start), or NULL
    size_t k = strlen(key);
    for (const char *p = line; (p = strstr(p, key)); p++)
        if ((p == line || p[-1] == ' ') && p[k] == '=') return p + k + 1;
    return NULL;
}
static int srv_ids(const char *v, int *out, int max) {   // comma-separated ids up to a space or the end
    int n = 0;
    while (v && *v && *v != ' ' && n < max) {
        char *e;
        long x = strtol(v, &e, 10);
        if (e == v) break;
        out[n++] = (int)x;
        v = *e == ',' ? e + 1 : e;
    }
    return n;
}
static uint64_t srv_chain(uint64_t h, int cut) {   // splitmix64 of the chain so far and the next cut
    uint64_t z = h + 0x9E3779B97F4A7C15ull * (uint64_t)(cut + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static void srv_dcopy(Model *m, void *keep, void *live, size_t bytes, int save) {
    CK(cudaMemcpyAsync(save ? keep : live, save ? live : keep, bytes, cudaMemcpyDeviceToDevice, m->st));
}
// the live state into slot s (save) or back from it, at position s->n
static void srv_copy(Model *m, SrvSlot *s, int save) {
    CommitTab *ct = &m->ctab;
    for (int i = 0; i < ct->n_conv; i++) srv_dcopy(m, s->hist[i], ct->hist[i], (size_t)ct->len[i] * 8192 * 4, save);
    for (int i = 0; i < ct->n_dn; i++) srv_dcopy(m, s->S[i], ct->S[i], 32 * 128 * 128 * 4, save);
    for (int i = 0; i < NLAYER; i++)
        if (s->ik[i]) srv_dcopy(m, s->ik[i], m->L[i].ikc, IK_RING * 128 * 2, save);
    int lo = s->n > DF_WIN ? s->n - DF_WIN : 0;
    for (int p = lo; s->dk[0] && p < s->n;) {   // the draft ring's rows of positions lo .. n - 1 (two runs where it wraps)
        int r = p % DF_RING, c = s->n - p < DF_RING - r ? s->n - p : DF_RING - r;
        for (int i = 0; i < DF_LAYERS; i++) {
            srv_dcopy(m, s->dk[i] + (size_t)(p - lo) * 256, m->df->Kc[i] + (size_t)r * 256, (size_t)c * 256 * 2, save);
            srv_dcopy(m, s->dv[i] + (size_t)(p - lo) * 256, m->df->Vc[i] + (size_t)r * 256, (size_t)c * 256 * 2, save);
        }
        p += c;
    }
}
void serve(Model *m, int spec, int use_df) {
    CommitTab *ct = &m->ctab;
    SrvSlot slot[SRV_SLOTS + SRV_PREFIX];   // conversations, then shared prefixes
    for (int k = 0; k < SRV_SLOTS + SRV_PREFIX; k++) {
        for (int i = 0; i < ct->n_conv; i++) slot[k].hist[i] = dalloc((size_t)ct->len[i] * 8192 * 4);
        for (int i = 0; i < ct->n_dn; i++) slot[k].S[i] = dalloc(32 * 128 * 128 * 4);
        slot[k].tok = malloc((size_t)m->max_ctx * 4);
        for (int i = 0; i < NLAYER; i++) slot[k].ik[i] = m->L[i].recurrent ? NULL : dalloc((size_t)IK_RING * 128 * 2);
        for (int i = 0; i < DF_LAYERS; i++) {
            int keep = k >= SRV_SLOTS && use_df;
            slot[k].dk[i] = keep ? dalloc((size_t)DF_WIN * 256 * 2) : NULL;
            slot[k].dv[i] = keep ? dalloc((size_t)DF_WIN * 256 * 2) : NULL;
        }
        slot[k].n = 0;
        slot[k].at = 0;
        slot[k].nimg = 0;
        slot[k].used = 0;
    }
    long long clock_ = 0;
    int *prompt = malloc((size_t)m->max_ctx * 4), stop_ids[64], ck[SRV_CK];
    int *kv = malloc((size_t)m->max_ctx * 4), kv_n = 0;   // the tokens whose attention / indexer K/V the cache holds, from position 0
    int kv_nimg = 0;                          // ... and the images among them, by content hash
    // ... and how: kv_at[c] is the hash chain of the prefill cuts (0 = c_0 < c_1 < .. = c) that wrote kv[0, c) when c
    // is one of them, else 0. The prefill's rounding depends on where its runs start and end, so a slot is restored
    // only onto K/V computed with the same cuts as its state, not merely from the same tokens.
    uint64_t *kv_at = calloc((size_t)m->max_ctx + 1, 8);
    uint64_t kv_ihash[IMG_MAX];
    static Ngram ng;
    Policy pol;
    pol_init(&pol);
    SrvIn in = {0};
    char *queue[256];
    int nq = 0;
    printf("R ready max_ctx=%d\n", m->max_ctx);
    fflush(stdout);
    for (;;) {
        char *line = nq ? queue[0] : srv_line(&in, 1);
        if (nq) memmove(queue, queue + 1, --nq * sizeof *queue);
        if (!line) break;
        if (line[0] != 'G') { free(line); continue; }   // a cancel for nothing running
        const char *v;
        unsigned long id = (v = srv_val(line, "id")) ? strtoul(v, NULL, 10) : 0;
        int n_gen = (v = srv_val(line, "max")) ? atoi(v) : 256;
        SampleP sp = {0.f, 1.f, 0, 0};
        if ((v = srv_val(line, "temp"))) sp.temp = (float)atof(v);
        if ((v = srv_val(line, "top_p"))) sp.top_p = (float)atof(v);
        if ((v = srv_val(line, "top_k"))) sp.top_k = atoi(v);
        if ((v = srv_val(line, "seed"))) sp.seed = strtoull(v, NULL, 10);
        int nstop = srv_ids(srv_val(line, "stop"), stop_ids, 64), np = srv_ids(srv_val(line, "ids"), prompt, m->max_ctx);
        int nck = srv_ids(srv_val(line, "ck"), ck, SRV_CK);
        char img_path[4096] = "";
        if ((v = srv_val(line, "img"))) snprintf(img_path, sizeof img_path, "%.*s", (int)strcspn(v, " "), v);
        free(line);
        const char *ierr = NULL;
        m->img.n = 0;
        if (np == 0 || np + MAXT >= m->max_ctx || (img_path[0] && img_load(m, img_path, prompt, np, &ierr) < 0)) {
            if (ierr) fprintf(stderr, "request %lu: %s\n", id, ierr);
            printf("E id=%lu reason=%s reused=0 prompt=%d prefill_ms=0 gen=0 gen_ms=0\n", id, np && !ierr ? "context" : "error", np);
            fflush(stdout);
            continue;
        }
        double t0 = now();
        // reuse: the longest slot whose tokens are a proper prefix of the prompt
        // (a slot holds only the recurrent state: the attention / indexer K/V below its position must still be the
        // slot's tokens, i.e. no other prompt may have been written over them since: kv[0, kv_n) is what the cache holds;
        // and computed as the slot's state was: kv_at).
        // Images compare by content: the slot's are the first ones of the prompt and of the cache.
        int use = -1, reuse = 0;
        for (int k = 0; k < SRV_SLOTS + SRV_PREFIX; k++)
            if (slot[k].n > reuse && slot[k].n < np && slot[k].n <= kv_n && !memcmp(slot[k].tok, prompt, (size_t)slot[k].n * 4) &&
                !memcmp(slot[k].tok, kv, (size_t)slot[k].n * 4) && kv_at[slot[k].n] == slot[k].at && slot[k].nimg <= m->img.n && slot[k].nimg <= kv_nimg &&
                !memcmp(slot[k].ihash, m->img.hash, (size_t)slot[k].nimg * 8) && !memcmp(slot[k].ihash, kv_ihash, (size_t)slot[k].nimg * 8)) {
                use = k;
                reuse = slot[k].n;
            }
        if (use >= 0) {
            srv_copy(m, &slot[use], 0);
            if (use >= SRV_SLOTS) slot[use].used = ++clock_;
        } else {
            for (int i = 0; i < ct->n_conv; i++) CK(cudaMemsetAsync(ct->hist[i], 0, (size_t)ct->len[i] * 8192 * 4, m->st));
            for (int i = 0; i < ct->n_dn; i++) CK(cudaMemsetAsync(ct->S[i], 0, 32 * 128 * 128 * 4, m->st));
        }
        CK(cudaMemcpyAsync(m->samp, &sp, sizeof sp, cudaMemcpyHostToDevice, m->st));
        m->host_pos = reuse;
        CK(cudaMemcpyAsync(m->pos, &reuse, 4, cudaMemcpyHostToDevice, m->st));
        if (use_df) {   // the draft vocabulary as this request alone makes it (repeatable output)
            df_vocab_reset(m);
            df_add_tokens(m, prompt, np);
        }
        img_rope(m);
        // the cache above the restored position is rewritten: its cuts go, and this prefill's are chained on
        memset(kv_at + reuse + 1, 0, (size_t)((kv_n > np ? kv_n : np) - reuse) * 8);
        uint64_t chain = use >= 0 ? slot[use].at : 0x9E3779B97F4A7C15ull;
        // the shared prefixes past the restored position: prefill up to each, then save it into a prefix slot (the
        // one holding the same tokens, else the least recently used). Not inside an image's run.
        int at = reuse;
        for (int j = 0; j < nck; j++) {
            int c = ck[j], ni = 0, split = c > at && c < np;
            for (; ni < m->img.n && m->img.start[ni] < c; ni++) split &= m->img.start[ni] + m->img.gh[ni] * m->img.gw[ni] <= c;
            if (!split) continue;
            prefill_to(m, prompt + at, c - at);
            at = c;
            kv_at[c] = chain = srv_chain(chain, c);
            int d = SRV_SLOTS;
            for (int k = SRV_SLOTS; k < SRV_SLOTS + SRV_PREFIX; k++) {
                if (slot[k].n == c && !memcmp(slot[k].tok, prompt, (size_t)c * 4) && slot[k].nimg == ni &&
                    !memcmp(slot[k].ihash, m->img.hash, (size_t)ni * 8)) { d = k; break; }
                if (slot[k].used < slot[d].used) d = k;
            }
            slot[d].n = c;
            slot[d].at = chain;
            srv_copy(m, &slot[d], 1);
            memcpy(slot[d].tok, prompt, (size_t)c * 4);
            slot[d].nimg = ni;
            memcpy(slot[d].ihash, m->img.hash, (size_t)ni * 8);
            slot[d].used = ++clock_;
        }
        int last, tok = prefill(m, prompt + at, np - at, &last);
        kv_at[np] = chain = srv_chain(chain, np);
        if (prof && np - reuse > MAXT) prof_prefill(np - reuse);
        // the new checkpoint: the state after the whole prompt (into the conversation's slot, else the LRU one)
        int dst = use;
        if (dst < 0 || dst >= SRV_SLOTS) {
            dst = 0;
            for (int k = 1; k < SRV_SLOTS; k++) if (slot[k].used < slot[dst].used) dst = k;
        }
        slot[dst].n = np;
        slot[dst].at = chain;
        srv_copy(m, &slot[dst], 1);
        CK(cudaStreamSynchronize(m->st));
        memcpy(slot[dst].tok, prompt, (size_t)np * 4);
        memcpy(kv, prompt, (size_t)np * 4);
        kv_n = np;
        kv_nimg = m->img.n;
        memcpy(kv_ihash, m->img.hash, (size_t)m->img.n * 8);
        slot[dst].nimg = m->img.n;
        memcpy(slot[dst].ihash, m->img.hash, (size_t)m->img.n * 8);
        m->img.n = 0;   // prefill done: decode windows hold no image cells
        slot[dst].used = ++clock_;
        double t1 = now();
        pol_init(&pol);   // per request: its window choices depend on this request alone, so it repeats exactly
        ng_init(&ng, m->max_ctx);
        for (int i = 0; i < np; i++) ng_push(&ng, prompt[i]);
        int nkeep = 0, emitted = 0, win[MAXT], out[MAXT], acc_[MAXT + 1];
        const char *reason = "length";
        while (emitted < n_gen) {
            // lines that came in meanwhile: a cancel of this request ends it, anything else waits
            for (char *l; (l = srv_line(&in, 0));) {
                if (l[0] == 'C' && (v = srv_val(l, "id")) && strtoul(v, NULL, 10) == id) { reason = "cancel"; free(l); }
                else if (l[0] == 'C' && (v = srv_val(l, "id"))) {   // a queued request: drop it
                    unsigned long cid = strtoul(v, NULL, 10);
                    int found = 0;
                    for (int k = 0; k < nq && !found; k++) {
                        const char *qv = srv_val(queue[k], "id");
                        if (qv && strtoul(qv, NULL, 10) == cid) {
                            free(queue[k]);
                            memmove(queue + k, queue + k + 1, (--nq - k) * sizeof *queue);
                            printf("E id=%lu reason=cancel reused=0 prompt=0 prefill_ms=0 gen=0 gen_ms=0\n", cid);
                            found = 1;
                        }
                    }
                    free(l);
                } else if (nq < 256) queue[nq++] = l;
                else free(l);
            }
            if (!strcmp(reason, "cancel")) break;
            int is_stop = tok == TOK_IM_END || tok == TOK_EOS;
            for (int k = 0; k < nstop; k++) is_stop |= tok == stop_ids[k];
            if (is_stop) { reason = "stop"; break; }
            if (m->host_pos + MAXT >= m->max_ctx) { reason = "context"; break; }
            int na = 0;
            acc_[na++] = tok;
            emitted++;
            ng_push(&ng, tok);
            int match = 0, k = ng_draft(&ng, spec, win + 1, &match), lookup = 0;
            float dc[7];
            if (k && !(use_df && match < 8)) {
                k = pol_lookup(&pol, k, match);
                lookup = k > 0;
            } else if (k && match < 4 && k > 3) k = 3;
            if (use_df && (k == 0 || match < 8) && !lookup) {
                int dt[7];
                df_draft(m, tok, m->host_pos, dt, dc);
                for (int i = 0; i < 7; i++) win[1 + i] = dt[i];
                k = pol_window(&pol, dc, spec < 7 ? spec : 7);
            }
            if (k > n_gen - emitted) k = n_gen - emitted;   // no rows past the budget
            win[0] = tok;
            int T = 1 + k;
            CK(cudaMemcpyAsync(m->tokens + m->host_pos, win, T * 4, cudaMemcpyHostToDevice, m->st));
            CK(cudaMemcpyAsync(m->nkeep, &nkeep, 4, cudaMemcpyHostToDevice, m->st));
            double tv = now();
            CK(cudaGraphLaunch(pass_graph(m, T, m->host_pos + T > IDX_TOP * 4 + 3), m->st));
            CK(cudaMemcpyAsync(out, m->out_tok, T * 4, cudaMemcpyDeviceToHost, m->st));
            CK(cudaStreamSynchronize(m->st));
            int a = 0;
            while (a < k && win[1 + a] == out[a]) a++;
            pol_observe(&pol, T, (now() - tv) * 1e3, a, lookup ? NULL : dc, lookup, match);
            int stop = 0;
            for (int i = 0; i < a; i++) {
                int x = win[1 + i];
                int s_ = x == TOK_IM_END || x == TOK_EOS;
                for (int q = 0; q < nstop; q++) s_ |= x == stop_ids[q];
                if (s_ || emitted >= n_gen) { stop = s_; break; }
                acc_[na++] = x;
                ng_push(&ng, x);
                emitted++;
            }
            printf("T id=%lu", id);
            for (int i = 0; i < na; i++) printf(i ? ",%d" : " %d", acc_[i]);
            printf("\n");
            fflush(stdout);
            nkeep = stop || emitted >= n_gen ? na : a + 1;
            for (int i = 0; i < nkeep; i++) kv[m->host_pos + i] = win[i];   // the window's kept rows are in the cache
            kv_n = m->host_pos + nkeep;
            m->host_pos += nkeep;
            tok = out[a];
            if (stop) { reason = "stop"; break; }
        }
        double t2 = now();
        if (nkeep > 0 && kv_n > np) {   // commit the last window's emitted rows and checkpoint the post-decode state
            CK(cudaMemcpyAsync(m->nkeep, &nkeep, 4, cudaMemcpyHostToDevice, m->st));
            commit(m, 0);
            kv_at[kv_n] = chain = srv_chain(chain, -kv_n);
            int post = -1;
            for (int k = 0; k < SRV_SLOTS; k++)
                if (k != dst && (post < 0 || slot[k].used < slot[post].used)) post = k;
            if (post >= 0) {
                slot[post].n = kv_n;
                slot[post].at = chain;
                srv_copy(m, &slot[post], 1);
                CK(cudaStreamSynchronize(m->st));
                memcpy(slot[post].tok, kv, (size_t)kv_n * 4);
                slot[post].nimg = kv_nimg;
                memcpy(slot[post].ihash, kv_ihash, (size_t)kv_nimg * 8);
                slot[post].used = ++clock_;
            }
        }
        printf("E id=%lu reason=%s reused=%d prompt=%d prefill_ms=%.1f gen=%d gen_ms=%.1f\n", id, reason, reuse, np, (t1 - t0) * 1e3,
               emitted, (t2 - t1) * 1e3);
        fflush(stdout);
    }
}
