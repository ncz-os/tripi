/*
 * tripi_scheduler.c - Single-Owner Continuous Batching Scheduler (B=1..8),
 *                     Immutable Split-Prefix Checkpoints, and Non-Blocking Backpressured SSE.
 */
#define _GNU_SOURCE

#include "tripi_scheduler.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <time.h>
#include <unistd.h>

#include "tripi_pld.h"
#include "tripi_tokenizer.h"
#include "tripi_v2.h"

static double sched_mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t sched_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

static int min_i(int a, int b) { return (a < b) ? a : b; }
static int max_i(int a, int b) { return (a > b) ? a : b; }

static size_t read_mem_available_bytes(void) {
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return 4ULL << 30;
    char line[256];
    size_t avail = 4ULL << 30;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long kb = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            avail = (size_t)kb * 1024u;
            break;
        }
    }
    fclose(fp);
    return avail;
}

/* ============================================================================
 * Per-Request Non-Blocking Backpressured SSE Queue + Dual Refcounting
 * ============================================================================ */
typedef struct SseNode {
    int32_t         tok_id;
    char           *data;
    size_t          len;
    struct SseNode *next;
} SseNode;

struct TriPiSchedReq {
    atomic_int         refcount;
    uint64_t           req_gen;
    TriPiScheduler    *owner;

    /* Immutable input payload (owned copy) */
    int32_t           *prompt_ids;
    float             *prompt_embeds;
    int32_t            n_prompt;
    int32_t            prefix_len;
    TriPiPrefixIdentity prefix_id;
    char               prefix_key[TRIPI_SHA256_HEX];
    bool               pin_checkpoint;
    bool               stream;
    TriPiGenParams     gp;
    char             **stop_copies;
    const char       **stop_ptrs;
    int                n_stops;

    /* Runtime decode state (owned exclusively by inference thread while active) */
    int                slot_id;
    int32_t            pf_done;
    int32_t            pos;
    int32_t            cur_tok;
    bool               have_cur_tok;
    bool               prefix_hit;
    bool               prefix_saved;
    bool               checked_prefix;
    int                pinned_entry_idx; /* >= 0 while holding a checkpoint pin */
    uint64_t           rng_state;
    TriPiStreamDecoder sdec;
    int32_t           *gen_ids;
    int                n_gen;
    int                gen_cap;
    char              *decoded_tail;     /* rolling tail for stop-string matching */
    size_t             tail_len;
    size_t             tail_cap;
    double             t_submit;
    double             t_pf_start;
    double             t_pf_end;
    double             t_last_tok;
    double            *itl_ms;
    int                n_itl;
    int                itl_cap;
    int32_t            passes;
    int32_t            drafted;
    int32_t            accepted;
    int32_t            pld_accepted;

    /* Bounded SSE output queue + completion state (protected by mu) */
    pthread_mutex_t    mu;
    pthread_cond_t     done_cv;
    int                wake_efd;
    SseNode           *q_head;
    SseNode           *q_tail;
    size_t             queued_bytes;
    size_t             high_water_bytes;
    size_t             hard_water_bytes;
    int                stall_deadline_ms;
    bool               paused;
    uint64_t           paused_since_ms;
    bool               client_closed;
    bool               cancelled;
    bool               done;
    int                status_rc;
    TriPiGenStats      stats;

    struct TriPiSchedReq *q_next;
};

typedef struct {
    bool      valid;
    bool      complete;
    int       slot_id;
    int       pin_count;
    uint64_t  lru_tick;
    char      key_hex[TRIPI_SHA256_HEX];
    int32_t  *tokens;
    int32_t   n_tokens;
    bool      is_recurrent;
} PrefixEntry;

typedef struct {
    int (*fn)(void *ctx);
    void *ctx;
    int   rc;
    bool  done;
} ExclusiveJob;

struct TriPiScheduler {
    TriPiEngine          *eng;
    TriPiEngineInfo       info;
    TriPiSchedulerConfig  cfg;

    pthread_t             thread;
    bool                  thread_started;

    pthread_mutex_t       mu;
    pthread_cond_t        wake_cv;
    pthread_cond_t        excl_cv;
    bool                  stop;
    uint64_t              next_gen;
    uint64_t              lru_clock;

    /* Pending FIFO queue */
    TriPiSchedReq        *wait_head;
    TriPiSchedReq        *wait_tail;
    int                   n_waiting;

    /* Optional exclusive barrier (e.g. Mali-G720 vision encode) */
    ExclusiveJob         *excl_job;

    /* Slot table (unified across active batch slots and immutable prefix checkpoints) */
    uint8_t               slot_state[TRIPI_SCHED_MAX_SLOTS]; /* 0=FREE, 1=ACTIVE, 2=CHECKPOINT */
    uint64_t              slot_gen[TRIPI_SCHED_MAX_SLOTS];
    PrefixEntry           prefixes[TRIPI_SCHED_MAX_SLOTS];

    /* Active batch (inference thread exclusive) */
    TriPiSchedReq        *active[TRIPI_SCHED_MAX_BATCH];
    int                   n_active;

    /* Preallocated inference scratch (inference thread exclusive) */
    int32_t              *flat_ids;
    int32_t              *argmax_buf;
    float                *h_batch_buf;
    float                *logits_buf;

    /* Rolling committed-token economics per batch class (0:B=1, 1:B=2, 2:B=3..4, 3:B=5..8) */
    double                ewma_plain_ms[4];
    double                ewma_spec_ms[4];
    int                   spec_k_class[4];
    uint64_t              spec_steps_class[4];

    /* Telemetry (protected by mu) */
    TriPiSchedStats       stats;
};

static void efd_signal(int efd) {
    if (efd < 0) return;
    uint64_t one = 1;
    ssize_t r = write(efd, &one, sizeof(one));
    (void)r;
}

static void efd_drain(int efd) {
    if (efd < 0) return;
    uint64_t val = 0;
    while (read(efd, &val, sizeof(val)) > 0) {}
}

void tripi_scheduler_config_default(TriPiSchedulerConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_batch             = 4;
    cfg->max_total_slots       = TRIPI_SCHED_MAX_SLOTS;
    cfg->max_prefix_slots      = 8;
    cfg->kv_mem_budget_bytes   = 0;
    cfg->sse_high_water_bytes  = 64u * 1024u;
    cfg->sse_hard_water_bytes  = 256u * 1024u;
    cfg->sse_stall_deadline_ms = 5000;
    cfg->coalesce_us           = 0;
    cfg->force_batch_path      = false;
}

static void req_destroy(TriPiSchedReq *r) {
    if (!r) return;
    SseNode *n = r->q_head;
    while (n) {
        SseNode *nx = n->next;
        free(n->data);
        free(n);
        n = nx;
    }
    if (r->wake_efd >= 0) close(r->wake_efd);
    free(r->prompt_ids);
    free(r->prompt_embeds);
    for (int i = 0; i < r->n_stops; i++) free(r->stop_copies[i]);
    free(r->stop_copies);
    free(r->stop_ptrs);
    free(r->gen_ids);
    free(r->decoded_tail);
    free(r->itl_ms);
    pthread_cond_destroy(&r->done_cv);
    pthread_mutex_destroy(&r->mu);
    free(r);
}

void tripi_sched_req_release(TriPiSchedReq *req) {
    if (!req) return;
    if (atomic_fetch_sub_explicit(&req->refcount, 1, memory_order_acq_rel) == 1) {
        req_destroy(req);
    }
}

static size_t sched_estimate_slot_bytes(const TriPiScheduler *s) {
    size_t b = (size_t)s->info.kv_bytes;
    if (b < (8u << 20)) b = (8u << 20);
    return b;
}

static int sched_compute_effective_B_locked(TriPiScheduler *s) {
    int compat = (s->info.can_batch && !s->info.has_stream) ? TRIPI_SCHED_MAX_BATCH : 1;
    int slot_pool = s->info.can_batch ? min_i(s->cfg.max_total_slots, TRIPI_SCHED_MAX_SLOTS) : 1;
    if (slot_pool < 1) slot_pool = 1;

    int pinned = 0;
    int entries = 0;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid) {
            entries++;
            if (s->prefixes[i].pin_count > 0 || !s->prefixes[i].complete) pinned++;
        }
    }

    size_t budget = s->cfg.kv_mem_budget_bytes;
    if (budget == 0) {
        size_t avail = read_mem_available_bytes();
        budget = avail / 4u;
        if (budget < (256u << 20)) budget = (256u << 20);
    }
    size_t per_slot = sched_estimate_slot_bytes(s);
    int mem_cap = (int)(budget / per_slot);
    if (mem_cap < 1) mem_cap = 1;

    int avail_slots = slot_pool - pinned;
    if (avail_slots < 1) avail_slots = 1;

    int req_B = max_i(1, min_i(s->cfg.max_batch, TRIPI_SCHED_MAX_BATCH));
    int eff = min_i(min_i(req_B, avail_slots), min_i(mem_cap, compat));
    if (eff < 1) eff = 1;

    s->stats.compat_batch_cap    = compat;
    s->stats.mem_batch_cap       = mem_cap;
    s->stats.slot_pool_cap       = slot_pool;
    s->stats.prefix_entries      = entries;
    s->stats.prefix_pinned       = pinned;
    s->stats.effective_batch_cap = eff;
    return eff;
}

static void compute_prefix_key(const TriPiEngineInfo *info, const TriPiPrefixIdentity *id,
                               const int32_t *toks, int32_t n_toks, char out_hex[TRIPI_SHA256_HEX]) {
    TriPiSha256 h;
    tripi_sha256_init(&h);
    tripi_sha256_update(&h, info->model_fp, strlen(info->model_fp) + 1u);
    tripi_sha256_update(&h, info->tok_fp,   strlen(info->tok_fp) + 1u);
    tripi_sha256_update(&h, id->template_id, strlen(id->template_id) + 1u);
    uint8_t think = id->enable_thinking ? 1u : 0u;
    tripi_sha256_update(&h, &think, 1u);
    int32_t kv_cfg[5] = {
        info->kv_type, info->kv_window, info->kv_sinks, info->tmax,
        (info->has_mtp ? 1 : 0) | (info->has_drafter ? 2 : 0) | (info->has_solospec ? 4 : 0)
    };
    tripi_sha256_update(&h, kv_cfg, sizeof(kv_cfg));
    tripi_sha256_update(&h, id->media_digest,    strlen(id->media_digest) + 1u);
    tripi_sha256_update(&h, id->tenant_id,       strlen(id->tenant_id) + 1u);
    tripi_sha256_update(&h, id->conversation_id, strlen(id->conversation_id) + 1u);
    tripi_sha256_update(&h, id->recall_digest,   strlen(id->recall_digest) + 1u);
    tripi_sha256_update(&h, &n_toks, sizeof(n_toks));
    if (toks && n_toks > 0) {
        tripi_sha256_update(&h, toks, (size_t)n_toks * sizeof(int32_t));
    }
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, dig);
    tripi_sha256_hex(dig, out_hex);
}

/* ============================================================================
 * Slot & Prefix Checkpoint Management (under sched->mu)
 * ============================================================================ */
static int backend_slot_reset(TriPiScheduler *s, int slot_id) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v2_q4_slot_reset(slot_id);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v2_moe_slot_reset(slot_id);
    return -1;
}

static int backend_slot_copy(TriPiScheduler *s, int dst_slot, int src_slot) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v2_q4_slot_copy(dst_slot, src_slot);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v2_moe_slot_copy(dst_slot, src_slot);
    return -1;
}

static int sched_evict_one_unpinned_prefix_locked(TriPiScheduler *s) {
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        PrefixEntry *pe = &s->prefixes[i];
        if (!pe->valid) continue;
        if (!pe->complete || pe->pin_count > 0) {
            continue;
        }
        if (pe->lru_tick < oldest) {
            oldest = pe->lru_tick;
            victim = i;
        }
    }
    if (victim < 0) {
        s->stats.prefix_evict_blocked++;
        return -1;
    }
    int sid = s->prefixes[victim].slot_id;
    free(s->prefixes[victim].tokens);
    memset(&s->prefixes[victim], 0, sizeof(PrefixEntry));
    if (sid >= 0 && sid < TRIPI_SCHED_MAX_SLOTS && s->slot_state[sid] == 2) {
        s->slot_state[sid] = 0;
        s->slot_gen[sid]   = 0;
    }
    s->stats.prefix_evictions++;
    return sid;
}

static int sched_alloc_active_slot_locked(TriPiScheduler *s, uint64_t req_gen) {
    int limit = min_i(s->cfg.max_total_slots, TRIPI_SCHED_MAX_SLOTS);
    for (int sid = 0; sid < limit; sid++) {
        if (s->slot_state[sid] == 0) {
            s->slot_state[sid] = 1;
            s->slot_gen[sid]   = req_gen;
            return sid;
        }
    }
    int evicted = sched_evict_one_unpinned_prefix_locked(s);
    if (evicted >= 0 && evicted < limit) {
        s->slot_state[evicted] = 1;
        s->slot_gen[evicted]   = req_gen;
        return evicted;
    }
    return -1;
}

static void sched_free_active_slot_locked(TriPiScheduler *s, int sid, uint64_t req_gen) {
    if (sid < 0 || sid >= TRIPI_SCHED_MAX_SLOTS) return;
    if (s->slot_state[sid] == 1 && s->slot_gen[sid] == req_gen) {
        s->slot_state[sid] = 0;
        s->slot_gen[sid]   = 0;
    }
}

static int sched_find_prefix_locked(TriPiScheduler *s, const char *key_hex,
                                    const int32_t *toks, int32_t n_toks) {
    if (!key_hex || !key_hex[0] || !toks || n_toks <= 0) return -1;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        PrefixEntry *pe = &s->prefixes[i];
        if (!pe->valid || !pe->complete) continue;
        if (pe->n_tokens != n_toks) continue; /* Exact match (non-truncatable recurrent safe!) */
        if (strcmp(pe->key_hex, key_hex) != 0) continue;
        if (memcmp(pe->tokens, toks, (size_t)n_toks * sizeof(int32_t)) == 0) {
            pe->lru_tick = ++s->lru_clock;
            return i;
        }
    }
    return -1;
}

static int sched_reserve_prefix_slot_locked(TriPiScheduler *s, const char *key_hex,
                                            const int32_t *toks, int32_t n_toks,
                                            int *out_entry_idx) {
    *out_entry_idx = -1;
    if (s->cfg.max_prefix_slots <= 0) return -1;
    int existing = sched_find_prefix_locked(s, key_hex, toks, n_toks);
    if (existing >= 0) return -2; /* Already cached */

    /* Count current prefix entries */
    int cur_prefixes = 0;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid) cur_prefixes++;
    }
    if (cur_prefixes >= s->cfg.max_prefix_slots) {
        if (sched_evict_one_unpinned_prefix_locked(s) < 0) return -1;
    }

    int limit = min_i(s->cfg.max_total_slots, TRIPI_SCHED_MAX_SLOTS);
    /* Prefer higher slot indices first (8..15) so active slots stay 0..7 when possible */
    int sid = -1;
    for (int i = limit - 1; i >= 0; i--) {
        if (s->slot_state[i] == 0) { sid = i; break; }
    }
    if (sid < 0) {
        sid = sched_evict_one_unpinned_prefix_locked(s);
        if (sid < 0 || sid >= limit) return -1;
    }

    int eidx = -1;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (!s->prefixes[i].valid) { eidx = i; break; }
    }
    if (eidx < 0) return -1;

    int32_t *tok_cp = (int32_t *)malloc((size_t)n_toks * sizeof(int32_t));
    if (!tok_cp) return -1;
    memcpy(tok_cp, toks, (size_t)n_toks * sizeof(int32_t));

    s->slot_state[sid] = 2;
    s->slot_gen[sid]   = 0;
    PrefixEntry *pe    = &s->prefixes[eidx];
    memset(pe, 0, sizeof(*pe));
    pe->valid        = true;
    pe->complete     = false; /* Invisible until slot copy completes! */
    pe->slot_id      = sid;
    pe->pin_count    = 1;     /* Protected while copying */
    pe->lru_tick     = ++s->lru_clock;
    snprintf(pe->key_hex, sizeof(pe->key_hex), "%s", key_hex);
    pe->tokens       = tok_cp;
    pe->n_tokens     = n_toks;
    pe->is_recurrent = s->info.has_recurrent;
    *out_entry_idx   = eidx;
    return sid;
}

/* ============================================================================
 * Backpressure Queue Push / Pop & Stop-String Detection
 * ============================================================================ */
static bool req_push_piece(TriPiSchedReq *r, int32_t tok_id, const char *piece, size_t len) {
    if (!r->stream || len == 0) return true;
    SseNode *node = (SseNode *)malloc(sizeof(SseNode));
    char *cp = (char *)malloc(len + 1u);
    if (!node || !cp) { free(node); free(cp); return false; }
    memcpy(cp, piece, len);
    cp[len] = '\0';
    node->tok_id = tok_id;
    node->data   = cp;
    node->len    = len;
    node->next   = NULL;

    bool hit_pause = false, hit_hard = false;
    pthread_mutex_lock(&r->mu);
    if (r->client_closed || r->cancelled) {
        pthread_mutex_unlock(&r->mu);
        free(cp);
        free(node);
        return false;
    }
    if (r->q_tail) r->q_tail->next = node;
    else           r->q_head = node;
    r->q_tail = node;
    r->queued_bytes += len;

    if (r->queued_bytes >= r->high_water_bytes && !r->paused) {
        r->paused = true;
        r->paused_since_ms = sched_mono_ms();
        hit_pause = true;
    }
    if (r->queued_bytes >= r->hard_water_bytes) {
        r->cancelled = true;
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "backpressure");
        hit_hard = true;
    }
    pthread_mutex_unlock(&r->mu);
    efd_signal(r->wake_efd);

    if (hit_pause || hit_hard) {
        pthread_mutex_lock(&r->owner->mu);
        if (hit_pause) r->owner->stats.sse_pauses++;
        if (hit_hard)  r->owner->stats.sse_cancels++;
        pthread_mutex_unlock(&r->owner->mu);
    }
    return !hit_hard;
}

static bool req_check_backpressure(TriPiSchedReq *r, bool *out_paused) {
    *out_paused = false;
    bool cancel_stall = false;
    pthread_mutex_lock(&r->mu);
    if (r->client_closed || r->cancelled) {
        pthread_mutex_unlock(&r->mu);
        return false;
    }
    if (r->paused) {
        uint64_t now = sched_mono_ms();
        if (r->stall_deadline_ms > 0 && now >= r->paused_since_ms &&
            (int)(now - r->paused_since_ms) >= r->stall_deadline_ms) {
            r->cancelled = true;
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "backpressure");
            cancel_stall = true;
        } else {
            *out_paused = true;
        }
    }
    pthread_mutex_unlock(&r->mu);
    if (cancel_stall) {
        efd_signal(r->wake_efd);
        pthread_mutex_lock(&r->owner->mu);
        r->owner->stats.sse_cancels++;
        pthread_mutex_unlock(&r->owner->mu);
        return false;
    }
    return true;
}

static bool req_check_stop_strings(TriPiSchedReq *r, const char *piece, size_t len) {
    if (r->n_stops <= 0 || len == 0) return false;
    if (r->tail_len + len + 1u > r->tail_cap) {
        size_t nc = (r->tail_len + len + 256u) * 2u;
        char *nb = (char *)realloc(r->decoded_tail, nc);
        if (!nb) return false;
        r->decoded_tail = nb;
        r->tail_cap = nc;
    }
    memcpy(r->decoded_tail + r->tail_len, piece, len);
    r->tail_len += len;
    r->decoded_tail[r->tail_len] = '\0';
    for (int i = 0; i < r->n_stops; i++) {
        if (r->stop_copies[i] && r->stop_copies[i][0] && strstr(r->decoded_tail, r->stop_copies[i])) {
            return true;
        }
    }
    /* Keep bounded rolling tail (512 bytes) */
    if (r->tail_len > 1024u) {
        memmove(r->decoded_tail, r->decoded_tail + (r->tail_len - 512u), 512u);
        r->tail_len = 512u;
        r->decoded_tail[r->tail_len] = '\0';
    }
    return false;
}

static int cmp_dbl_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void req_finish(TriPiScheduler *s, TriPiSchedReq *r, int rc, const char *reason_if_empty) {
    /* Flush any trailing UTF-8 bytes */
    if (r->stream && rc == 0) {
        char rem[64];
        size_t rl = tripi_sdec_finish(&r->sdec, rem, sizeof(rem));
        if (rl > 0) (void)req_push_piece(r, -1, rem, rl);
    }

    double now = sched_mono_sec();
    double pf_s = (r->t_pf_end > r->t_pf_start) ? (r->t_pf_end - r->t_pf_start) : 0.0;
    double dec_s = (r->t_pf_end > 0.0 && now > r->t_pf_end) ? (now - r->t_pf_end) : 0.0;
    if (r->stats.prompt_tokens == 0) {
        r->stats.prompt_tokens    = r->n_prompt;
        r->stats.generated_tokens = r->n_gen;
        r->stats.prefill_s        = pf_s;
        r->stats.decode_s         = dec_s;
        r->stats.pp_tps           = (pf_s > 1e-6) ? ((double)r->n_prompt / pf_s) : 0.0;
        r->stats.decode_tps       = (dec_s > 1e-6 && r->n_gen > 0) ? ((double)r->n_gen / dec_s) : 0.0;
        r->stats.ttft_ms          = (r->t_pf_end > r->t_submit) ? ((r->t_pf_end - r->t_submit) * 1e3) : (pf_s * 1e3);
        r->stats.passes           = r->passes;
        r->stats.drafted          = r->drafted;
        r->stats.accepted         = r->accepted;
        r->stats.pld_l1_accepted  = r->pld_accepted;
        r->stats.toks_per_pass    = (r->passes > 0) ? ((double)r->n_gen / (double)r->passes) : 1.0;
        if (r->n_itl > 0) {
            qsort(r->itl_ms, (size_t)r->n_itl, sizeof(double), cmp_dbl_asc);
            r->stats.itl_p50_ms = r->itl_ms[(int)(0.50 * (double)(r->n_itl - 1))];
            r->stats.itl_p95_ms = r->itl_ms[(int)(0.95 * (double)(r->n_itl - 1))];
            r->stats.itl_p99_ms = r->itl_ms[(int)(0.99 * (double)(r->n_itl - 1))];
        }
    }

    bool was_cancel = false;
    pthread_mutex_lock(&r->mu);
    if (!r->stats.finish_reason[0]) {
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "%s",
                 reason_if_empty ? reason_if_empty : "stop");
    }
    was_cancel = (r->cancelled || r->client_closed);
    r->status_rc = rc;
    r->done      = true;
    pthread_cond_broadcast(&r->done_cv);
    pthread_mutex_unlock(&r->mu);
    efd_signal(r->wake_efd);

    pthread_mutex_lock(&s->mu);
    if (r->pinned_entry_idx >= 0 && r->pinned_entry_idx < TRIPI_SCHED_MAX_SLOTS &&
        s->prefixes[r->pinned_entry_idx].pin_count > 0) {
        s->prefixes[r->pinned_entry_idx].pin_count--;
    }
    r->pinned_entry_idx = -1;
    if (r->slot_id >= 0) {
        sched_free_active_slot_locked(s, r->slot_id, r->req_gen);
        r->slot_id = -1;
    }
    if (was_cancel) s->stats.total_cancelled++;
    else            s->stats.total_completed++;
    (void)sched_compute_effective_B_locked(s);
    pthread_mutex_unlock(&s->mu);

    /* Release inference thread's ref */
    tripi_sched_req_release(r);
}

static bool req_record_token(TriPiScheduler *s, TriPiSchedReq *r, int32_t tok_id, bool *out_stop) {
    *out_stop = false;
    const TriPiTokenizer *tok = tripi_engine_tokenizer(s->eng);
    if (tripi_tok_is_eos(tok, tok_id)) {
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "stop");
        *out_stop = true;
        return true;
    }
    if (r->n_gen >= r->gen_cap) {
        int nc = r->gen_cap ? (r->gen_cap * 2) : 128;
        int32_t *ng = (int32_t *)realloc(r->gen_ids, (size_t)nc * sizeof(int32_t));
        if (!ng) return false;
        r->gen_ids = ng;
        r->gen_cap = nc;
    }
    r->gen_ids[r->n_gen++] = tok_id;

    double now = sched_mono_sec();
    if (r->t_last_tok > 0.0) {
        if (r->n_itl >= r->itl_cap) {
            int nc = r->itl_cap ? (r->itl_cap * 2) : 128;
            double *ni = (double *)realloc(r->itl_ms, (size_t)nc * sizeof(double));
            if (ni) { r->itl_ms = ni; r->itl_cap = nc; }
        }
        if (r->n_itl < r->itl_cap) r->itl_ms[r->n_itl++] = (now - r->t_last_tok) * 1e3;
    }
    r->t_last_tok = now;

    char piece[256];
    size_t plen = tripi_sdec_push(&r->sdec, tok_id, piece, sizeof(piece));
    if (plen > 0) {
        if (req_check_stop_strings(r, piece, plen)) {
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "stop");
            *out_stop = true;
            return true;
        }
        if (!req_push_piece(r, tok_id, piece, plen)) {
            *out_stop = true;
            return false;
        }
    }
    if (r->n_gen >= r->gp.max_new || r->pos + 1 >= s->info.tmax) {
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "length");
        *out_stop = true;
    }
    return true;
}

/* ============================================================================
 * Path B: Single-Stream Fallback (Dense, Gemma-4, Dense-27B, GPT-OSS, Streaming, Multimodal)
 * ============================================================================ */
typedef struct {
    TriPiScheduler *sched;
    TriPiSchedReq  *req;
} SingleCbCtx;

static int single_token_cb(int32_t tok_id, const char *piece, size_t len, void *user) {
    SingleCbCtx *sc = (SingleCbCtx *)user;
    TriPiSchedReq *r = sc->req;
    if (sc->sched->stop) return 1;
    if (!req_push_piece(r, tok_id, piece, len)) return 1;
    /* Wait briefly if paused on high-water backpressure, cancel if stalled past deadline */
    for (;;) {
        bool paused = false;
        if (!req_check_backpressure(r, &paused)) return 1;
        if (!paused || sc->sched->stop) break;
        usleep(5000);
    }
    return sc->sched->stop ? 1 : 0;
}

static void run_single_stream_request(TriPiScheduler *s, TriPiSchedReq *r) {
    SingleCbCtx sc = { s, r };
    int32_t *out_ids = NULL;
    int n_out = 0;
    TriPiGenStats st;
    memset(&st, 0, sizeof(st));

    int rc = tripi_engine_generate_embeds(
        s->eng, r->prompt_ids, r->prompt_embeds, r->n_prompt, &r->gp,
        r->stream ? single_token_cb : NULL,
        r->stream ? &sc : NULL,
        &out_ids, &n_out, &st);

    if (out_ids && n_out > 0) {
        free(r->gen_ids);
        r->gen_ids = out_ids;
        r->n_gen   = n_out;
        r->gen_cap = n_out;
    } else {
        free(out_ids);
    }
    r->stats = st;
    req_finish(s, r, rc, st.finish_reason[0] ? st.finish_reason : (rc == 0 ? "stop" : "error"));
}

/* ============================================================================
 * Path A: Multi-Slot Continuous Batching (B=1..8 on MoE & Qwen4) + Split-Prefix
 * ============================================================================ */
static bool req_wants_single_stream(const TriPiScheduler *s, const TriPiSchedReq *r, int n_waiting) {
    if (!s->info.can_batch || s->info.has_stream || r->prompt_embeds != NULL) return true;
    if (s->cfg.force_batch_path) return false;
    /* When idle single-user with no split-prefix checkpoint and single-stream accelerators active
     * (NPU prefill, GPU head, MTP/Drafter/SoloSpec), preserve full single-stream accelerator path. */
    if (s->n_active == 0 && n_waiting == 0 && r->prefix_len < 16 &&
        (s->info.has_npu || s->info.has_gpu_head || s->info.has_drafter ||
         s->info.has_solospec || (s->info.has_mtp && r->gp.use_mtp))) {
        return true;
    }
    return false;
}

static int batch_forward_dispatch(
    TriPiScheduler *s, int B, const int32_t *sids, const int32_t *pos0s,
    const int32_t *lens, const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax, float *out_h_final
) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) {
        return tripi_v2_q4_batch_forward(B, sids, pos0s, lens, flat_ids, is_verify,
                                         out_argmax, out_h_final, NULL);
    }
    if (s->info.family == TRIPI_FAMILY_MOE) {
        return tripi_v2_moe_batch_forward(B, sids, pos0s, lens, flat_ids, is_verify,
                                          out_argmax, out_h_final);
    }
    return -1;
}

static int batch_snapshot_dispatch(TriPiScheduler *s, int B, const int32_t *sids) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v2_q4_batch_snapshot(B, sids);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v2_moe_batch_snapshot(B, sids);
    return -1;
}

static int batch_commit_dispatch(TriPiScheduler *s, int B, const int32_t *sids,
                                 const int32_t *pos0s, const int32_t *n_accs, const int32_t *m_vers) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v2_q4_batch_commit(B, sids, pos0s, n_accs, m_vers);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v2_moe_batch_commit(B, sids, pos0s, n_accs, m_vers);
    return -1;
}

static int batch_class_idx(int B) {
    if (B <= 1) return 0;
    if (B == 2) return 1;
    if (B <= 4) return 2;
    return 3;
}

static void sched_admit_batch_locked(TriPiScheduler *s) {
    int eff_B = sched_compute_effective_B_locked(s);
    while (s->n_active < eff_B && s->wait_head) {
        TriPiSchedReq *r = s->wait_head;
        /* Don't mix B=1 single-stream-only requests into an active batch */
        if (s->n_active > 0 && (r->prompt_embeds != NULL || !s->info.can_batch)) break;
        if (s->n_active == 0 && req_wants_single_stream(s, r, s->n_waiting - 1)) break;

        int sid = sched_alloc_active_slot_locked(s, r->req_gen);
        if (sid < 0) break;

        /* Pop from wait queue */
        s->wait_head = r->q_next;
        if (!s->wait_head) s->wait_tail = NULL;
        r->q_next = NULL;
        s->n_waiting--;

        r->slot_id    = sid;
        r->t_pf_start = sched_mono_sec();
        r->pf_done    = 0;
        r->pos        = 0;

        /* Check immutable split-prefix checkpoint cache */
        int hit_idx = -1;
        if (r->prefix_len >= 16 && r->prefix_len < r->n_prompt && r->prefix_key[0]) {
            hit_idx = sched_find_prefix_locked(s, r->prefix_key, r->prompt_ids, r->prefix_len);
            if (hit_idx >= 0) {
                s->prefixes[hit_idx].pin_count++; /* Pin across copy! */
                r->pinned_entry_idx = hit_idx;
                s->stats.prefix_hits++;
            } else {
                s->stats.prefix_misses++;
            }
        }
        r->checked_prefix = true;
        s->active[s->n_active++] = r;
        s->stats.active_requests = s->n_active;
        s->stats.queued_requests = s->n_waiting;
        if (s->n_active > s->stats.max_observed_batch) s->stats.max_observed_batch = s->n_active;
    }
    (void)sched_compute_effective_B_locked(s);
}

static void sched_prepare_newly_admitted(TriPiScheduler *s) {
    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        if (r->pf_done > 0 || r->have_cur_tok) continue;

        if (r->pinned_entry_idx >= 0) {
            pthread_mutex_lock(&s->mu);
            int src_sid = s->prefixes[r->pinned_entry_idx].slot_id;
            int32_t np  = s->prefixes[r->pinned_entry_idx].n_tokens;
            pthread_mutex_unlock(&s->mu);

            if (backend_slot_copy(s, r->slot_id, src_sid) == 0) {
                r->pf_done      = np;
                r->pos          = np;
                r->prefix_hit   = true;
                r->prefix_saved = true;
            } else {
                backend_slot_reset(s, r->slot_id);
                r->pf_done = 0;
                r->pos     = 0;
            }
            if (!r->pin_checkpoint) {
                pthread_mutex_lock(&s->mu);
                if (r->pinned_entry_idx >= 0 && s->prefixes[r->pinned_entry_idx].pin_count > 0) {
                    s->prefixes[r->pinned_entry_idx].pin_count--;
                }
                r->pinned_entry_idx = -1;
                (void)sched_compute_effective_B_locked(s);
                pthread_mutex_unlock(&s->mu);
            }
        } else {
            backend_slot_reset(s, r->slot_id);
        }
    }
}

static void sched_compact_active(TriPiScheduler *s) {
    int out = 0;
    for (int i = 0; i < s->n_active; i++) {
        if (s->active[i] != NULL) s->active[out++] = s->active[i];
    }
    s->n_active = out;
    pthread_mutex_lock(&s->mu);
    s->stats.active_requests = s->n_active;
    pthread_mutex_unlock(&s->mu);
}

static int32_t sample_row_from_h(TriPiScheduler *s, TriPiSchedReq *r, const float *h_row) {
    if (tripi_engine_logits(s->eng, h_row, s->logits_buf) != 0) return -1;
    return tripi_engine_sample(s->logits_buf, s->info.vocab, &r->gp, &r->rng_state, r->gen_ids, r->n_gen);
}

static int batch_pld_propose_l1(const TriPiSchedReq *r, int kmax, int32_t *out_draft) {
    if (!r || kmax <= 0 || !out_draft) return 0;
    const int n_total = r->n_prompt + r->n_gen;
    if (n_total < 4) return 0;
    /* Read token at logical stream index i (prompt_ids followed by gen_ids) */
    #define REQ_TOK_AT(idx) (((idx) < r->n_prompt) ? r->prompt_ids[(idx)] : r->gen_ids[(idx) - r->n_prompt])
    int max_n = (n_total - 1 < 8) ? (n_total - 1) : 8;
    for (int ng = max_n; ng >= 3; ng--) {
        int tail_start = n_total - ng;
        /* Search backwards from most recent occurrence for best locality */
        int limit_lo = (tail_start > 4096) ? (tail_start - 4096) : 0;
        for (int p = tail_start - 1; p >= limit_lo; p--) {
            if (REQ_TOK_AT(p + ng - 1) != REQ_TOK_AT(n_total - 1)) continue;
            bool match = true;
            for (int j = 0; j < ng - 1; j++) {
                if (REQ_TOK_AT(p + j) != REQ_TOK_AT(tail_start + j)) { match = false; break; }
            }
            if (match) {
                int avail = tail_start - (p + ng);
                int nd = (avail < kmax) ? avail : kmax;
                if (nd >= 2) {
                    for (int j = 0; j < nd; j++) out_draft[j] = REQ_TOK_AT(p + ng + j);
                    return nd;
                }
            }
        }
    }
    #undef REQ_TOK_AT
    return 0;
}

static void sched_step_active_batch(TriPiScheduler *s) {
    sched_prepare_newly_admitted(s);

    /* 1. Cancel any disconnected or backpressure-stalled requests first */
    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        bool paused = false;
        if (!req_check_backpressure(r, &paused)) {
            s->active[i] = NULL;
            req_finish(s, r, 0, "cancelled");
        }
    }
    sched_compact_active(s);
    if (s->n_active == 0) return;

    /* 2. Check if any active non-paused request still needs prefill (chunked <= 512 flattened rows) */
    int32_t sids[TRIPI_SCHED_MAX_BATCH], pos0s[TRIPI_SCHED_MAX_BATCH], lens[TRIPI_SCHED_MAX_BATCH];
    int     idx_map[TRIPI_SCHED_MAX_BATCH];
    int     n_pf = 0, total_rows = 0;
    bool    any_sampled = false;
    bool    any_finishes_pf = false;

    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        if (r->pf_done >= r->n_prompt) continue;
        bool paused = false;
        (void)req_check_backpressure(r, &paused);
        if (paused) continue;

        /* Stop exactly at prefix_len boundary if we want to save an immutable checkpoint! */
        int32_t target_end = r->n_prompt;
        if (!r->prefix_saved && r->prefix_len >= 16 && r->prefix_len < r->n_prompt &&
            r->pf_done < r->prefix_len && r->prefix_key[0]) {
            target_end = r->prefix_len;
        }
        int32_t rem = target_end - r->pf_done;
        int32_t avail_rows = TRIPI_SCHED_MAX_FLAT_ROWS - total_rows;
        if (avail_rows <= 0) break;
        int32_t chunk = (rem < avail_rows) ? rem : avail_rows;
        if (chunk <= 0) continue;

        sids[n_pf]    = r->slot_id;
        pos0s[n_pf]   = r->pf_done;
        lens[n_pf]    = chunk;
        idx_map[n_pf] = i;
        memcpy(s->flat_ids + total_rows, r->prompt_ids + r->pf_done, (size_t)chunk * sizeof(int32_t));
        total_rows += chunk;
        if (r->pf_done + chunk == r->n_prompt) {
            any_finishes_pf = true;
            if (r->gp.temperature > 0.0f || r->gp.repeat_penalty > 1.0f) any_sampled = true;
        }
        n_pf++;
    }

    if (n_pf > 0) {
        int rc = 0;
        if (any_finishes_pf && any_sampled) {
            /* Emit 1 final hidden row per slot (B rows) */
            rc = batch_forward_dispatch(s, n_pf, sids, pos0s, lens, s->flat_ids, 0, NULL, s->h_batch_buf);
        } else if (any_finishes_pf) {
            rc = batch_forward_dispatch(s, n_pf, sids, pos0s, lens, s->flat_ids, 0, s->argmax_buf, NULL);
        } else {
            rc = batch_forward_dispatch(s, n_pf, sids, pos0s, lens, s->flat_ids, 0, NULL, NULL);
        }
        if (rc != 0) {
            for (int b = 0; b < n_pf; b++) {
                TriPiSchedReq *r = s->active[idx_map[b]];
                s->active[idx_map[b]] = NULL;
                req_finish(s, r, rc, "error");
            }
            sched_compact_active(s);
            return;
        }

        int row_off = 0;
        for (int b = 0; b < n_pf; b++) {
            TriPiSchedReq *r = s->active[idx_map[b]];
            int32_t chunk = lens[b];
            r->pf_done += chunk;
            r->pos      = r->pf_done;

            /* Publish immutable split-prefix checkpoint right at prefix_len boundary! */
            if (!r->prefix_saved && r->prefix_len >= 16 && r->pf_done == r->prefix_len && r->prefix_key[0]) {
                r->prefix_saved = true;
                int eidx = -1;
                pthread_mutex_lock(&s->mu);
                int dst_sid = sched_reserve_prefix_slot_locked(s, r->prefix_key, r->prompt_ids, r->prefix_len, &eidx);
                pthread_mutex_unlock(&s->mu);
                if (dst_sid >= 0 && eidx >= 0) {
                    int crc = backend_slot_copy(s, dst_sid, r->slot_id);
                    pthread_mutex_lock(&s->mu);
                    if (crc == 0) {
                        s->prefixes[eidx].complete = true;
                        s->stats.prefix_saves++;
                        if (r->pin_checkpoint) {
                            r->pinned_entry_idx = eidx; /* Keep pin_count == 1 while active */
                        } else {
                            s->prefixes[eidx].pin_count--;
                        }
                    } else {
                        free(s->prefixes[eidx].tokens);
                        memset(&s->prefixes[eidx], 0, sizeof(PrefixEntry));
                        s->slot_state[dst_sid] = 0;
                    }
                    (void)sched_compute_effective_B_locked(s);
                    pthread_mutex_unlock(&s->mu);
                }
            }

            if (r->pf_done == r->n_prompt) {
                r->t_pf_end = sched_mono_sec();
                r->passes++;
                int32_t tok0 = -1;
                if (any_sampled) {
                    tok0 = sample_row_from_h(s, r, s->h_batch_buf + (size_t)b * (size_t)s->info.H);
                } else {
                    tok0 = s->argmax_buf[row_off + chunk - 1];
                }
                bool stop = false;
                if (tok0 < 0 || !req_record_token(s, r, tok0, &stop) || stop) {
                    s->active[idx_map[b]] = NULL;
                    req_finish(s, r, (tok0 < 0) ? -1 : 0, "stop");
                } else {
                    r->cur_tok      = tok0;
                    r->have_cur_tok = true;
                }
            }
            row_off += chunk;
        }
        pthread_mutex_lock(&s->mu);
        s->stats.batched_steps++;
        s->stats.batched_tokens += (uint64_t)total_rows;
        pthread_mutex_unlock(&s->mu);
        sched_compact_active(s);
        return;
    }

    /* 3. Continuous Batched Decode Step across all ready non-paused active requests */
    int n_dec = 0;
    bool dec_sampled = false;
    bool all_pld_eligible = true;
    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        if (!r->have_cur_tok) continue;
        bool paused = false;
        (void)req_check_backpressure(r, &paused);
        if (paused) continue;
        sids[n_dec]    = r->slot_id;
        pos0s[n_dec]   = r->pos;
        idx_map[n_dec] = i;
        if (r->gp.temperature > 0.0f || r->gp.repeat_penalty > 1.0f) {
            dec_sampled = true;
            all_pld_eligible = false;
        }
        if (!(r->gp.use_pld || r->gp.pld_policy == TRIPI_POLICY_ON) || r->pos + 16 >= s->info.tmax) {
            all_pld_eligible = false;
        }
        n_dec++;
    }
    if (n_dec == 0) {
        /* All active requests are currently paused on SSE backpressure; wait briefly for drain */
        usleep(5000);
        return;
    }

    int bc = batch_class_idx(n_dec);
    int cur_k = s->spec_k_class[bc];
    if (cur_k == 0 && all_pld_eligible && (s->spec_steps_class[bc] % 32u) == 0u) {
        cur_k = 3; /* Periodic re-probe */
    }
    if (cur_k > TRIPI_SCHED_MAX_VERIFY_ROW - 1) cur_k = TRIPI_SCHED_MAX_VERIFY_ROW - 1;

    /* Try batch-aware PLD speculative verification when beneficial */
    bool used_spec = false;
    if (all_pld_eligible && cur_k > 0) {
        int32_t draft_toks[TRIPI_SCHED_MAX_BATCH][TRIPI_SCHED_MAX_VERIFY_ROW];
        int32_t m_vers[TRIPI_SCHED_MAX_BATCH];
        int32_t any_draft = 0;
        int     tot_ver = 0;

        for (int b = 0; b < n_dec; b++) {
            TriPiSchedReq *r = s->active[idx_map[b]];
            draft_toks[b][0] = r->cur_tok;
            int kmax = min_i(cur_k, r->gp.max_new - r->n_gen - 1);
            if (kmax > TRIPI_SCHED_MAX_VERIFY_ROW - 1) kmax = TRIPI_SCHED_MAX_VERIFY_ROW - 1;
            int nd = (kmax >= 2) ? batch_pld_propose_l1(r, kmax, &draft_toks[b][1]) : 0;
            m_vers[b] = 1 + nd;
            if (nd > 0) any_draft = 1;
            tot_ver += m_vers[b];
        }

        if (any_draft && tot_ver <= TRIPI_SCHED_MAX_FLAT_ROWS) {
            used_spec = true;
            double t0 = sched_mono_sec();
            int off = 0;
            for (int b = 0; b < n_dec; b++) {
                memcpy(s->flat_ids + off, draft_toks[b], (size_t)m_vers[b] * sizeof(int32_t));
                off += m_vers[b];
            }
            int rc = batch_snapshot_dispatch(s, n_dec, sids);
            if (rc == 0) rc = batch_forward_dispatch(s, n_dec, sids, pos0s, m_vers, s->flat_ids, 1, s->argmax_buf, NULL);
            if (rc != 0) {
                for (int b = 0; b < n_dec; b++) {
                    TriPiSchedReq *r = s->active[idx_map[b]];
                    s->active[idx_map[b]] = NULL;
                    req_finish(s, r, rc, "error");
                }
                sched_compact_active(s);
                return;
            }

            int32_t commit_rows[TRIPI_SCHED_MAX_BATCH];
            int total_committed = 0;
            off = 0;
            for (int b = 0; b < n_dec; b++) {
                TriPiSchedReq *r = s->active[idx_map[b]];
                int mv = m_vers[b];
                int n_acc = 0;
                int32_t bonus = s->argmax_buf[off];
                for (int j = 0; j < mv - 1; j++) {
                    if (s->argmax_buf[off + j] == draft_toks[b][j + 1]) {
                        n_acc++;
                        bonus = s->argmax_buf[off + j + 1];
                    } else {
                        bonus = s->argmax_buf[off + j];
                        break;
                    }
                }
                r->passes++;
                r->drafted      += (mv - 1);
                r->accepted     += n_acc;
                r->pld_accepted += n_acc;

                /* Row 0 (cur_tok) is already fed into KV/GDN at pos0; each accepted draft j
                 * occupies row 1+j at pos0+1+j. Bonus becomes next step's cur_tok at pos0+1+n_acc. */
                int rows_in_kv = 1;
                int emitted = 0;
                bool stopped = false;
                for (int j = 0; j < n_acc && !stopped; j++) {
                    rows_in_kv++;
                    emitted++;
                    r->pos = pos0s[b] + rows_in_kv;
                    if (!req_record_token(s, r, draft_toks[b][j + 1], &stopped)) stopped = true;
                }
                if (!stopped) {
                    emitted++;
                    r->pos = pos0s[b] + rows_in_kv;
                    if (!req_record_token(s, r, bonus, &stopped)) stopped = true;
                    else if (!stopped) r->cur_tok = bonus;
                }
                commit_rows[b] = max_i(1, min_i(rows_in_kv, mv));
                total_committed += emitted;
                if (stopped) {
                    s->active[idx_map[b]] = NULL;
                    req_finish(s, r, 0, "stop");
                }
                off += mv;
            }
            (void)batch_commit_dispatch(s, n_dec, sids, pos0s, commit_rows, m_vers);

            double dt_ms = (sched_mono_sec() - t0) * 1e3;
            double ms_per_tok = dt_ms / (double)max_i(1, total_committed);
            s->ewma_spec_ms[bc] = (s->ewma_spec_ms[bc] > 0.0)
                                ? (0.8 * s->ewma_spec_ms[bc] + 0.2 * ms_per_tok) : ms_per_tok;
            s->spec_steps_class[bc]++;
            if (s->ewma_plain_ms[bc] > 0.0 && s->ewma_spec_ms[bc] > s->ewma_plain_ms[bc] * 1.05) {
                s->spec_k_class[bc] = max_i(0, cur_k - 1);
            } else if (total_committed > n_dec) {
                s->spec_k_class[bc] = min_i(6, cur_k + 1);
            }
            pthread_mutex_lock(&s->mu);
            s->stats.spec_k_current  = s->spec_k_class[bc];
            s->stats.batched_steps++;
            s->stats.batched_tokens += (uint64_t)total_committed;
            pthread_mutex_unlock(&s->mu);
            sched_compact_active(s);
        }
    }

    if (!used_spec) {
        double t0 = sched_mono_sec();
        for (int b = 0; b < n_dec; b++) {
            TriPiSchedReq *r = s->active[idx_map[b]];
            lens[b] = 1;
            s->flat_ids[b] = r->cur_tok;
        }
        int rc = 0;
        if (dec_sampled) {
            rc = batch_forward_dispatch(s, n_dec, sids, pos0s, lens, s->flat_ids, 0, NULL, s->h_batch_buf);
        } else {
            rc = batch_forward_dispatch(s, n_dec, sids, pos0s, lens, s->flat_ids, 0, s->argmax_buf, NULL);
        }
        if (rc != 0) {
            for (int b = 0; b < n_dec; b++) {
                TriPiSchedReq *r = s->active[idx_map[b]];
                s->active[idx_map[b]] = NULL;
                req_finish(s, r, rc, "error");
            }
            sched_compact_active(s);
            return;
        }
        for (int b = 0; b < n_dec; b++) {
            TriPiSchedReq *r = s->active[idx_map[b]];
            r->pos++;
            r->passes++;
            int32_t next_tok = dec_sampled
                             ? sample_row_from_h(s, r, s->h_batch_buf + (size_t)b * (size_t)s->info.H)
                             : s->argmax_buf[b];
            bool stop = false;
            if (next_tok < 0 || !req_record_token(s, r, next_tok, &stop) || stop) {
                s->active[idx_map[b]] = NULL;
                req_finish(s, r, (next_tok < 0) ? -1 : 0, "stop");
            } else {
                r->cur_tok = next_tok;
            }
        }
        double dt_ms = (sched_mono_sec() - t0) * 1e3;
        double ms_per_tok = dt_ms / (double)max_i(1, n_dec);
        s->ewma_plain_ms[bc] = (s->ewma_plain_ms[bc] > 0.0)
                             ? (0.8 * s->ewma_plain_ms[bc] + 0.2 * ms_per_tok) : ms_per_tok;
        s->spec_steps_class[bc]++;
        pthread_mutex_lock(&s->mu);
        s->stats.spec_k_current  = s->spec_k_class[bc];
        s->stats.batched_steps++;
        s->stats.batched_tokens += (uint64_t)n_dec;
        pthread_mutex_unlock(&s->mu);
        sched_compact_active(s);
    }
}

/* ============================================================================
 * Single-Owner Scheduler Main Loop
 * ============================================================================ */
static void *scheduler_main(void *arg) {
    TriPiScheduler *s = (TriPiScheduler *)arg;
    for (;;) {
        TriPiSchedReq *single_req = NULL;
        ExclusiveJob  *excl = NULL;

        pthread_mutex_lock(&s->mu);
        while (!s->stop && s->n_active == 0 && s->n_waiting == 0 && !s->excl_job) {
            pthread_cond_wait(&s->wake_cv, &s->mu);
        }
        if (s->stop) {
            /* Cancel all queued requests cleanly */
            while (s->wait_head) {
                TriPiSchedReq *r = s->wait_head;
                s->wait_head = r->q_next;
                r->q_next = NULL;
                s->n_waiting--;
                pthread_mutex_unlock(&s->mu);
                req_finish(s, r, -ECANCELED, "shutdown");
                pthread_mutex_lock(&s->mu);
            }
            s->wait_tail = NULL;
            if (s->excl_job) {
                s->excl_job->rc   = -ECANCELED;
                s->excl_job->done = true;
                s->excl_job       = NULL;
                pthread_cond_broadcast(&s->excl_cv);
            }
            pthread_mutex_unlock(&s->mu);
            for (int i = 0; i < s->n_active; i++) {
                if (s->active[i]) {
                    TriPiSchedReq *r = s->active[i];
                    s->active[i] = NULL;
                    req_finish(s, r, -ECANCELED, "shutdown");
                }
            }
            s->n_active = 0;
            break;
        }

        /* Service exclusive barrier (e.g., Mali-G720 vision encode) between steps */
        if (s->excl_job) {
            excl = s->excl_job;
            s->excl_job = NULL;
            pthread_mutex_unlock(&s->mu);
            excl->rc = excl->fn ? excl->fn(excl->ctx) : 0;
            pthread_mutex_lock(&s->mu);
            excl->done = true;
            pthread_cond_broadcast(&s->excl_cv);
            pthread_mutex_unlock(&s->mu);
            continue;
        }

        /* Optional micro-coalescing ONLY when explicitly configured (>0) and batch starting */
        if (s->n_active == 0 && s->n_waiting == 1 && s->cfg.coalesce_us > 0 && s->info.can_batch) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += (long)s->cfg.coalesce_us * 1000L;
            while (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            while (!s->stop && s->n_waiting == 1 && !s->excl_job) {
                if (pthread_cond_timedwait(&s->wake_cv, &s->mu, &ts) == ETIMEDOUT) break;
            }
        }

        if (s->n_active == 0 && s->wait_head && req_wants_single_stream(s, s->wait_head, s->n_waiting - 1)) {
            single_req   = s->wait_head;
            s->wait_head = single_req->q_next;
            if (!s->wait_head) s->wait_tail = NULL;
            single_req->q_next = NULL;
            s->n_waiting--;
            s->stats.active_requests = 1;
            s->stats.queued_requests = s->n_waiting;
            if (1 > s->stats.max_observed_batch) s->stats.max_observed_batch = 1;
            pthread_mutex_unlock(&s->mu);

            run_single_stream_request(s, single_req);

            pthread_mutex_lock(&s->mu);
            s->stats.active_requests = 0;
            pthread_mutex_unlock(&s->mu);
            continue;
        }

        sched_admit_batch_locked(s);
        pthread_mutex_unlock(&s->mu);

        if (s->n_active > 0) {
            sched_step_active_batch(s);
        }
    }
    return NULL;
}

/* ============================================================================
 * Public Lifecycle & Submission API
 * ============================================================================ */
TriPiScheduler *tripi_scheduler_create(TriPiEngine *eng, const TriPiSchedulerConfig *cfg_opt) {
    if (!eng) return NULL;
    TriPiScheduler *s = (TriPiScheduler *)calloc(1, sizeof(TriPiScheduler));
    if (!s) return NULL;
    s->eng = eng;
    tripi_engine_info(eng, &s->info);
    if (cfg_opt) s->cfg = *cfg_opt;
    else         tripi_scheduler_config_default(&s->cfg);

    if (s->cfg.max_batch <= 0) s->cfg.max_batch = s->info.can_batch ? 4 : 1;
    if (s->cfg.max_batch > TRIPI_SCHED_MAX_BATCH) s->cfg.max_batch = TRIPI_SCHED_MAX_BATCH;
    if (s->cfg.max_total_slots <= 0 || s->cfg.max_total_slots > TRIPI_SCHED_MAX_SLOTS) {
        s->cfg.max_total_slots = s->info.can_batch ? TRIPI_SCHED_MAX_SLOTS : 1;
    }
    if (!s->info.can_batch) {
        s->cfg.max_batch        = 1;
        s->cfg.max_total_slots  = 1;
        s->cfg.max_prefix_slots = 0;
    }
    if (s->cfg.sse_high_water_bytes == 0) s->cfg.sse_high_water_bytes = 64u * 1024u;
    if (s->cfg.sse_hard_water_bytes < s->cfg.sse_high_water_bytes) {
        s->cfg.sse_hard_water_bytes = s->cfg.sse_high_water_bytes * 4u;
    }
    if (s->cfg.sse_stall_deadline_ms <= 0) s->cfg.sse_stall_deadline_ms = 5000;

    for (int i = 0; i < 4; i++) s->spec_k_class[i] = 3;

    s->flat_ids    = (int32_t *)malloc(TRIPI_SCHED_MAX_FLAT_ROWS * sizeof(int32_t));
    s->argmax_buf  = (int32_t *)malloc(TRIPI_SCHED_MAX_FLAT_ROWS * sizeof(int32_t));
    s->h_batch_buf = (float   *)malloc((size_t)TRIPI_SCHED_MAX_BATCH * (size_t)s->info.H * sizeof(float));
    s->logits_buf  = (float   *)malloc((size_t)s->info.vocab * sizeof(float));
    if (!s->flat_ids || !s->argmax_buf || !s->h_batch_buf || !s->logits_buf) {
        free(s->flat_ids); free(s->argmax_buf); free(s->h_batch_buf); free(s->logits_buf);
        free(s);
        return NULL;
    }

    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->wake_cv, NULL);
    pthread_cond_init(&s->excl_cv, NULL);

    pthread_mutex_lock(&s->mu);
    (void)sched_compute_effective_B_locked(s);
    pthread_mutex_unlock(&s->mu);

    if (pthread_create(&s->thread, NULL, scheduler_main, s) != 0) {
        pthread_cond_destroy(&s->excl_cv);
        pthread_cond_destroy(&s->wake_cv);
        pthread_mutex_destroy(&s->mu);
        free(s->flat_ids); free(s->argmax_buf); free(s->h_batch_buf); free(s->logits_buf);
        free(s);
        return NULL;
    }
    s->thread_started = true;
    return s;
}

void tripi_scheduler_stop(TriPiScheduler *s) {
    if (!s) return;
    pthread_mutex_lock(&s->mu);
    s->stop = true;
    /* Mark all active requests cancelled so single-stream callback wakes immediately */
    for (int i = 0; i < s->n_active; i++) {
        if (s->active[i]) {
            pthread_mutex_lock(&s->active[i]->mu);
            s->active[i]->cancelled = true;
            pthread_mutex_unlock(&s->active[i]->mu);
            efd_signal(s->active[i]->wake_efd);
        }
    }
    pthread_cond_broadcast(&s->wake_cv);
    pthread_cond_broadcast(&s->excl_cv);
    pthread_mutex_unlock(&s->mu);

    if (s->thread_started) {
        pthread_join(s->thread, NULL);
        s->thread_started = false;
    }
}

void tripi_scheduler_destroy(TriPiScheduler *s) {
    if (!s) return;
    tripi_scheduler_stop(s);
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        free(s->prefixes[i].tokens);
    }
    if (s->info.family == TRIPI_FAMILY_MOE)   tripi_v2_moe_slot_free_all();
    if (s->info.family == TRIPI_FAMILY_QWEN4) tripi_v2_q4_slot_free_all();
    pthread_cond_destroy(&s->excl_cv);
    pthread_cond_destroy(&s->wake_cv);
    pthread_mutex_destroy(&s->mu);
    free(s->flat_ids);
    free(s->argmax_buf);
    free(s->h_batch_buf);
    free(s->logits_buf);
    free(s);
}

int tripi_scheduler_run_exclusive(TriPiScheduler *s, int (*fn)(void *ctx), void *ctx) {
    if (!s || !fn) return -EINVAL;
    ExclusiveJob job = { fn, ctx, 0, false };
    pthread_mutex_lock(&s->mu);
    while (!s->stop && s->excl_job != NULL) {
        pthread_cond_wait(&s->excl_cv, &s->mu);
    }
    if (s->stop) {
        pthread_mutex_unlock(&s->mu);
        return -ECANCELED;
    }
    s->excl_job = &job;
    pthread_cond_broadcast(&s->wake_cv);
    while (!job.done && !s->stop) {
        pthread_cond_wait(&s->excl_cv, &s->mu);
    }
    int rc = job.done ? job.rc : -ECANCELED;
    pthread_mutex_unlock(&s->mu);
    return rc;
}

TriPiSchedReq *tripi_scheduler_submit(TriPiScheduler *s, const TriPiSchedSubmit *sub) {
    if (!s || !sub || !sub->prompt_ids || sub->n_prompt <= 0) return NULL;
    TriPiSchedReq *r = (TriPiSchedReq *)calloc(1, sizeof(TriPiSchedReq));
    if (!r) return NULL;

    atomic_init(&r->refcount, 2); /* 1 for caller, 1 for scheduler */
    r->owner            = s;
    r->slot_id          = -1;
    r->pinned_entry_idx = -1;
    r->wake_efd         = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    r->t_submit         = sched_mono_sec();
    r->stream           = sub->stream;
    r->pin_checkpoint   = sub->pin_checkpoint;
    r->gp               = sub->gp;
    r->rng_state        = sub->gp.seed ? sub->gp.seed : 0x9E3779B97F4A7C15ULL;
    r->high_water_bytes = s->cfg.sse_high_water_bytes;
    r->hard_water_bytes = s->cfg.sse_hard_water_bytes;
    r->stall_deadline_ms = s->cfg.sse_stall_deadline_ms;
    pthread_mutex_init(&r->mu, NULL);
    pthread_cond_init(&r->done_cv, NULL);
    tripi_sdec_init(&r->sdec, tripi_engine_tokenizer(s->eng), true);

    r->prompt_ids = (int32_t *)malloc((size_t)sub->n_prompt * sizeof(int32_t));
    if (!r->prompt_ids) { req_destroy(r); return NULL; }
    memcpy(r->prompt_ids, sub->prompt_ids, (size_t)sub->n_prompt * sizeof(int32_t));
    r->n_prompt = sub->n_prompt;

    if (sub->prompt_embeds) {
        size_t nb = (size_t)sub->n_prompt * (size_t)s->info.H * sizeof(float);
        r->prompt_embeds = (float *)malloc(nb);
        if (!r->prompt_embeds) { req_destroy(r); return NULL; }
        memcpy(r->prompt_embeds, sub->prompt_embeds, nb);
    }

    if (sub->gp.stop_strings && sub->gp.n_stop_strings > 0) {
        r->stop_copies = (char **)calloc((size_t)sub->gp.n_stop_strings, sizeof(char *));
        r->stop_ptrs   = (const char **)calloc((size_t)sub->gp.n_stop_strings, sizeof(const char *));
        if (r->stop_copies && r->stop_ptrs) {
            for (int i = 0; i < sub->gp.n_stop_strings; i++) {
                if (sub->gp.stop_strings[i]) {
                    r->stop_copies[r->n_stops] = strdup(sub->gp.stop_strings[i]);
                    r->stop_ptrs[r->n_stops]   = r->stop_copies[r->n_stops];
                    r->n_stops++;
                }
            }
            r->gp.stop_strings   = r->stop_ptrs;
            r->gp.n_stop_strings = r->n_stops;
        }
    }

    r->prefix_len = (sub->prefix_len > 0 && sub->prefix_len < sub->n_prompt) ? sub->prefix_len : 0;
    r->prefix_id  = sub->prefix_id;
    if (r->prefix_len >= 16) {
        compute_prefix_key(&s->info, &r->prefix_id, r->prompt_ids, r->prefix_len, r->prefix_key);
    }

    pthread_mutex_lock(&s->mu);
    if (s->stop) {
        pthread_mutex_unlock(&s->mu);
        req_destroy(r);
        return NULL;
    }
    r->req_gen = ++s->next_gen;
    s->stats.req_gen_last = r->req_gen;
    s->stats.total_submitted++;
    if (s->wait_tail) s->wait_tail->q_next = r;
    else              s->wait_head = r;
    s->wait_tail = r;
    s->n_waiting++;
    s->stats.queued_requests = s->n_waiting;
    pthread_cond_broadcast(&s->wake_cv);
    pthread_mutex_unlock(&s->mu);
    return r;
}

uint64_t tripi_sched_req_gen(const TriPiSchedReq *r) { return r ? r->req_gen : 0; }
int      tripi_sched_req_wake_fd(const TriPiSchedReq *r) { return r ? r->wake_efd : -1; }
bool     tripi_sched_req_was_prefix_hit(const TriPiSchedReq *r) { return r ? r->prefix_hit : false; }
const char *tripi_sched_req_prefix_key(const TriPiSchedReq *r) { return r ? r->prefix_key : ""; }

bool tripi_sched_req_is_done(const TriPiSchedReq *r_const) {
    TriPiSchedReq *r = (TriPiSchedReq *)r_const;
    if (!r) return true;
    pthread_mutex_lock(&r->mu);
    bool d = r->done;
    pthread_mutex_unlock(&r->mu);
    return d;
}

bool tripi_sched_req_was_cancelled(const TriPiSchedReq *r_const) {
    TriPiSchedReq *r = (TriPiSchedReq *)r_const;
    if (!r) return false;
    pthread_mutex_lock(&r->mu);
    bool c = (r->cancelled || r->client_closed);
    pthread_mutex_unlock(&r->mu);
    return c;
}

int tripi_sched_req_pop_chunk(TriPiSchedReq *r, int32_t *out_tok, char **out_data, size_t *out_len) {
    if (!r || !out_data || !out_len) return -1;
    *out_data = NULL;
    *out_len  = 0;
    if (out_tok) *out_tok = -1;

    bool wake_sched = false;
    pthread_mutex_lock(&r->mu);
    SseNode *n = r->q_head;
    if (n) {
        r->q_head = n->next;
        if (!r->q_head) r->q_tail = NULL;
        if (r->queued_bytes >= n->len) r->queued_bytes -= n->len;
        else r->queued_bytes = 0;
        if (r->paused && r->queued_bytes <= (r->high_water_bytes / 2u)) {
            r->paused = false;
            wake_sched = true;
        }
        pthread_mutex_unlock(&r->mu);
        if (wake_sched) {
            pthread_mutex_lock(&r->owner->mu);
            pthread_cond_broadcast(&r->owner->wake_cv);
            pthread_mutex_unlock(&r->owner->mu);
        }
        if (out_tok) *out_tok = n->tok_id;
        *out_data = n->data;
        *out_len  = n->len;
        free(n);
        return 1;
    }
    bool done = r->done;
    efd_drain(r->wake_efd);
    pthread_mutex_unlock(&r->mu);
    return done ? -1 : 0;
}

void tripi_sched_req_cancel(TriPiSchedReq *r, const char *reason) {
    if (!r) return;
    pthread_mutex_lock(&r->mu);
    r->client_closed = true;
    r->cancelled     = true;
    if (reason && reason[0] && !r->stats.finish_reason[0]) {
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "%s", reason);
    }
    pthread_mutex_unlock(&r->mu);
    efd_signal(r->wake_efd);
    pthread_mutex_lock(&r->owner->mu);
    pthread_cond_broadcast(&r->owner->wake_cv);
    pthread_mutex_unlock(&r->owner->mu);
}

int tripi_sched_req_wait_done(TriPiSchedReq *r, int32_t **out_ids_opt, int *out_n_ids_opt,
                              TriPiGenStats *out_stats_opt) {
    if (!r) return -EINVAL;
    pthread_mutex_lock(&r->mu);
    while (!r->done) {
        pthread_cond_wait(&r->done_cv, &r->mu);
    }
    int rc = r->status_rc;
    if (out_stats_opt) *out_stats_opt = r->stats;
    if (out_ids_opt && out_n_ids_opt) {
        *out_ids_opt   = NULL;
        *out_n_ids_opt = r->n_gen;
        if (r->n_gen > 0 && r->gen_ids) {
            int32_t *cp = (int32_t *)malloc((size_t)r->n_gen * sizeof(int32_t));
            if (cp) {
                memcpy(cp, r->gen_ids, (size_t)r->n_gen * sizeof(int32_t));
                *out_ids_opt = cp;
            }
        }
    }
    pthread_mutex_unlock(&r->mu);
    return rc;
}

int tripi_scheduler_pin_prefix(TriPiScheduler *s, const char *key_hex) {
    if (!s || !key_hex || !key_hex[0]) return -EINVAL;
    pthread_mutex_lock(&s->mu);
    int rc = -ENOENT;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid && s->prefixes[i].complete &&
            strcmp(s->prefixes[i].key_hex, key_hex) == 0) {
            s->prefixes[i].pin_count++;
            (void)sched_compute_effective_B_locked(s);
            rc = 0;
            break;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return rc;
}

int tripi_scheduler_unpin_prefix(TriPiScheduler *s, const char *key_hex) {
    if (!s || !key_hex || !key_hex[0]) return -EINVAL;
    pthread_mutex_lock(&s->mu);
    int rc = -ENOENT;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid && strcmp(s->prefixes[i].key_hex, key_hex) == 0) {
            if (s->prefixes[i].pin_count > 0) s->prefixes[i].pin_count--;
            (void)sched_compute_effective_B_locked(s);
            rc = 0;
            break;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return rc;
}

void tripi_scheduler_stats(TriPiScheduler *s, TriPiSchedStats *out) {
    if (!s || !out) return;
    pthread_mutex_lock(&s->mu);
    (void)sched_compute_effective_B_locked(s);
    *out = s->stats;
    pthread_mutex_unlock(&s->mu);
}
