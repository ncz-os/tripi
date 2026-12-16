// TriPi v4 Explicit Runtime, Per-Instance Worker Pool & Resource Accounting.
#define _GNU_SOURCE
#include "tripi_v4_internal.h"

#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *tripi_v4_alloc(TriPiRuntime *rt, size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~63u;
    if (rt && rt->ram_limit_bytes > 0) {
        uint64_t cur = atomic_load_explicit(&rt->ram_used_bytes, memory_order_acquire);
        if (cur + sz > rt->ram_limit_bytes) return NULL;
    }
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    if (rt) {
        uint64_t now = atomic_fetch_add_explicit(&rt->ram_used_bytes, sz, memory_order_acq_rel) + sz;
        uint64_t prev = atomic_load_explicit(&rt->ram_peak_bytes, memory_order_relaxed);
        while (now > prev &&
               !atomic_compare_exchange_weak_explicit(&rt->ram_peak_bytes, &prev, now,
                                                      memory_order_release, memory_order_relaxed)) {
        }
    }
    return p;
}

void tripi_v4_free(TriPiRuntime *rt, void *ptr, size_t nbytes) {
    if (!ptr) return;
    if (rt && nbytes > 0) {
        size_t sz = (nbytes + 63u) & ~63u;
        atomic_fetch_sub_explicit(&rt->ram_used_bytes, sz, memory_order_acq_rel);
    }
    free(ptr);
}

static void v4_pin_cpu(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static double v4_cpu_weight(int cpu) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    FILE *f = fopen(path, "r");
    double mhz = 2300.0;
    if (f) {
        long khz = 0;
        if (fscanf(f, "%ld", &khz) == 1 && khz > 0) mhz = (double)khz / 1000.0;
        fclose(f);
    }
    if (mhz >= 2450.0) mhz *= 1.025;
    return mhz;
}

typedef struct {
    TriPiRuntime *rt;
    int           tid;
} V4WorkerArg;

static void *v4_worker_main(void *arg) {
    V4WorkerArg *wa = (V4WorkerArg *)arg;
    TriPiRuntime *rt = wa->rt;
    const int tid = wa->tid;
    free(wa);

    if (rt->cpu_ids[tid] >= 0) v4_pin_cpu(rt->cpu_ids[tid]);
    int my_gen = 0;
    while (!atomic_load_explicit(&rt->stop, memory_order_acquire)) {
        int spins = 0;
        while (atomic_load_explicit(&rt->gen, memory_order_acquire) == my_gen) {
            if (atomic_load_explicit(&rt->stop, memory_order_acquire)) return NULL;
            if (++spins < 400000) {
#if defined(__aarch64__)
                __asm__ volatile("yield" ::: "memory");
#else
                sched_yield();
#endif
            } else {
                pthread_mutex_lock(&rt->mu);
                atomic_fetch_add_explicit(&rt->sleeping, 1, memory_order_seq_cst);
                while (atomic_load_explicit(&rt->gen, memory_order_seq_cst) == my_gen &&
                       !atomic_load_explicit(&rt->stop, memory_order_acquire)) {
                    pthread_cond_wait(&rt->cv, &rt->mu);
                }
                atomic_fetch_sub_explicit(&rt->sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&rt->mu);
                spins = 0;
            }
        }
        my_gen = atomic_load_explicit(&rt->gen, memory_order_acquire);
        if (atomic_load_explicit(&rt->stop, memory_order_acquire)) return NULL;
        rt->fn(tid, rt->nt, rt->ctx);
        atomic_fetch_add_explicit(&rt->done_cnt, 1, memory_order_release);
    }
    return NULL;
}

void tripi_v4_parallel(TriPiRuntime *rt, TriPiV4TaskFn fn, void *ctx) {
    if (!rt || rt->nt <= 1) {
        fn(0, 1, ctx);
        return;
    }
    pthread_mutex_lock(&rt->dispatch_mu);
    rt->fn = fn;
    rt->ctx = ctx;
    atomic_store_explicit(&rt->done_cnt, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&rt->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&rt->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&rt->mu);
        pthread_cond_broadcast(&rt->cv);
        pthread_mutex_unlock(&rt->mu);
    }
    fn(0, rt->nt, ctx);
    const int need = rt->nt - 1;
    int wspins = 0;
    while (atomic_load_explicit(&rt->done_cnt, memory_order_acquire) < need) {
        if (++wspins >= 40000) {
            if (atomic_load_explicit(&rt->sleeping, memory_order_seq_cst) > 0) {
                pthread_mutex_lock(&rt->mu);
                pthread_cond_broadcast(&rt->cv);
                pthread_mutex_unlock(&rt->mu);
            }
            wspins = 0;
        }
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#else
        sched_yield();
#endif
    }
    pthread_mutex_unlock(&rt->dispatch_mu);
}

void tripi_v4_split_range(const TriPiRuntime *rt, int tid, int total, int align, int *lo, int *hi) {
    if (!rt || rt->nt <= 1) {
        *lo = 0;
        *hi = total;
        return;
    }
    int units = total / align;
    int u0 = (int)(units * rt->w_pref[tid] + 0.5);
    int u1 = (int)(units * rt->w_pref[tid + 1] + 0.5);
    if (tid == 0) u0 = 0;
    if (tid == rt->nt - 1) u1 = units;
    *lo = u0 * align;
    *hi = u1 * align;
}

uint32_t tripi_v4_abi_version(void) {
    return TRIPI_V4_ABI_VERSION;
}

int tripi_runtime_create(const TriPiRuntimeConfig *cfg, TriPiRuntime **out) {
    if (!out) return TRIPI_EINVAL;
    *out = NULL;
    if (cfg && cfg->struct_size != 0 && cfg->struct_size != sizeof(TriPiRuntimeConfig)) {
        return TRIPI_EINVAL;
    }
    if (cfg && cfg->abi_version != 0 && cfg->abi_version != TRIPI_V4_ABI_VERSION) {
        return TRIPI_EINVAL;
    }

    TriPiRuntime *rt = (TriPiRuntime *)calloc(1, sizeof(TriPiRuntime));
    if (!rt) return TRIPI_ENOMEM;

    int nt = (cfg && cfg->worker_count > 0) ? (int)cfg->worker_count : 4;
    if (nt < 1) nt = 1;
    if (nt > TRIPI_V4_MAX_THREADS) nt = TRIPI_V4_MAX_THREADS;
    rt->nt = nt;
    rt->ram_limit_bytes = cfg ? cfg->ram_limit_bytes : 0;
    rt->cma_limit_bytes = cfg ? cfg->cma_limit_bytes : 0;

    double wsum = 0.0;
    double ws[TRIPI_V4_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        int cid = (cfg && cfg->cpu_ids[i] >= 0) ? cfg->cpu_ids[i] : -1;
        rt->cpu_ids[i] = cid;
        ws[i] = (cid >= 0) ? v4_cpu_weight(cid) : 2300.0;
        wsum += ws[i];
    }
    rt->w_pref[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < nt; i++) {
        acc += ws[i];
        rt->w_pref[i + 1] = acc / wsum;
    }
    rt->w_pref[nt] = 1.0;

    pthread_mutex_init(&rt->mu, NULL);
    pthread_mutex_init(&rt->dispatch_mu, NULL);
    pthread_cond_init(&rt->cv, NULL);
    atomic_store(&rt->gen, 0);
    atomic_store(&rt->done_cnt, 0);
    atomic_store(&rt->stop, 0);
    atomic_store(&rt->sleeping, 0);

    for (int i = 1; i < nt; i++) {
        V4WorkerArg *wa = (V4WorkerArg *)malloc(sizeof(V4WorkerArg));
        if (!wa) {
            rt->nt = i;
            tripi_runtime_destroy(rt);
            return TRIPI_ENOMEM;
        }
        wa->rt = rt;
        wa->tid = i;
        if (pthread_create(&rt->threads[i], NULL, v4_worker_main, wa) != 0) {
            free(wa);
            rt->nt = i;
            tripi_runtime_destroy(rt);
            return TRIPI_ENOMEM;
        }
    }
    rt->initialized = 1;
    *out = rt;
    return TRIPI_OK;
}

void tripi_runtime_destroy(TriPiRuntime *rt) {
    if (!rt) return;
    atomic_store_explicit(&rt->stop, 1, memory_order_release);
    pthread_mutex_lock(&rt->mu);
    pthread_cond_broadcast(&rt->cv);
    pthread_mutex_unlock(&rt->mu);
    for (int i = 1; i < rt->nt; i++) {
        pthread_join(rt->threads[i], NULL);
    }
    pthread_cond_destroy(&rt->cv);
    pthread_mutex_destroy(&rt->dispatch_mu);
    pthread_mutex_destroy(&rt->mu);
    free(rt);
}

int tripi_runtime_stats(const TriPiRuntime *rt, TriPiRuntimeStats *out) {
    if (!rt || !out) return TRIPI_EINVAL;
    memset(out, 0, sizeof(*out));
    out->abi_version     = TRIPI_V4_ABI_VERSION;
    out->struct_size     = sizeof(TriPiRuntimeStats);
    out->worker_count    = (uint32_t)rt->nt;
    out->live_models     = atomic_load_explicit(&rt->live_models, memory_order_acquire);
    out->live_workspaces = atomic_load_explicit(&rt->live_workspaces, memory_order_acquire);
    out->live_sequences  = atomic_load_explicit(&rt->live_sequences, memory_order_acquire);
    out->live_snapshots  = atomic_load_explicit(&rt->live_snapshots, memory_order_acquire);
    out->ram_used_bytes  = atomic_load_explicit(&rt->ram_used_bytes, memory_order_acquire);
    out->ram_peak_bytes  = atomic_load_explicit(&rt->ram_peak_bytes, memory_order_acquire);
    out->ram_limit_bytes = rt->ram_limit_bytes;
    out->cma_used_bytes  = atomic_load_explicit(&rt->cma_used_bytes, memory_order_acquire);
    out->cma_limit_bytes = rt->cma_limit_bytes;
    return TRIPI_OK;
}
