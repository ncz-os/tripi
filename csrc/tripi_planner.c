/*
 * tripi_planner.c - CIX P1 Capability Planner, CPU Ownership Map & Deduplicated Physical Memory Ledger.
 */
#define _GNU_SOURCE

#include "tripi_planner.h"
#include "tripi_cpu_topo.h"

#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TRIPI_DEFAULT_HEADROOM_BYTES (2560ULL * 1024ULL * 1024ULL) /* 2.5 GiB */
#define TRIPI_CIX_GM_SRAM_BYTES      (4ULL * 1024ULL * 1024ULL)    /* 4 MiB on-chip SRAM */

void tripi_mem_ledger_init(TriPiMemLedger *led) {
    if (!led) return;
    memset(led, 0, sizeof(*led));
    led->safety_headroom_bytes = TRIPI_DEFAULT_HEADROOM_BYTES;
    led->gm_sram_bytes         = TRIPI_CIX_GM_SRAM_BYTES;
    tripi_mem_ledger_refresh(led);
}

void tripi_mem_ledger_refresh(TriPiMemLedger *led) {
    if (!led) return;
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return;
    char line[256];
    uint64_t buffers = 0, cached = 0, sreclaim = 0;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long kb = 0;
        if (strncmp(line, "MemTotal:", 9) == 0 && sscanf(line + 9, "%lu", &kb) == 1) {
            led->mem_total_bytes = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "MemAvailable:", 13) == 0 && sscanf(line + 13, "%lu", &kb) == 1) {
            led->mem_avail_bytes = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "Buffers:", 8) == 0 && sscanf(line + 8, "%lu", &kb) == 1) {
            buffers = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "Cached:", 7) == 0 && sscanf(line + 7, "%lu", &kb) == 1) {
            cached = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "SReclaimable:", 13) == 0 && sscanf(line + 13, "%lu", &kb) == 1) {
            sreclaim = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "CmaTotal:", 9) == 0 && sscanf(line + 9, "%lu", &kb) == 1) {
            led->cma_total_bytes = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "CmaFree:", 8) == 0 && sscanf(line + 8, "%lu", &kb) == 1) {
            led->cma_free_bytes = (uint64_t)kb * 1024ULL;
        }
    }
    fclose(fp);
    /* Linux intentionally places movable clean page cache inside CMA and migrates or
     * drops those pages on demand during dma_alloc_coherent. Bound reclaimable CMA by
     * (cma_total - cma_free) and available clean file cache so live systems with full
     * GGUF page cache do not falsely reject NPU DMA admission. */
    uint64_t reclaim_pool = buffers + cached + sreclaim;
    if (led->cma_total_bytes > led->cma_free_bytes && reclaim_pool > 0) {
        uint64_t cma_used = led->cma_total_bytes - led->cma_free_bytes;
        led->cma_reclaimable_bytes = (reclaim_pool < cma_used) ? reclaim_pool : cma_used;
    } else {
        led->cma_reclaimable_bytes = 0;
    }
    if (led->safety_headroom_bytes == 0) {
        led->safety_headroom_bytes = TRIPI_DEFAULT_HEADROOM_BYTES;
    }
}

bool tripi_mem_ledger_can_admit(const TriPiMemLedger *led, uint64_t add_host_bytes, uint64_t add_cma_bytes) {
    if (!led) return false;
    if (led->mem_avail_bytes > 0) {
        uint64_t headroom = led->safety_headroom_bytes;
        /* On smaller test machines (<6 GiB total), scale headroom down to 25% of total RAM */
        if (led->mem_total_bytes > 0 && headroom > led->mem_total_bytes / 4ULL) {
            headroom = led->mem_total_bytes / 4ULL;
        }
        if (add_host_bytes + headroom > led->mem_avail_bytes) {
            return false;
        }
    }
    if (add_cma_bytes > 0 && led->cma_total_bytes > 0) {
        /* CMA is a constrained subset of RAM; check independently without double-subtracting.
         * Account for movable clean page cache that Linux reclaims on demand, capped at
         * total CMA minus our own already-allocated NPU DMA footprint. */
        uint64_t cma_reserve = 32ULL * 1024ULL * 1024ULL;
        uint64_t cma_cap = (led->cma_total_bytes > led->npu_dma_bytes)
                         ? (led->cma_total_bytes - led->npu_dma_bytes) : 0ULL;
        uint64_t cma_avail = led->cma_free_bytes + led->cma_reclaimable_bytes;
        if (cma_avail > cma_cap) cma_avail = cma_cap;
        if (add_cma_bytes + cma_reserve > cma_avail) {
            return false;
        }
    }
    return true;
}

static bool detect_cix_p1_topology(const cpu_set_t *allowed) {
    if (tripi_cpu_topo()->valid) {
        for (int c = 0; c < 12; c++) {
            if (!CPU_ISSET(c, allowed)) return false;
        }
        return true;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpu != 12) return false;
    /* Verify cpu0 (2.6 GHz A720) and cpu1..4 (A520) / cpu5..11 (A720) are online & permitted */
    for (int c = 0; c < 12; c++) {
        if (!CPU_ISSET(c, allowed)) return false;
    }
    /* Check CIX P1 frequency asymmetry: policy0 max > policy1 max if cpufreq exposed */
    FILE *f0 = fopen("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "r");
    FILE *f1 = fopen("/sys/devices/system/cpu/cpu1/cpufreq/cpuinfo_max_freq", "r");
    int m0 = 0, m1 = 0;
    if (f0) { (void)fscanf(f0, "%d", &m0); fclose(f0); }
    if (f1) { (void)fscanf(f1, "%d", &m1); fclose(f1); }
    if (m0 > 0 && m1 > 0) return (m0 > m1);
    return true;
}

void tripi_planner_select_cpus(TriPiCpuPhase phase, int requested_threads, TriPiCpuPlan *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->npu_host_cpu  = -1;
    out->vk_submit_cpu = -1;

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        for (int c = 0; c < 8; c++) CPU_SET(c, &allowed);
    }

    bool is_cix = detect_cix_p1_topology(&allowed);
    out->is_cix_p1 = is_cix;

    if (is_cix) {
        int BIG_ALL[8]  = { 0, 9, 10, 11, 5, 6, 7, 8 };
        int BIG_COOP[7] = { 9, 10, 11, 5, 6, 7, 8 };
        int BIG_TINY[6] = { 0, 9, 10, 11, 5, 6 };
        int LIT[4] = { 1, 2, 3, 4 };
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        if (topo->valid) {
            BIG_ALL[0] = topo->host;
            for (int i = 0; i < 7; i++) { BIG_COOP[i] = topo->workers[i]; BIG_ALL[i + 1] = topo->workers[i]; }
            BIG_TINY[0] = topo->host;
            for (int i = 0; i < 5; i++) BIG_TINY[i + 1] = topo->workers[i];
            for (int i = 0; i < 4; i++) LIT[i] = topo->little[i < topo->n_little ? i : topo->n_little - 1];
        }

        if (phase == TRIPI_CPU_PHASE_COOP_3WAY) {
            int nt = (requested_threads > 0 && requested_threads <= 7) ? requested_threads : 7;
            out->n_threads = nt;
            for (int i = 0; i < nt; i++) out->cpu_ids[i] = BIG_COOP[i];
            out->npu_host_cpu  = BIG_ALL[0];
            out->vk_submit_cpu = LIT[0];
            out->a520_cpus[0]  = LIT[1];
            out->a520_cpus[1]  = LIT[2];
            out->a520_cpus[2]  = LIT[3];
            out->n_a520        = 3;
        } else if (phase == TRIPI_CPU_PHASE_TINY_DENSE) {
            int nt = (requested_threads > 0 && requested_threads <= 8) ? requested_threads : 6;
            out->n_threads = nt;
            for (int i = 0; i < nt; i++) out->cpu_ids[i] = (nt <= 6) ? BIG_TINY[i] : BIG_ALL[i];
            out->a520_cpus[0] = LIT[0]; out->a520_cpus[1] = LIT[1];
            out->a520_cpus[2] = LIT[2]; out->a520_cpus[3] = LIT[3];
            out->n_a520 = 4;
        } else {
            /* Pure CPU MoE decode or CPU prefill: all 8 A720 performance cores */
            int nt = (requested_threads > 0 && requested_threads <= 8) ? requested_threads : 8;
            out->n_threads = nt;
            for (int i = 0; i < nt; i++) out->cpu_ids[i] = BIG_ALL[i];
            out->vk_submit_cpu = LIT[0]; /* Dedicated A520 core matches vk_a520_worker_fn */
            out->npu_host_cpu  = LIT[1]; /* Non-overlapping A520 core for NPU worker */
            out->a520_cpus[0]  = LIT[2];
            out->a520_cpus[1]  = LIT[3];
            out->n_a520        = 2;
        }
        return;
    }

    /* Generic host fallback: pick up to requested_threads permitted CPUs */
    int want = (requested_threads > 0 && requested_threads <= 8) ? requested_threads : 8;
    int got = 0;
    for (int c = 0; c < CPU_SETSIZE && got < want; c++) {
        if (CPU_ISSET(c, &allowed)) out->cpu_ids[got++] = c;
    }
    if (got == 0) {
        out->cpu_ids[0] = 0;
        got = 1;
    }
    out->n_threads = got;
}

void tripi_planner_log_summary(const char *arch, const TriPiResolvedPlan *plan) {
    if (!plan) return;
    char cpus_s[64];
    size_t pos = 0;
    cpus_s[0] = '\0';
    for (int i = 0; i < plan->cpu.n_threads && pos + 8 < sizeof(cpus_s); i++) {
        pos += (size_t)snprintf(cpus_s + pos, sizeof(cpus_s) - pos, "%s%d", (i > 0) ? "," : "", plan->cpu.cpu_ids[i]);
    }
    fprintf(stderr,
            "[tripi_plan] arch=%s nt=%d cpus=[%s] kv=%s npu=%s(%s) gpu_head=%s(%.2f) "
            "mem_avail=%.2fGiB cma_free=%.0fMiB\n",
            arch ? arch : "?",
            plan->cpu.n_threads, cpus_s,
            plan->resolved_kv_type == 1 ? "q8_0" : "f16",
            plan->npu_enabled ? (plan->npu_lazy ? "lazy" : "eager") : "off",
            plan->npu_available ? "avail" : "none",
            plan->gpu_head_enabled ? "on" : "off",
            plan->gpu_head_frac,
            (double)plan->mem.mem_avail_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)plan->mem.cma_free_bytes / (1024.0 * 1024.0));
}
