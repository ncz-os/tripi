/*
 * tripi_planner.h - CIX P1 Capability Planner, TriPiPolicy ABI, CPU Ownership & Physical Memory Ledger.
 */
#ifndef TRIPI_PLANNER_H
#define TRIPI_PLANNER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Signed policy ABI:
 *   Zero-initialized structs evaluate to TRIPI_POLICY_OFF (0).
 *   Explicit *_default() initializers select TRIPI_POLICY_AUTO (-1) where eligible.
 */
typedef int8_t TriPiPolicy;

enum {
    TRIPI_POLICY_AUTO = -1,
    TRIPI_POLICY_OFF  =  0,
    TRIPI_POLICY_ON   =  1,
};

static inline bool tripi_policy_valid(TriPiPolicy p) {
    return (p == TRIPI_POLICY_AUTO || p == TRIPI_POLICY_OFF || p == TRIPI_POLICY_ON);
}

static inline bool tripi_policy_resolve(TriPiPolicy p, bool auto_default) {
    if (p == TRIPI_POLICY_ON)  return true;
    if (p == TRIPI_POLICY_OFF) return false;
    return auto_default;
}

typedef enum {
    TRIPI_CPU_PHASE_TINY_DENSE = 0, /* <1B dense (e.g. ERNIE): 6x A720 */
    TRIPI_CPU_PHASE_MOE_DECODE = 1, /* Pure CPU MoE decode: 8x A720 */
    TRIPI_CPU_PHASE_COOP_3WAY  = 2, /* 3-way NPU/GPU/CPU: 7x A720 {9..11,5..8}, cpu0=NPU, cpu1=VK */
    TRIPI_CPU_PHASE_CPU_PREFILL= 3, /* CPU-only prefill: 8x A720 */
} TriPiCpuPhase;

typedef struct {
    int  n_threads;
    int  cpu_ids[8];
    int  npu_host_cpu;   /* dedicated NPU host core (-1 if unused) */
    int  vk_submit_cpu;  /* dedicated Vulkan submit A520 core (-1 if unused) */
    int  a520_cpus[4];   /* remaining A520 cores for recall/NVMe */
    int  n_a520;
    bool is_cix_p1;
} TriPiCpuPlan;

typedef struct {
    /* Live /proc/meminfo snapshot */
    uint64_t mem_total_bytes;
    uint64_t mem_avail_bytes;
    uint64_t cma_total_bytes;
    uint64_t cma_free_bytes;
    uint64_t cma_reclaimable_bytes; /* clean movable page cache reclaimable from CMA */

    /* Separate non-double-counted physical memory categories */
    uint64_t host_anon_bytes;      /* KV, GDN/Conv state, scratch, CPU packed weights */
    uint64_t file_map_bytes;       /* GGUF + mmap pack working set */
    uint64_t npu_wbuf_bytes;       /* unmapped physical NPU WBUFs */
    uint64_t npu_dma_bytes;        /* /dev/aipu DMA + alignment overhead */
    uint64_t vk_device_bytes;      /* deduplicated Vulkan backing allocations */
    uint64_t gm_sram_bytes;        /* on-chip 4 MiB GM SRAM (distinct from host DRAM) */
    uint64_t transient_peak_bytes; /* simultaneous pack/staging/snapshot peak */
    uint64_t safety_headroom_bytes;/* default 2.5 GiB reserve */
} TriPiMemLedger;

typedef struct {
    TriPiCpuPlan   cpu;
    TriPiMemLedger mem;
    int            resolved_kv_type;      /* 0=f16, 1=q8_0 */
    bool           npu_available;
    bool           npu_enabled;
    bool           npu_lazy;
    bool           gpu_head_enabled;
    float          gpu_head_frac;
    bool           bounded_kv_enabled;
    char           npu_dir[1024];
} TriPiResolvedPlan;

/* Query live /proc/meminfo into ledger (preserving existing category counters unless zeroed). */
void tripi_mem_ledger_init(TriPiMemLedger *led);
void tripi_mem_ledger_refresh(TriPiMemLedger *led);

/* Admission check: verifies BOTH MemAvailable (with safety headroom) AND CmaFree
 * without double-subtracting CMA from MemAvailable. */
bool tripi_mem_ledger_can_admit(const TriPiMemLedger *led, uint64_t add_host_bytes, uint64_t add_cma_bytes);

/* Build verified phase-dependent CPU affinity plan respecting sched_getaffinity(). */
void tripi_planner_select_cpus(TriPiCpuPhase phase, int requested_threads, TriPiCpuPlan *out);

/* Resolve model defaults (KV dtype, CPU phase, lazy/eager NPU, memory admission) */
void tripi_planner_log_summary(const char *arch, const TriPiResolvedPlan *plan);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PLANNER_H */
