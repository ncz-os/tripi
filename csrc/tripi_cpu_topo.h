/*
 * tripi_cpu_topo.h - runtime detection of the big/little CPU layout.
 *
 * TriPi pins its worker threads to fixed CPU numbers. Those numbers describe
 * the device-tree boot of the CIX P1, where cpu0 is the 2.6 GHz host core,
 * cpu1..4 are the Cortex-A520 efficiency cores and cpu5..11 are Cortex-A720
 * performance cores. An ACPI boot numbers the same cores differently (for
 * example the A520 cores appear as cpu2..5), so the constants put an
 * efficiency core in the worker pool and a performance core in the helper role.
 *
 * This header derives the roles from the kernel's cpu_capacity (with the
 * MIDR part number as a fallback). When the layout matches the original
 * device-tree numbering it returns exactly the original constants, so behavior
 * on that layout does not change. When no big.LITTLE layout can be read,
 * valid is 0 and callers keep their built-in defaults.
 *
 * Header-only on purpose: each shared library is compiled from one source file.
 */
#ifndef TRIPI_CPU_TOPO_H
#define TRIPI_CPU_TOPO_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TRIPI_TOPO_MAX_CPUS 32

typedef struct {
    int valid;      /* 1 when a big.LITTLE layout with >= 8 big and >= 2 little cores was read */
    int dt_layout;  /* 1 when it matches the original device-tree numbering */
    int n_big, n_little;
    int big[TRIPI_TOPO_MAX_CPUS];    /* performance cores, fastest first, ties by cpu number */
    int little[TRIPI_TOPO_MAX_CPUS]; /* efficiency cores, ascending */
    int host;         /* NPU host / lead core */
    int workers[7];   /* cooperative worker pool */
    int vk;           /* Vulkan submit helper (efficiency core) */
    int npu_helper;   /* dedicated NPU waiter (efficiency core) */
} TriPiCpuTopo;

static inline long tripi_topo_read_long(const char *path, long dflt) {
    FILE *f = fopen(path, "r");
    if (!f) return dflt;
    long v = dflt;
    if (fscanf(f, "%ld", &v) != 1) v = dflt;
    fclose(f);
    return v;
}

/* 1 = efficiency (A520-class), 0 = performance, -1 = unknown */
static inline int tripi_topo_is_little(int cpu) {
    char p[96];
    snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
    long cap = tripi_topo_read_long(p, -1);
    if (cap >= 0) return cap < 512;
    snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu);
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    unsigned long long midr = 0;
    int ok = (fscanf(f, "%llx", &midr) == 1);
    fclose(f);
    if (!ok) return -1;
    unsigned part = (unsigned)((midr >> 4) & 0xfff);
    if (part == 0xd80) return 1; /* Cortex-A520 */
    if (part == 0xd81) return 0; /* Cortex-A720 */
    return -1;
}

static inline const TriPiCpuTopo *tripi_cpu_topo(void) {
    static TriPiCpuTopo T;
    static int state; /* 0 = not run, 1 = running, 2 = done */
    int expect = 0;
    if (__atomic_load_n(&state, __ATOMIC_ACQUIRE) == 2) return &T;
    if (!__atomic_compare_exchange_n(&state, &expect, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&state, __ATOMIC_ACQUIRE) != 2) { }
        return &T;
    }
    memset(&T, 0, sizeof(T));
    long ncpu = 12;
    {
        int found = 0;
        for (int c = 0; c < TRIPI_TOPO_MAX_CPUS; c++) {
            char p[96];
            snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE *f = fopen(p, "r");
            if (f) { fclose(f); found = c + 1; }
        }
        if (found > 0) ncpu = found;
    }
    long fmax[TRIPI_TOPO_MAX_CPUS];
    int unknown = 0;
    for (int c = 0; c < ncpu && c < TRIPI_TOPO_MAX_CPUS; c++) {
        char p[96];
        snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        fmax[c] = tripi_topo_read_long(p, 0);
        int l = tripi_topo_is_little(c);
        if (l < 0) { unknown++; continue; }
        if (l) T.little[T.n_little++] = c; else T.big[T.n_big++] = c;
    }
    if (!unknown && T.n_big >= 8 && T.n_little >= 2) {
        /* stable insertion sort: fastest first, ties keep ascending cpu number */
        for (int i = 1; i < T.n_big; i++) {
            int v = T.big[i], j = i - 1;
            while (j >= 0 && fmax[T.big[j]] < fmax[v]) { T.big[j + 1] = T.big[j]; j--; }
            T.big[j + 1] = v;
        }
        T.valid = 1;
        T.dt_layout = (T.n_little == 4 && T.little[0] == 1 && T.little[1] == 2 &&
                       T.little[2] == 3 && T.little[3] == 4 && T.n_big == 8);
        if (T.dt_layout) {
            static const int dt_workers[7] = { 9, 10, 11, 5, 6, 7, 8 };
            memcpy(T.workers, dt_workers, sizeof(dt_workers));
            T.host = 0; T.vk = 1; T.npu_helper = 2;
        } else {
            T.host = T.big[0];
            for (int i = 0; i < 7; i++) T.workers[i] = T.big[1 + i];
            T.vk = T.little[0];
            T.npu_helper = T.little[1];
        }
    }
    __atomic_store_n(&state, 2, __ATOMIC_RELEASE);
    return &T;
}

/* 1 when cpu is an efficiency core under the detected (or, if undetected, the legacy) layout */
static inline int tripi_topo_cpu_is_little(int cpu) {
    const TriPiCpuTopo *t = tripi_cpu_topo();
    if (!t->valid) return cpu >= 1 && cpu <= 4;
    for (int i = 0; i < t->n_little; i++) if (t->little[i] == cpu) return 1;
    return 0;
}

#endif
