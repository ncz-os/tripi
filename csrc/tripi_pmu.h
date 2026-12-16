/*
 * tripi_pmu.h - Linux perf_event_open PMU counter probe for CIX P1 (arm_cmn_0 / arm_dsu_0).
 *
 * Detects system-wide coherent mesh (CMN-700 HN-F memory controller requests) and DSU L3
 * bus-access counters. Opens counters when permitted (root or perf_event_paranoid <= 0)
 * and cleanly reports scope/unavailability otherwise without failing inference.
 */
#ifndef TRIPI_PMU_H
#define TRIPI_PMU_H

#include <errno.h>
#include <linux/perf_event.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef struct {
    bool     cmn_sysfs_present;
    bool     dsu_sysfs_present;
    bool     core_pmu_present;
    int      paranoid;
    int      cmn_type;
    int      dsu_type;
    uint64_t cmn_hnf_mc_cfg;
    uint64_t dsu_bus_cfg;
    char     scope[128];
} TriPiPmuCaps;

typedef struct {
    int      fd_cmn;
    int      fd_cmn_cyc;
    int      fd_dsu;
    bool     cmn_active;
    bool     cmn_counting;
    bool     dsu_active;
    uint64_t cmn_hnf_mc_reqs;
    uint64_t cmn_dtc_cycles;
    uint64_t dsu_bus_access;
    char     scope[160];
} TriPiPmuSession;

static inline int tripi_pmu_read_int_file(const char *path, int *out_val) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int v = 0;
    int ok = (fscanf(f, "%d", &v) == 1) ? 0 : -1;
    fclose(f);
    if (ok == 0 && out_val) *out_val = v;
    return ok;
}

static inline int tripi_pmu_parse_event_cfg(const char *path, uint64_t *out_cfg) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char buf[256];
    if (!fgets(buf, sizeof(buf), f)) { fclose(f); return -1; }
    fclose(f);
    uint64_t type_val = 0, event_val = 0;
    bool got = false;
    char *p = buf;
    while (p && *p) {
        if (strncmp(p, "type=", 5) == 0) {
            type_val = strtoull(p + 5, NULL, 0);
            got = true;
        } else if (strncmp(p, "eventid=", 8) == 0) {
            event_val = strtoull(p + 8, NULL, 0);
            got = true;
        } else if (strncmp(p, "event=", 6) == 0) {
            event_val = strtoull(p + 6, NULL, 0);
            got = true;
        }
        p = strchr(p, ',');
        if (p) p++;
    }
    if (!got) return -1;
    /* ARM CMN-700 encodes type in bits [15:0] and eventid in bits [26:16]; DSU uses event in [31:0]. */
    if (type_val != 0) *out_cfg = (type_val & 0xFFFFULL) | ((event_val & 0x7FFULL) << 16);
    else               *out_cfg = (event_val & 0xFFFFFFFFULL);
    return 0;
}

static inline void tripi_pmu_probe_caps(TriPiPmuCaps *caps) {
    memset(caps, 0, sizeof(*caps));
    caps->paranoid = 99;
    caps->cmn_type = -1;
    caps->dsu_type = -1;
    (void)tripi_pmu_read_int_file("/proc/sys/kernel/perf_event_paranoid", &caps->paranoid);
    if (tripi_pmu_read_int_file("/sys/bus/event_source/devices/arm_cmn_0/type", &caps->cmn_type) == 0) {
        caps->cmn_sysfs_present = true;
        (void)tripi_pmu_parse_event_cfg("/sys/bus/event_source/devices/arm_cmn_0/events/hnf_mc_reqs", &caps->cmn_hnf_mc_cfg);
    }
    if (tripi_pmu_read_int_file("/sys/bus/event_source/devices/arm_dsu_0/type", &caps->dsu_type) == 0) {
        caps->dsu_sysfs_present = true;
        (void)tripi_pmu_parse_event_cfg("/sys/bus/event_source/devices/arm_dsu_0/events/bus_access", &caps->dsu_bus_cfg);
    }
    int tmp = 0;
    if (tripi_pmu_read_int_file("/sys/bus/event_source/devices/armv8_pmuv3/type", &tmp) == 0) {
        caps->core_pmu_present = true;
    }
    snprintf(caps->scope, sizeof(caps->scope), "cmn=%d dsu=%d core=%d paranoid=%d",
             caps->cmn_sysfs_present ? 1 : 0, caps->dsu_sysfs_present ? 1 : 0,
             caps->core_pmu_present ? 1 : 0, caps->paranoid);
}

static inline int tripi_pmu_open_syswide(uint32_t type, uint64_t config) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type     = type;
    pe.size     = sizeof(pe);
    pe.config   = config;
    pe.disabled = 1;
    return (int)syscall(__NR_perf_event_open, &pe, -1, 0, -1, PERF_FLAG_FD_CLOEXEC);
}

static inline void tripi_pmu_start(TriPiPmuSession *s, const TriPiPmuCaps *caps) {
    memset(s, 0, sizeof(*s));
    s->fd_cmn = -1;
    s->fd_cmn_cyc = -1;
    s->fd_dsu = -1;
    if (!caps) { snprintf(s->scope, sizeof(s->scope), "unprobed"); return; }
    int last_err = 0;
    if (caps->cmn_sysfs_present && caps->cmn_type >= 0 && caps->cmn_hnf_mc_cfg != 0) {
        s->fd_cmn = tripi_pmu_open_syswide((uint32_t)caps->cmn_type, caps->cmn_hnf_mc_cfg);
        if (s->fd_cmn >= 0) {
            ioctl(s->fd_cmn, PERF_EVENT_IOC_RESET, 0);
            ioctl(s->fd_cmn, PERF_EVENT_IOC_ENABLE, 0);
            s->cmn_active = true;
        } else {
            last_err = errno;
        }
        s->fd_cmn_cyc = tripi_pmu_open_syswide((uint32_t)caps->cmn_type, 0x3ULL);
        if (s->fd_cmn_cyc >= 0) {
            ioctl(s->fd_cmn_cyc, PERF_EVENT_IOC_RESET, 0);
            ioctl(s->fd_cmn_cyc, PERF_EVENT_IOC_ENABLE, 0);
        }
    }
    if (caps->dsu_sysfs_present && caps->dsu_type >= 0 && caps->dsu_bus_cfg != 0) {
        s->fd_dsu = tripi_pmu_open_syswide((uint32_t)caps->dsu_type, caps->dsu_bus_cfg);
        if (s->fd_dsu >= 0) {
            ioctl(s->fd_dsu, PERF_EVENT_IOC_RESET, 0);
            ioctl(s->fd_dsu, PERF_EVENT_IOC_ENABLE, 0);
            s->dsu_active = true;
        } else if (!last_err) {
            last_err = errno;
        }
    }
    if (s->cmn_active || s->dsu_active) {
        snprintf(s->scope, sizeof(s->scope), "open(cmn=%d,dsu=%d)", s->cmn_active ? 1 : 0, s->dsu_active ? 1 : 0);
    } else {
        snprintf(s->scope, sizeof(s->scope), "unavailable(paranoid=%d,errno=%d)", caps->paranoid, last_err);
    }
}

static inline void tripi_pmu_stop(TriPiPmuSession *s) {
    if (!s) return;
    if (s->fd_cmn >= 0) {
        ioctl(s->fd_cmn, PERF_EVENT_IOC_DISABLE, 0);
        uint64_t v = 0;
        if (read(s->fd_cmn, &v, sizeof(v)) == (ssize_t)sizeof(v)) s->cmn_hnf_mc_reqs = v;
        close(s->fd_cmn);
        s->fd_cmn = -1;
    }
    if (s->fd_cmn_cyc >= 0) {
        ioctl(s->fd_cmn_cyc, PERF_EVENT_IOC_DISABLE, 0);
        uint64_t v = 0;
        if (read(s->fd_cmn_cyc, &v, sizeof(v)) == (ssize_t)sizeof(v)) s->cmn_dtc_cycles = v;
        close(s->fd_cmn_cyc);
        s->fd_cmn_cyc = -1;
    }
    if (s->fd_dsu >= 0) {
        ioctl(s->fd_dsu, PERF_EVENT_IOC_DISABLE, 0);
        uint64_t v = 0;
        if (read(s->fd_dsu, &v, sizeof(v)) == (ssize_t)sizeof(v)) s->dsu_bus_access = v;
        close(s->fd_dsu);
        s->fd_dsu = -1;
    }
    s->cmn_counting = (s->cmn_active && (s->cmn_dtc_cycles > 0 || s->cmn_hnf_mc_reqs > 0));
    if (s->cmn_counting && s->dsu_active) {
        snprintf(s->scope, sizeof(s->scope), "system-wide(arm_cmn_0:hnf_mc_reqs)+cpu-cluster(arm_dsu_0:bus_access,32B/beat)");
    } else if (s->dsu_active) {
        snprintf(s->scope, sizeof(s->scope), "cpu-cluster-only(arm_dsu_0:bus_access,32B/beat);cmn_zero");
    } else if (s->cmn_counting) {
        snprintf(s->scope, sizeof(s->scope), "system-wide(arm_cmn_0:hnf_mc_reqs)");
    }
}

#endif /* TRIPI_PMU_H */
