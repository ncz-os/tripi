#define _GNU_SOURCE
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Microbenchmark: 35 layers of Gemma 4 E2B FP16-KV causal GQA attention (28 local HD=256 + 7 global HD=512,
// NH=8, NKV=1, M=8, T=200) on 7x boosted Cortex-A720 NEON FP16+FP32 to compare against NPU gattn_part_f16 (9.2 ms).
static inline double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define NT 7
#define M_ROWS 8
#define NH 8
#define T_LEN 200

static const int CPUS[NT] = {9, 10, 11, 5, 6, 7, 8};
static __fp16 *K_loc[12], *V_loc[12], *K_glo[3], *V_glo[3];
static float *Q_loc, *O_loc, *Q_glo, *O_glo;
static volatile int bar_cnt = 0, bar_sense = 0;

static inline void barrier(int *ls) {
    int s = !(*ls); *ls = s;
    if (__atomic_add_fetch(&bar_cnt, 1, __ATOMIC_ACQ_REL) == NT) {
        __atomic_store_n(&bar_cnt, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&bar_sense, s, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&bar_sense, __ATOMIC_ACQUIRE) != s) {}
    }
}

static void run_layer(int tid, const float *Q, const __fp16 *Kc, const __fp16 *Vc, float *O, int HD) {
    // 64 (m, h) units across 7 cores
    for (int u = tid; u < M_ROWS * NH; u += NT) {
        int m = u / NH, h = u % NH;
        const float *qh = Q + (m * NH + h) * HD;
        float *oh = O + (m * NH + h) * HD;
        memset(oh, 0, HD * 4);
        float mx = -1e30f, sm = 0.0f;
        int T = T_LEN - (M_ROWS - 1) + m;
        for (int t = 0; t < T; t++) {
            const __fp16 *kt = Kc + t * HD;
            float32x4_t d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0);
            for (int e = 0; e < HD; e += 8) {
                float16x8_t kh = vld1q_f16(kt + e);
                d0 = vfmaq_f32(d0, vld1q_f32(qh + e + 0), vcvt_f32_f16(vget_low_f16(kh)));
                d1 = vfmaq_f32(d1, vld1q_f32(qh + e + 4), vcvt_f32_f16(vget_high_f16(kh)));
            }
            float sc = vaddvq_f32(vaddq_f32(d0, d1));
            float alpha, wv;
            if (sc > mx) {
                alpha = (sm > 0.0f) ? expf(mx - sc) : 0.0f;
                mx = sc; sm = sm * alpha + 1.0f; wv = 1.0f;
            } else {
                alpha = 1.0f; wv = expf(sc - mx); sm += wv;
            }
            const __fp16 *vt = Vc + t * HD;
            float32x4_t vw = vdupq_n_f32(wv);
            if (alpha == 1.0f) {
                for (int e = 0; e < HD; e += 8) {
                    float16x8_t vh = vld1q_f16(vt + e);
                    vst1q_f32(oh + e + 0, vfmaq_f32(vld1q_f32(oh + e + 0), vcvt_f32_f16(vget_low_f16(vh)), vw));
                    vst1q_f32(oh + e + 4, vfmaq_f32(vld1q_f32(oh + e + 4), vcvt_f32_f16(vget_high_f16(vh)), vw));
                }
            } else {
                float32x4_t va = vdupq_n_f32(alpha);
                for (int e = 0; e < HD; e += 8) {
                    float16x8_t vh = vld1q_f16(vt + e);
                    vst1q_f32(oh + e + 0, vfmaq_f32(vmulq_f32(vld1q_f32(oh + e + 0), va), vcvt_f32_f16(vget_low_f16(vh)), vw));
                    vst1q_f32(oh + e + 4, vfmaq_f32(vmulq_f32(vld1q_f32(oh + e + 4), va), vcvt_f32_f16(vget_high_f16(vh)), vw));
                }
            }
        }
        float inv = 1.0f / sm;
        float32x4_t vi = vdupq_n_f32(inv);
        for (int e = 0; e < HD; e += 4) vst1q_f32(oh + e, vmulq_f32(vld1q_f32(oh + e), vi));
    }
}

static double res_ms = 0.0;
static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(CPUS[tid], &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    int ls = 0;
    for (int rep = 0; rep < 6; rep++) {
        barrier(&ls);
        double t0 = now_s();
        for (int l = 0; l < 35; l++) {
            int is_glo = (l % 5 == 4);
            if (!is_glo) {
                int src = (l < 15) ? (l - l/5) : 11;
                run_layer(tid, Q_loc, K_loc[src], V_loc[src], O_loc, 256);
            } else {
                int src = (l < 15) ? (l / 5) : 2;
                run_layer(tid, Q_glo, K_glo[src], V_glo[src], O_glo, 512);
            }
            barrier(&ls);
        }
        if (tid == 0 && rep == 5) res_ms = (now_s() - t0) * 1e3;
    }
    return NULL;
}

int main(void) {
    for (int i = 0; i < 12; i++) {
        K_loc[i] = aligned_alloc(64, T_LEN * 256 * 2); V_loc[i] = aligned_alloc(64, T_LEN * 256 * 2);
        for (int j = 0; j < T_LEN * 256; j++) { K_loc[i][j] = (__fp16)0.05f; V_loc[i][j] = (__fp16)0.05f; }
    }
    for (int i = 0; i < 3; i++) {
        K_glo[i] = aligned_alloc(64, T_LEN * 512 * 2); V_glo[i] = aligned_alloc(64, T_LEN * 512 * 2);
        for (int j = 0; j < T_LEN * 512; j++) { K_glo[i][j] = (__fp16)0.05f; V_glo[i][j] = (__fp16)0.05f; }
    }
    Q_loc = aligned_alloc(64, M_ROWS * NH * 256 * 4); O_loc = aligned_alloc(64, M_ROWS * NH * 256 * 4);
    Q_glo = aligned_alloc(64, M_ROWS * NH * 512 * 4); O_glo = aligned_alloc(64, M_ROWS * NH * 512 * 4);
    for (int j = 0; j < M_ROWS * NH * 256; j++) Q_loc[j] = 0.1f;
    for (int j = 0; j < M_ROWS * NH * 512; j++) Q_glo[j] = 0.1f;
    pthread_t th[NT];
    for (int i = 0; i < NT; i++) pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i);
    for (int i = 0; i < NT; i++) pthread_join(th[i], NULL);
    printf("CPU 7xA720 NEON 35-layer FP16-KV attention (M=8, T=200): %.3f ms (excl. NPU<->CPU sync/transfer)\n", res_ms);
    return 0;
}
