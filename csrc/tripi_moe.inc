// TriPi v4 Composable MoE Router + Deterministic Per-Assignment Expert Execution
#ifndef TRIPI_MOE_INC
#define TRIPI_MOE_INC

#include "tripi_v4_internal.h"
#include "tripi_quant.inc"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float v4_dot_f32_f32(const float *a, const float *b, int K) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),     vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < K; i++) acc += a[i] * b[i];
    return acc;
}

static inline float v4_dot_quant_row(
    const uint8_t *w_row, int fmt, int K,
    const float *x_f32, const TriPiQ8KBlock *x_q8k, const TriPiQ80Block *x_q80
) {
    if (fmt == TRIPI_GGML_F32) {
        return v4_dot_f32_f32((const float *)w_row, x_f32, K);
    }
    if (fmt == TRIPI_GGML_F16) {
        const __fp16 *wh = (const __fp16 *)w_row;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 8 <= K; i += 8) {
            float16x8_t h8 = vld1q_f16(wh + i);
            a0 = vfmaq_f32(a0, vld1q_f32(x_f32 + i),     vcvt_f32_f16(vget_low_f16(h8)));
            a1 = vfmaq_f32(a1, vld1q_f32(x_f32 + i + 4), vcvt_f32_f16(vget_high_f16(h8)));
        }
        float s = vaddvq_f32(vaddq_f32(a0, a1));
        for (; i < K; i++) s += (float)wh[i] * x_f32[i];
        return s;
    }
    if (fmt == TRIPI_GGML_BF16) {
        return tripi_dot_bf16_f32_1row((const uint16_t *)w_row, x_f32, K);
    }
    if (fmt == TRIPI_GGML_MXFP4) {
        return tripi_dot_mxfp4_f32_1row(w_row, x_f32, K);
    }
    if (fmt == TRIPI_GGML_Q8_0) {
        return tripi_dot_q8_0_1row(w_row, x_q80, K / 32);
    }
    if (fmt == TRIPI_GGML_IQ4_NL) {
        return tripi_dot_iq4nl_1row(w_row, x_q80, K / 32);
    }
    if (fmt == TRIPI_GGML_Q4_0)    return tripi_dot_q4_0_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_Q4_K)    return tripi_dot_q4k_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_Q5_K)    return tripi_dot_q5k_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_Q6_K)    return tripi_dot_q6k_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_Q3_K)    return tripi_dot_q3k_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_IQ2_XXS) return tripi_dot_iq2xxs_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_IQ2_XS)  return tripi_dot_iq2xs_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_IQ2_S)   return tripi_dot_iq2s_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_IQ3_XXS) return tripi_dot_iq3xxs_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_IQ3_S)   return tripi_dot_iq3s_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_IQ4_XS)  return tripi_dot_iq4xs_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_IQ1_M)   return tripi_dot_iq1m_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_Q2_0)    return tripi_dot_q2_0_q8k_1row(w_row, x_q8k, K / 256);
    if (fmt == TRIPI_GGML_PQ2_0)   return tripi_dot_pq2_0_q8k_1row(w_row, x_q8k, K / 256);
    // Fallback via tripi_dequant_row for any remaining/newly added format (including MXFP4!)
    float tmp[TRIPI_V4_MAX_K];
    if (K <= TRIPI_V4_MAX_K) {
        tripi_dequant_row(w_row, fmt, K, tmp);
        return v4_dot_f32_f32(tmp, x_f32, K);
    }
    return 0.0f;
}

static inline void v4_prepare_row_quants(
    const float *x_f32, int K, int fmt,
    TriPiQ8KBlock *q8k_dst, TriPiQ80Block *q80_dst
) {
    if (fmt == TRIPI_GGML_Q8_0 || fmt == TRIPI_GGML_IQ4_NL) {
        tripi_quant_row_q8_0(x_f32, K, q80_dst);
    } else if (fmt != TRIPI_GGML_F32 && fmt != TRIPI_GGML_F16 && fmt != TRIPI_GGML_BF16 && fmt != TRIPI_GGML_MXFP4) {
        tripi_quant_row_q8_k(x_f32, K, q8k_dst);
    }
}

typedef struct {
    const TriPiRuntime  *rt;
    const uint8_t       *w;
    int                  fmt, N, K, M, y_stride;
    size_t               rb;
    const float         *x_f32;
    const TriPiQ8KBlock *x_q8k;
    const TriPiQ80Block *x_q80;
    uint32_t             q8k_stride;
    uint32_t             q80_stride;
    float               *y;
} V4LinCtx;

static void v4_linear_task(int tid, int nt, void *p) {
    const V4LinCtx *c = (const V4LinCtx *)p;
    int r0, r1;
    tripi_v4_split_range(c->rt, tid, c->N, 1, &r0, &r1);
    (void)nt;
    for (int m = 0; m < c->M; m++) {
        const float *xm = c->x_f32 + (size_t)m * c->K;
        const TriPiQ8KBlock *q8k = c->x_q8k + (size_t)m * c->q8k_stride;
        const TriPiQ80Block *q80 = c->x_q80 + (size_t)m * c->q80_stride;
        float *ym = c->y + (size_t)m * c->y_stride;
        for (int r = r0; r < r1; r++) {
            ym[r] = v4_dot_quant_row(c->w + (size_t)r * c->rb, c->fmt, c->K, xm, q8k, q80);
        }
    }
}

static void v4_linear_batch(
    TriPiRuntime *rt, TriPiWorkspace *ws,
    const uint8_t *w, int fmt, int N, int K, int M,
    const float *x, float *y, int y_stride
) {
    if (!w || N <= 0 || K <= 0 || M <= 0) return;
    const uint32_t q8k_stride = ws->max_k / 256u;
    const uint32_t q80_stride = ws->max_k / 32u;
    TriPiQ8KBlock *q8k_all = (TriPiQ8KBlock *)ws->q8k_buf;
    TriPiQ80Block *q80_all = (TriPiQ80Block *)ws->q80_buf;
    for (int m = 0; m < M; m++) {
        v4_prepare_row_quants(
            x + (size_t)m * K, K, fmt,
            q8k_all + (size_t)m * q8k_stride,
            q80_all + (size_t)m * q80_stride
        );
    }
    V4LinCtx lc = {
        rt, w, fmt, N, K, M, y_stride, tripi_ggml_row_bytes(fmt, K),
        x, q8k_all, q80_all, q8k_stride, q80_stride, y
    };
    if (rt && rt->nt > 1 && N >= 32) tripi_v4_parallel(rt, v4_linear_task, &lc);
    else v4_linear_task(0, 1, &lc);
}

static inline float v4_apply_act(float g, uint32_t act_kind) {
    if (act_kind == TRIPI_ACT_RELU) return g > 0.0f ? g : 0.0f;
    if (act_kind == TRIPI_ACT_GELU) {
        const float k = 0.7978845608028654f; // sqrt(2/pi)
        return 0.5f * g * (1.0f + tanhf(k * (g + 0.044715f * g * g * g)));
    }
    return g / (1.0f + expf(-g));
}

static void v4_moe_route_tokens(
    const TriPiLayerDesc *L, const float *r_in, int n_tok,
    int32_t *top_ids, float *top_wts
) {
    const TriPiFfnWeights *fw = L->ffn_weights;
    const int H = (int)L->hidden, NE = (int)L->experts, TOPK = (int)L->topk;
    const int use_sigmoid = (L->flags & TRIPI_LAYER_FLAG_ROUTER_SIGMOID) != 0;
    const int norm_topk   = (L->flags & TRIPI_LAYER_FLAG_NORM_TOPK_PROB) != 0;
    float scores[TRIPI_V4_MAX_EXPERTS];
    float sel_scores[TRIPI_V4_MAX_EXPERTS];

    for (int t = 0; t < n_tok; t++) {
        const float *xt = r_in + (size_t)t * H;
        float mx = -1e30f;
        for (int e = 0; e < NE; e++) {
            float v = v4_dot_f32_f32(fw->router_w + (size_t)e * H, xt, H);
            scores[e] = v;
            if (v > mx) mx = v;
        }
        if (use_sigmoid) {
            for (int e = 0; e < NE; e++) {
                float p = 1.0f / (1.0f + expf(-scores[e]));
                scores[e] = p;
                sel_scores[e] = fw->router_bias ? (p + fw->router_bias[e]) : p;
            }
        } else {
            float sm = 0.0f;
            for (int e = 0; e < NE; e++) { scores[e] = expf(scores[e] - mx); sm += scores[e]; }
            float inv = 1.0f / sm;
            for (int e = 0; e < NE; e++) {
                scores[e] *= inv;
                sel_scores[e] = fw->router_bias ? (scores[e] + fw->router_bias[e]) : scores[e];
            }
        }
        int32_t *ti = top_ids + (size_t)t * TOPK;
        float   *tw = top_wts + (size_t)t * TOPK;
        float    ts[TRIPI_V4_MAX_TOPK];
        for (int k = 0; k < TOPK; k++) { ti[k] = -1; tw[k] = 0.0f; ts[k] = -1e30f; }
        for (int e = 0; e < NE; e++) {
            float sv = sel_scores[e];
            if (sv > ts[TOPK - 1]) {
                int p = TOPK - 1;
                while (p > 0 && sv > ts[p - 1]) {
                    ts[p] = ts[p - 1]; ti[p] = ti[p - 1]; tw[p] = tw[p - 1];
                    p--;
                }
                ts[p] = sv; ti[p] = e; tw[p] = scores[e];
            }
        }
        if (norm_topk) {
            float ws = 0.0f;
            for (int k = 0; k < TOPK; k++) ws += tw[k];
            if (ws > 0.0f) {
                float inv = 1.0f / ws;
                for (int k = 0; k < TOPK; k++) tw[k] *= inv;
            }
        }
    }
}

typedef struct {
    const TriPiLayerDesc *L;
    const float          *h_in;
    const int32_t        *top_ids;
    const float          *top_wts;
    int                   n_tok;
    float                *slot_out; // [n_tok * TOPK, H] strictly disjoint per assignment!
    _Atomic int           next_assign;
} V4MoeAssignCtx;

static void v4_moe_assign_task(int tid, int nt, void *p) {
    V4MoeAssignCtx *c = (V4MoeAssignCtx *)p;
    const TriPiLayerDesc *L = c->L;
    const TriPiFfnWeights *fw = L->ffn_weights;
    const int H = (int)L->hidden, FF = (int)L->ff_dim, TOPK = (int)L->topk;
    const int total = c->n_tok * TOPK;
    const size_t rb_g = tripi_ggml_row_bytes(fw->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(fw->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(fw->tdown, FF);
    (void)tid; (void)nt;

    float *mid = (float *)malloc((size_t)FF * sizeof(float));
    TriPiQ8KBlock *xq8k = (TriPiQ8KBlock *)malloc((size_t)((H > FF ? H : FF) / 256 + 1) * sizeof(TriPiQ8KBlock));
    TriPiQ80Block *xq80 = (TriPiQ80Block *)malloc((size_t)((H > FF ? H : FF) / 32  + 1) * sizeof(TriPiQ80Block));
    if (!mid || !xq8k || !xq80) {
        free(mid); free(xq8k); free(xq80);
        return;
    }

    while (1) {
        int a = atomic_fetch_add_explicit(&c->next_assign, 1, memory_order_relaxed);
        if (a >= total) break;
        const int t = a / TOPK;
        const int e = c->top_ids[a];
        const float wt = c->top_wts[a];
        float *dst = c->slot_out + (size_t)a * H;
        if (e < 0 || e >= (int)L->experts) {
            memset(dst, 0, (size_t)H * sizeof(float));
            continue;
        }
        const float *xt = c->h_in + (size_t)t * H;
        v4_prepare_row_quants(xt, H, fw->tgate, xq8k, xq80);
        if (fw->tup != fw->tgate) v4_prepare_row_quants(xt, H, fw->tup, xq8k, xq80);

        const uint8_t *wg = fw->wgate + (size_t)e * fw->gate_stride;
        const uint8_t *wu = fw->wup   + (size_t)e * fw->up_stride;
        const uint8_t *wd = fw->wdown + (size_t)e * fw->down_stride;
        for (int r = 0; r < FF; r++) {
            float g = v4_dot_quant_row(wg + (size_t)r * rb_g, fw->tgate, H, xt, xq8k, xq80);
            float u = v4_dot_quant_row(wu + (size_t)r * rb_u, fw->tup,   H, xt, xq8k, xq80);
            mid[r] = v4_apply_act(g, L->activation) * u;
        }
        v4_prepare_row_quants(mid, FF, fw->tdown, xq8k, xq80);
        for (int r = 0; r < H; r++) {
            dst[r] = wt * v4_dot_quant_row(wd + (size_t)r * rb_d, fw->tdown, FF, mid, xq8k, xq80);
        }
    }
    free(mid); free(xq8k); free(xq80);
}

static void v4_run_ffn_block(
    TriPiRuntime *rt, TriPiWorkspace *ws, const TriPiLayerDesc *L,
    int n_tok, const float *h_in, const float *router_in, float *out_y
) {
    const TriPiFfnWeights *fw = L->ffn_weights;
    const int H = (int)L->hidden;
    if (L->ffn == TRIPI_FFN_DENSE) {
        const int FF = (int)L->ff_dim;
        v4_linear_batch(rt, ws, fw->wgate, fw->tgate, FF, H, n_tok, h_in, ws->gate_buf, FF);
        v4_linear_batch(rt, ws, fw->wup,   fw->tup,   FF, H, n_tok, h_in, ws->up_buf,   FF);
        const int tot = n_tok * FF;
        for (int i = 0; i < tot; i++) {
            ws->gate_buf[i] = v4_apply_act(ws->gate_buf[i], L->activation) * ws->up_buf[i];
        }
        v4_linear_batch(rt, ws, fw->wdown, fw->tdown, H, FF, n_tok, ws->gate_buf, out_y, H);
        return;
    }

    const int TOPK = (int)L->topk;
    int32_t *top_ids = (int32_t *)malloc((size_t)n_tok * TOPK * sizeof(int32_t));
    float   *top_wts = (float   *)malloc((size_t)n_tok * TOPK * sizeof(float));
    v4_moe_route_tokens(L, router_in, n_tok, top_ids, top_wts);

    // Deterministic per-assignment slot write + strict rank-order reduction!
    V4MoeAssignCtx ac = { L, h_in, top_ids, top_wts, n_tok, ws->sm_slot_out, 0 };
    atomic_store(&ac.next_assign, 0);
    if (rt && rt->nt > 1) tripi_v4_parallel(rt, v4_moe_assign_task, &ac);
    else v4_moe_assign_task(0, 1, &ac);

    memset(out_y, 0, (size_t)n_tok * H * sizeof(float));
    for (int t = 0; t < n_tok; t++) {
        float *dst = out_y + (size_t)t * H;
        for (int k = 0; k < TOPK; k++) {
            const float *src = ws->sm_slot_out + (size_t)(t * TOPK + k) * H;
            for (int h = 0; h < H; h++) dst[h] += src[h];
        }
    }

    if (L->ffn == TRIPI_FFN_MOE_SHARED && fw->shexp_ff > 0 && fw->wshexp_gate) {
        const int sff = (int)fw->shexp_ff;
        v4_linear_batch(rt, ws, fw->wshexp_gate, fw->tshexp_gate, sff, H, n_tok, h_in, ws->gate_buf, sff);
        v4_linear_batch(rt, ws, fw->wshexp_up,   fw->tshexp_up,   sff, H, n_tok, h_in, ws->up_buf,   sff);
        for (int i = 0; i < n_tok * sff; i++) {
            ws->gate_buf[i] = v4_apply_act(ws->gate_buf[i], L->activation) * ws->up_buf[i];
        }
        v4_linear_batch(rt, ws, fw->wshexp_down, fw->tshexp_down, H, sff, n_tok, ws->gate_buf, ws->o_buf, H);
        for (int t = 0; t < n_tok; t++) {
            float sg = 1.0f;
            if (fw->shexp_gate_inp) {
                float d = v4_dot_f32_f32(h_in + (size_t)t * H, fw->shexp_gate_inp, H);
                sg = 1.0f / (1.0f + expf(-d));
            }
            float *dst = out_y + (size_t)t * H;
            const float *src = ws->o_buf + (size_t)t * H;
            for (int h = 0; h < H; h++) dst[h] += sg * src[h];
        }
    }
    free(top_ids);
    free(top_wts);
}

#endif // TRIPI_MOE_INC
