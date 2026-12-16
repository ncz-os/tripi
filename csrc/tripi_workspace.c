// TriPi v4 Explicit Execution Workspace (Per-Lane Activation & Scratch Ownership).
#define _GNU_SOURCE
#include "tripi_v4_internal.h"
#include "tripi_quant.inc"

#include <stdlib.h>
#include <string.h>

static void *ws_alloc(TriPiRuntime *rt, uint64_t *acct, size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~63u;
    void *p = tripi_v4_alloc(rt, sz);
    if (p) *acct += sz;
    return p;
}

int tripi_workspace_create(TriPiModel *model, uint32_t max_tokens, TriPiWorkspace **out) {
    if (!model || !out || max_tokens == 0 || max_tokens > 2048) return TRIPI_EINVAL;
    *out = NULL;

    TriPiRuntime *rt = model->rt;
    TriPiWorkspace *ws = (TriPiWorkspace *)calloc(1, sizeof(TriPiWorkspace));
    if (!ws) return TRIPI_ENOMEM;
    ws->rt = rt;
    ws->model = model;
    ws->max_tokens = max_tokens;

    const uint32_t H = model->spec.hidden;
    const uint32_t NH = model->max_heads;
    const uint32_t NKV = model->max_kv_heads;
    const uint32_t HD = model->max_head_dim;
    const uint32_t FF = model->max_ff > 0 ? model->max_ff : H;
    const uint32_t NE = model->max_experts > 0 ? model->max_experts : 1;
    const uint32_t TOPK = model->max_topk > 0 ? model->max_topk : 1;
    const uint32_t q_dim = NH * HD;
    const uint32_t kv_dim = NKV * HD;
    const uint32_t gdn_c = (model->spec.gdn_nv > 0)
        ? (2u * model->spec.gdn_nk * model->spec.gdn_dk + model->spec.gdn_nv * model->spec.gdn_dv)
        : 0u;
    const uint32_t gdn_z = (model->spec.gdn_nv > 0) ? (model->spec.gdn_nv * model->spec.gdn_dv) : 0u;

    uint32_t max_k = H;
    if (FF > max_k) max_k = FF;
    if (q_dim > max_k) max_k = q_dim;
    if (gdn_z > max_k) max_k = gdn_z;
    if (max_k < 256u) max_k = 256u;
    ws->max_k = ((max_k + 255u) / 256u) * 256u;

    uint64_t acct = 0;
    ws->x_buf    = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * H * sizeof(float));
    ws->h_buf    = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * H * sizeof(float));
    ws->q_buf    = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * q_dim * sizeof(float));
    ws->qg_buf   = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * 2u * q_dim * sizeof(float));
    ws->k_buf    = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * kv_dim * sizeof(float));
    ws->v_buf    = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * kv_dim * sizeof(float));
    ws->attn_buf = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * q_dim * sizeof(float));
    ws->o_buf    = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * H * sizeof(float));
    ws->gate_buf = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * FF * sizeof(float));
    ws->up_buf   = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * FF * sizeof(float));
    ws->moe_out  = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * H * sizeof(float));
    ws->router_in     = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * H * sizeof(float));
    ws->router_logits = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * NE * sizeof(float));
    const size_t max_slots = (size_t)max_tokens * TOPK;
    ws->sm_slot_out   = (float *)ws_alloc(rt, &acct, max_slots * H * sizeof(float));
    ws->conv_in       = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * 3u * H * sizeof(float));
    ws->conv_mid      = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * H * sizeof(float));
    ws->q8k_buf       = ws_alloc(rt, &acct, (size_t)max_tokens * (ws->max_k / 256u) * sizeof(TriPiQ8KBlock));
    ws->q80_buf       = ws_alloc(rt, &acct, (size_t)max_tokens * (ws->max_k / 32u)  * sizeof(TriPiQ80Block));

    if (gdn_c > 0) {
        const uint32_t z_sz = (gdn_z > q_dim) ? gdn_z : q_dim;
        ws->gdn_qkv   = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * gdn_c * sizeof(float));
        ws->gdn_z     = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * z_sz * sizeof(float));
        ws->gdn_alpha = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * model->spec.gdn_nv * sizeof(float));
        ws->gdn_beta  = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * model->spec.gdn_nv * sizeof(float));
        ws->gdn_out   = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * gdn_z * sizeof(float));
    } else {
        ws->gdn_z = (float *)ws_alloc(rt, &acct, (size_t)max_tokens * q_dim * sizeof(float));
    }

    ws->allocated_bytes = acct;
    if (!ws->x_buf || !ws->h_buf || !ws->q_buf || !ws->qg_buf || !ws->k_buf || !ws->v_buf ||
        !ws->attn_buf || !ws->o_buf || !ws->gate_buf || !ws->up_buf || !ws->moe_out ||
        !ws->router_in || !ws->router_logits || !ws->sm_slot_out || !ws->conv_in ||
        !ws->conv_mid || !ws->q8k_buf || !ws->q80_buf || !ws->gdn_z ||
        (gdn_c > 0 && (!ws->gdn_qkv || !ws->gdn_alpha || !ws->gdn_beta || !ws->gdn_out))) {
        tripi_workspace_destroy(ws);
        return TRIPI_ENOMEM;
    }

    atomic_fetch_add_explicit(&rt->live_workspaces, 1, memory_order_acq_rel);
    *out = ws;
    return TRIPI_OK;
}

void tripi_workspace_destroy(TriPiWorkspace *ws) {
    if (!ws) return;
    TriPiRuntime *rt = ws->rt;
    uint64_t acct = ws->allocated_bytes;
    free(ws->x_buf);
    free(ws->h_buf);
    free(ws->q_buf);
    free(ws->qg_buf);
    free(ws->k_buf);
    free(ws->v_buf);
    free(ws->attn_buf);
    free(ws->o_buf);
    free(ws->gate_buf);
    free(ws->up_buf);
    free(ws->moe_out);
    free(ws->router_in);
    free(ws->router_logits);
    free(ws->sm_slot_out);
    free(ws->conv_in);
    free(ws->conv_mid);
    free(ws->gdn_qkv);
    free(ws->gdn_z);
    free(ws->gdn_alpha);
    free(ws->gdn_beta);
    free(ws->gdn_out);
    free(ws->q8k_buf);
    free(ws->q80_buf);
    if (rt) {
        if (acct > 0) atomic_fetch_sub_explicit(&rt->ram_used_bytes, acct, memory_order_acq_rel);
        uint32_t prev = atomic_load_explicit(&rt->live_workspaces, memory_order_acquire);
        if (prev > 0) atomic_fetch_sub_explicit(&rt->live_workspaces, 1, memory_order_acq_rel);
    }
    free(ws);
}
