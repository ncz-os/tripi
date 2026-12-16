/*
 * tripi_v3_asm.h - Pure-C Zhouyi V3 Compiler, VLIW Assembler, ELF32 Lifter & TCB Bundle Builder.
 *
 * Drives the installed Arm China AIPU compiler library (libaiputoolchain.so: btaipucc, btaipuas)
 * directly in-process from C11, lifts ELF32 .text + cp-relative constant pools, emits fixed-geometry
 * Zhouyi V3 TEC GEMM VLIW kernels (tern / q4t / q8 / q4m), and serializes validated fused 128-byte
 * TCB chains with exact relocation tables for TNPU0002 (Dense-27B) and TNPU0003 (Gemma-4).
 */
#ifndef TRIPI_V3_ASM_H
#define TRIPI_V3_ASM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_npu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Zhouyi V3 AIPU memory types (enum aipu_mm_data_type) */
enum {
    TRIPI_V3_MM_NONE   = 0,
    TRIPI_V3_MM_TEXT   = 1,
    TRIPI_V3_MM_RODATA = 2,
    TRIPI_V3_MM_STACK  = 3,
    TRIPI_V3_MM_STATIC = 4,
    TRIPI_V3_MM_REUSE  = 5,
    TRIPI_V3_MM_TCB    = 6,
};

/* Quantized GEMM kernel formats emitted by tripi_v3_emit_gemm_gs() */
typedef enum {
    TRIPI_V3_GEMM_TERN = 0, /* 2-bit ternary g128 + f16 single-layout scales (ks=32, ns=3) */
    TRIPI_V3_GEMM_Q4T  = 1, /* 4-bit symmetric g128 + f16 single-layout scales (ks=32, ns=3) */
    TRIPI_V3_GEMM_Q8   = 2, /* Q8_0 g32 int8 + f16 scales (ks=8, ns=3) */
    TRIPI_V3_GEMM_Q4M  = 3, /* Q4_K affine g32 + f16 a/b tables (ks=32, ns=3) */
} TriPiV3GemmFmt;

typedef struct {
    uint8_t *text;
    size_t   text_len;
    uint8_t *rodata;
    size_t   rodata_len;
} TriPiV3Image;

/* Dynamic growable string builder */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} TriPiV3Sb;

void tripi_v3_sb_init(TriPiV3Sb *sb, size_t init_cap);
void tripi_v3_sb_free(TriPiV3Sb *sb);
void tripi_v3_sb_puts(TriPiV3Sb *sb, const char *s);
void tripi_v3_sb_printf(TriPiV3Sb *sb, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

/* Load libaiputoolchain.so (btaipucc/btaipuas/btaipuld) from $ZHOUYI_TOOLCHAIN_DIR or vendor path. */
int tripi_v3_toolchain_init(char *err_buf, size_t err_cap);

/* Free an image produced by tripi_v3_compile_cl / tripi_v3_assemble_vliw / tripi_v3_barrier_image. */
void tripi_v3_image_free(TriPiV3Image *img);

/* Compile OpenCL C (__kernel void ...) to relocated Zhouyi V3 .text + constant pool. */
int tripi_v3_compile_cl(const char *cl_src, TriPiV3Image *out_img, char *err_buf, size_t err_cap);

/* Assemble a hand-written VLIW body (wrapped in vector table + FP enable + prologue(nargs) + epilogue). */
int tripi_v3_assemble_vliw(const char *body_asm, int nargs, bool enable_fp,
                           TriPiV3Image *out_img, char *err_buf, size_t err_cap);

/* Build the minimal do-nothing barrier task image (used for chain closing and SYNC_TO_GM preload). */
int tripi_v3_barrier_image(TriPiV3Image *out_img, char *err_buf, size_t err_cap);

/* Self-test verifying our assembler reproduces the exact vendor 11-word task epilogue. */
int tripi_v3_self_test(char *err_buf, size_t err_cap);

/* Zhouyi V3 DMA 6-word descriptor helpers */
int tripi_v3_desc_words(uint32_t out6[6], uint32_t size, uint32_t width,
                        uint32_t ext_stride, uint32_t int_stride);

typedef struct {
    uint32_t size;
    uint32_t width;      /* 0 => best_width(size) */
    uint32_t ext_stride; /* 0 => width */
    uint32_t int_stride; /* 0 => width */
} TriPiV3DescSpec;

/* Pack N descriptor specs into N * 64 bytes (64-byte slot per descriptor). Caller frees *out_buf. */
int tripi_v3_desc_slots(const TriPiV3DescSpec *specs, int n_specs,
                        uint8_t **out_buf, size_t *out_bytes);

/* Pack k_gemm_gs 32-byte-spaced DMA descriptor table (+0 A, +32 B, +64 C drain, +96 scales, +128 B+scales). */
int tripi_v3_gemm_gs_descs(TriPiV3GemmFmt fmt, int ks, int ns, int rows, bool live_cdrain,
                           uint8_t **out_buf, size_t *out_bytes);

/* Emit & assemble Zhouyi V3 k_gemm_gs VLIW image for (fmt, ks, ns, nrb, rows, c_stride). */
int tripi_v3_build_gemm_gs(TriPiV3GemmFmt fmt, int ks, int ns, int nrb, int rows,
                           uint32_t c_stride, bool live_cdrain,
                           TriPiV3Image *out_img, char *err_buf, size_t err_cap);
int tripi_v3_build_gemm_gs_ex(TriPiV3GemmFmt fmt, int ks, int ns, int nrb, int rows,
                              uint32_t c_stride, bool live_cdrain, bool bsel,
                              TriPiV3Image *out_img, char *err_buf, size_t err_cap);

/* Bytes per B K-slice (codes + scale table) for a given format & ns/ks. */
uint32_t tripi_v3_gemm_b_slice_bytes(TriPiV3GemmFmt fmt, int ks, int ns);
uint32_t tripi_v3_gemm_b_group_bytes(TriPiV3GemmFmt fmt, int ks, int ns, int nslices);

/* ============================================================================
 * TCB Chain & Relocatable Bundle Builder (Shared by TNPU0002 & TNPU0003)
 * ============================================================================ */
typedef struct {
    uint8_t  kind;     /* 0 = u32 literal, 1 = buf+addend (ASID0), 2 = slot+addend (ASID0) */
    uint32_t id;       /* literal value, or buffer id, or slot id (0..1) */
    int64_t  addend;
} TriPiV3Arg;

static inline TriPiV3Arg tripi_v3_arg_u32(uint32_t v) {
    TriPiV3Arg a = { 0, v, 0 }; return a;
}
static inline TriPiV3Arg tripi_v3_arg_buf(uint32_t bid, int64_t addend) {
    TriPiV3Arg a = { 1, bid, addend }; return a;
}
static inline TriPiV3Arg tripi_v3_arg_slot(uint32_t sid, int64_t addend) {
    TriPiV3Arg a = { 2, sid, addend }; return a;
}

typedef struct TriPiV3Bundle TriPiV3Bundle;

TriPiV3Bundle *tripi_v3_bundle_create(bool use_gm_text, char *err_buf, size_t err_cap);
void           tripi_v3_bundle_destroy(TriPiV3Bundle *b);

/* Allocate a DMA buffer inside the bundle (optional initial payload bytes copied into bundle). */
int32_t tripi_v3_bundle_add_buf(TriPiV3Bundle *b, uint64_t nbytes, uint32_t data_type,
                                uint32_t bflags, const void *init_data, uint64_t init_len);
int32_t tripi_v3_bundle_add_ext_buf(TriPiV3Bundle *b, uint64_t nbytes, uint32_t data_type,
                                    const char *rel_fname);

/* Register a compiled image (deduplicated by content hash; text placed in GM arena or DDR).
 * Returns an opaque image handle >= 0, or -1 on error. */
int32_t tripi_v3_bundle_add_image(TriPiV3Bundle *b, const TriPiV3Image *img, bool force_ddr);

/* Add a relocation entry directly (for custom runtime/static patching). */
int tripi_v3_bundle_add_reloc(TriPiV3Bundle *b, uint32_t dst_bid, uint32_t dst_off,
                              uint32_t src_kind, uint32_t src_id, int64_t addend);

/* Begin recording a fused single-job TCB chain (all kernels added until graph_end fuse into 1 SCHEDULE_JOB). */
int tripi_v3_bundle_chain_begin(TriPiV3Bundle *b);

/* Append a 12-task OpenCL C kernel (4+4+4 tasks across 3 cores + 1 barrier task) to the active chain.
 * If core_id_arg_idx >= 0, argument `core_id_arg_idx` receives task index 0..ntasks-1.
 * Returns the task arena buffer ID (>= 0) so callers can locate task pp offsets for runtime patches! */
int32_t tripi_v3_bundle_chain_add_cl(
    TriPiV3Bundle *b,
    int32_t img_id,
    int ntasks,
    const TriPiV3Arg *args,
    int n_args,
    int core_id_arg_idx,
    uint32_t *out_pp_first_off,
    uint32_t *out_pp_stride
);

/* Append a k_gemm_gs dispatch (auto-balanced across 12-task launches + barrier) to the active chain. */
int tripi_v3_bundle_chain_add_gemm_gs(
    TriPiV3Bundle *b,
    int32_t img_id,
    int32_t desc_bid,
    TriPiV3GemmFmt fmt,
    int ks, int ns, int nrb, int nslices, int ngroups, int rows,
    TriPiV3Arg arg_a,
    TriPiV3Arg arg_b,
    TriPiV3Arg arg_c
);

/* Append a multi-head bsel k_gemm_gs dispatch (for TNPU0001 MoE routed experts) to the active chain. */
int tripi_v3_bundle_chain_add_gemm_gs_bsel(
    TriPiV3Bundle *b,
    int32_t img_id,
    int32_t desc_bid,
    TriPiV3GemmFmt fmt,
    int ks, int ns, int nrb, int nslices, int ngroups, int rows,
    int heads, uint32_t a_stride, uint32_t c_stride,
    TriPiV3Arg arg_a,
    TriPiV3Arg arg_b,
    TriPiV3Arg arg_c,
    TriPiV3Arg arg_sel
);

/* Finalize the active chain into a TCB buffer and append a TriPiNpuJobDesc. Returns job index or -1. */
int32_t tripi_v3_bundle_chain_end(TriPiV3Bundle *b);

/* Finalize GM text arena preload job (call once after all images/chains are added). */
int tripi_v3_bundle_finalize_gm(TriPiV3Bundle *b);

/* Accessors for serializing bundle sections into TNPU0002 / TNPU0003 files */
int32_t  tripi_v3_bundle_gm_bid(const TriPiV3Bundle *b);
uint32_t tripi_v3_bundle_gm_text_pages(const TriPiV3Bundle *b);
int32_t  tripi_v3_bundle_preload_tcb_bid(const TriPiV3Bundle *b);
uint32_t tripi_v3_bundle_preload_tcb_off(const TriPiV3Bundle *b);
uint32_t tripi_v3_bundle_preload_ntasks(const TriPiV3Bundle *b);

uint32_t               tripi_v3_bundle_n_bufs(const TriPiV3Bundle *b);
uint32_t               tripi_v3_bundle_n_relocs(const TriPiV3Bundle *b);
uint32_t               tripi_v3_bundle_n_jobs(const TriPiV3Bundle *b);
const TriPiNpuBufDesc *tripi_v3_bundle_bufs(const TriPiV3Bundle *b);
const TriPiNpuReloc   *tripi_v3_bundle_relocs(const TriPiV3Bundle *b);
const TriPiNpuJobDesc *tripi_v3_bundle_jobs(const TriPiV3Bundle *b);
const uint8_t         *tripi_v3_bundle_payload(const TriPiV3Bundle *b, uint64_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_V3_ASM_H */
