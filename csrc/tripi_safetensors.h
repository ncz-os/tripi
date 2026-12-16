/*
 * tripi_safetensors.h - Strict Zero-Copy Safetensors Reader (Pure GNU C11).
 *
 * Security & correctness invariants:
 *   - Exact 64-bit unsigned integer JSON offset parsing (never strtod/double)
 *   - Bounded header size (<= 64 MiB)
 *   - Checked shape product overflow and exact byte-length verification
 *   - Duplicate tensor-name rejection and file-bounds validation
 *   - Supports both single .safetensors files and multi-shard HuggingFace directories
 */
#ifndef TRIPI_SAFETENSORS_H
#define TRIPI_SAFETENSORS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_ST_UNKNOWN = 0,
    TRIPI_ST_F32     = 1,
    TRIPI_ST_F16     = 2,
    TRIPI_ST_BF16    = 3,
    TRIPI_ST_I32     = 4,
    TRIPI_ST_I64     = 5,
    TRIPI_ST_I8      = 6,
    TRIPI_ST_U8      = 7,
    TRIPI_ST_BOOL    = 8,
} TriPiStDtype;

typedef struct {
    char          *name;
    TriPiStDtype   dtype;
    int32_t        ndims;
    uint64_t       dims[8];
    uint64_t       n_elems;
    uint64_t       nbytes;
    const uint8_t *ptr;       /* Zero-copy pointer into mmap */
} TriPiStTensor;

typedef struct TriPiSafetensors TriPiSafetensors;

/* Open a single .safetensors file or a directory containing model.safetensors / shards. */
TriPiSafetensors *tripi_st_open(const char *path, char *err_buf, size_t err_cap);
void              tripi_st_close(TriPiSafetensors *st);

uint64_t             tripi_st_num_tensors(const TriPiSafetensors *st);
const TriPiStTensor *tripi_st_tensor_at(const TriPiSafetensors *st, uint64_t idx);
const TriPiStTensor *tripi_st_find(const TriPiSafetensors *st, const char *name);
const TriPiStTensor *tripi_st_find_fmt(const TriPiSafetensors *st, const char *fmt, ...);

/* Convert any BF16 / F16 / F32 tensor into newly allocated 64B-aligned float array. */
float *tripi_st_alloc_f32(const TriPiStTensor *t);

/* Convert any BF16 / F16 / F32 2D [N, K] tensor into newly allocated Q8_0 (int8 [N,K] + fp16 scales [N,K/32]). */
int tripi_st_quant_q8_0(const TriPiStTensor *t, int8_t **out_wq, uint16_t **out_ws);

/* Parse a standalone buffer (for unit/fuzz testing without filesystem I/O). */
TriPiSafetensors *tripi_st_open_buffer(const uint8_t *buf, size_t size, char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SAFETENSORS_H */
