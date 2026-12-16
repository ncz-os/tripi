/*
 * tripi_pack_cache.h - Persistent Fingerprint-Validated CPU & GPU-Head Weight Pack Cache.
 *
 * Stores prepacked ARMv9.2 / Mali weight buffers (Q3K_FAST, Q4_g32, Q8_i8mm4, GPU head Q8)
 * in a 64-byte aligned zero-copy mmap container keyed by the multi-shard GGUF SHA-256
 * model fingerprint and pack ABI version.
 */
#ifndef TRIPI_PACK_CACHE_H
#define TRIPI_PACK_CACHE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_PACK_CACHE_MAGIC "TPACK001"
#define TRIPI_PACK_CACHE_VER   1u

typedef struct {
    uint64_t key_hash;
    int32_t  out_fmt;
    int32_t  reserved;
    uint64_t data_bytes;
} TriPiPackItemDesc;

typedef struct TriPiPackCache TriPiPackCache;

/* Deterministic 64-bit hash helper for pack item descriptors. */
uint64_t tripi_pack_item_hash(int idx, int gtype, int N, int K, int ne, int out_fmt);

/* Attempt to open and validate an existing pack cache via zero-copy mmap.
 * Returns NULL on cache miss, disabled cache (TRIPI_PACK_CACHE_DIR=0/off), or any mismatch. */
TriPiPackCache *tripi_pack_cache_open(
    const char *model_fp,
    const char *pack_kind,
    const TriPiPackItemDesc *expected,
    uint32_t n_items
);

/* Direct zero-copy pointer into mmap for item i (valid until tripi_pack_cache_close). */
const uint8_t *tripi_pack_cache_ptr(const TriPiPackCache *pc, uint32_t idx);

/* Total mapped bytes of cache file. */
uint64_t tripi_pack_cache_bytes(const TriPiPackCache *pc);

/* Wall time spent inside madvise(MADV_WILLNEED) during open (ms). */
double tripi_pack_cache_madvise_ms(const TriPiPackCache *pc);

/* Unmap and release cache handle. */
void tripi_pack_cache_close(TriPiPackCache *pc);

/* Atomically publish a newly packed cache file (.tmp.<pid> + rename).
 * Returns 0 on success, -1 on write error (non-fatal to inference). */
int tripi_pack_cache_save(
    const char *model_fp,
    const char *pack_kind,
    const TriPiPackItemDesc *items,
    const uint8_t *const *ptrs,
    uint32_t n_items
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PACK_CACHE_H */
