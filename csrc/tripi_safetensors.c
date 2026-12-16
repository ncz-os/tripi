/*
 * tripi_safetensors.c - Strict Zero-Copy Safetensors Reader (Pure GNU C11).
 */
#define _GNU_SOURCE

#include "tripi_safetensors.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define TRIPI_ST_MAX_HEADER_BYTES (64ULL * 1024ULL * 1024ULL)

typedef struct {
    uint8_t *base;
    size_t   size;
    bool     is_mmap;
} StShard;

struct TriPiSafetensors {
    StShard       *shards;
    int            n_shards;
    TriPiStTensor *tensors;
    uint64_t       n_tensors;
    uint64_t       cap_tensors;
    /* Open-addressing hash table for O(1) lookup + duplicate-key rejection */
    int64_t       *ht;
    uint64_t       ht_mask;
};

static void st_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

static size_t dtype_elem_bytes(TriPiStDtype dt) {
    switch (dt) {
        case TRIPI_ST_F32:  return 4;
        case TRIPI_ST_F16:  return 2;
        case TRIPI_ST_BF16: return 2;
        case TRIPI_ST_I32:  return 4;
        case TRIPI_ST_I64:  return 8;
        case TRIPI_ST_I8:   return 1;
        case TRIPI_ST_U8:   return 1;
        case TRIPI_ST_BOOL: return 1;
        default:            return 0;
    }
}

static TriPiStDtype parse_dtype_str(const char *s, size_t len) {
    if (len == 3 && memcmp(s, "F32", 3) == 0) return TRIPI_ST_F32;
    if (len == 3 && memcmp(s, "F16", 3) == 0) return TRIPI_ST_F16;
    if (len == 4 && memcmp(s, "BF16", 4) == 0) return TRIPI_ST_BF16;
    if (len == 3 && memcmp(s, "I32", 3) == 0) return TRIPI_ST_I32;
    if (len == 3 && memcmp(s, "I64", 3) == 0) return TRIPI_ST_I64;
    if (len == 2 && memcmp(s, "I8", 2) == 0)  return TRIPI_ST_I8;
    if (len == 2 && memcmp(s, "U8", 2) == 0)  return TRIPI_ST_U8;
    if (len == 4 && memcmp(s, "BOOL", 4) == 0) return TRIPI_ST_BOOL;
    return TRIPI_ST_UNKNOWN;
}

static int st_ht_rebuild(TriPiSafetensors *st, uint64_t new_cap) {
    uint64_t cap = 64;
    while (cap < new_cap * 2ULL) cap <<= 1;
    int64_t *ht = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    if (!ht) return -1;
    for (uint64_t i = 0; i < cap; i++) ht[i] = -1;
    uint64_t mask = cap - 1;
    for (uint64_t i = 0; i < st->n_tensors; i++) {
        uint64_t slot = fnv1a_str(st->tensors[i].name) & mask;
        while (ht[slot] >= 0) slot = (slot + 1) & mask;
        ht[slot] = (int64_t)i;
    }
    free(st->ht);
    st->ht = ht;
    st->ht_mask = mask;
    return 0;
}

static int st_insert_tensor(TriPiSafetensors *st, const TriPiStTensor *t, char *err, size_t err_cap) {
    if (st->ht) {
        uint64_t slot = fnv1a_str(t->name) & st->ht_mask;
        while (st->ht[slot] >= 0) {
            if (strcmp(st->tensors[st->ht[slot]].name, t->name) == 0) {
                st_set_err(err, err_cap, "duplicate safetensors key: %s", t->name);
                return -1;
            }
            slot = (slot + 1) & st->ht_mask;
        }
    }
    if (st->n_tensors == st->cap_tensors) {
        uint64_t ncap = st->cap_tensors ? (st->cap_tensors * 2ULL) : 128ULL;
        TriPiStTensor *nt = (TriPiStTensor *)realloc(st->tensors, (size_t)ncap * sizeof(TriPiStTensor));
        if (!nt) { st_set_err(err, err_cap, "OOM growing tensor table"); return -1; }
        st->tensors = nt;
        st->cap_tensors = ncap;
    }
    st->tensors[st->n_tensors] = *t;
    st->n_tensors++;
    if (!st->ht || st->n_tensors * 2ULL >= (st->ht_mask + 1ULL)) {
        if (st_ht_rebuild(st, st->n_tensors + 32ULL) != 0) {
            st_set_err(err, err_cap, "OOM rebuilding hash table");
            return -1;
        }
    } else {
        uint64_t slot = fnv1a_str(t->name) & st->ht_mask;
        while (st->ht[slot] >= 0) slot = (slot + 1) & st->ht_mask;
        st->ht[slot] = (int64_t)(st->n_tensors - 1);
    }
    return 0;
}

/* ============================================================================
 * Strict Zero-Float Safetensors JSON Header Parser (Exact 64-bit Integers!)
 * ============================================================================ */
typedef struct {
    const char *p;
    const char *end;
} StCursor;

static void skip_ws(StCursor *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n')) c->p++;
}

static bool expect_ch(StCursor *c, char ch) {
    skip_ws(c);
    if (c->p < c->end && *c->p == ch) { c->p++; return true; }
    return false;
}

static char *parse_json_string(StCursor *c, size_t *out_len) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return NULL;
    c->p++;
    size_t cap = 64, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            buf[len] = '\0';
            if (out_len) *out_len = len;
            return buf;
        }
        if (ch == '\\') {
            if (c->p >= c->end) { free(buf); return NULL; }
            char esc = *c->p++;
            switch (esc) {
                case '"':  ch = '"';  break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/';  break;
                case 'b':  ch = '\b'; break;
                case 'f':  ch = '\f'; break;
                case 'n':  ch = '\n'; break;
                case 'r':  ch = '\r'; break;
                case 't':  ch = '\t'; break;
                default:   ch = esc;  break;
            }
        }
        if (len + 2 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        buf[len++] = ch;
    }
    free(buf);
    return NULL;
}

static bool parse_u64_exact(StCursor *c, uint64_t *out) {
    skip_ws(c);
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
    uint64_t val = 0;
    const char *start = c->p;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (val > (UINT64_MAX - d) / 10ULL) return false; /* overflow */
        val = val * 10ULL + d;
        c->p++;
    }
    if (c->p == start) return false;
    /* Reject fractional or exponent suffixes (integers only!) */
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) return false;
    *out = val;
    return true;
}

static bool skip_json_value(StCursor *c, int depth) {
    if (depth > 32) return false;
    skip_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        char *s = parse_json_string(c, NULL);
        if (!s) return false;
        free(s);
        return true;
    }
    if (ch == '{') {
        c->p++;
        skip_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return true; }
        for (;;) {
            char *k = parse_json_string(c, NULL);
            if (!k) return false;
            free(k);
            if (!expect_ch(c, ':')) return false;
            if (!skip_json_value(c, depth + 1)) return false;
            skip_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            return expect_ch(c, '}');
        }
    }
    if (ch == '[') {
        c->p++;
        skip_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return true; }
        for (;;) {
            if (!skip_json_value(c, depth + 1)) return false;
            skip_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            return expect_ch(c, ']');
        }
    }
    if (ch == '-' || isdigit((unsigned char)ch)) {
        if (*c->p == '-') c->p++;
        while (c->p < c->end && (isdigit((unsigned char)*c->p) || *c->p == '.' || *c->p == 'e' ||
                                 *c->p == 'E' || *c->p == '+' || *c->p == '-')) c->p++;
        return true;
    }
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0)  { c->p += 4; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; return true; }
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0)  { c->p += 4; return true; }
    return false;
}

static bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static int parse_shard_buffer(TriPiSafetensors *st, const uint8_t *base, size_t size,
                              char *err, size_t err_cap) {
    if (!base || size < 8) {
        st_set_err(err, err_cap, "safetensors file too small (%zu bytes)", size);
        return -1;
    }
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, base, 8);
    if (hdr_len == 0 || hdr_len > TRIPI_ST_MAX_HEADER_BYTES || hdr_len > (uint64_t)(size - 8)) {
        st_set_err(err, err_cap, "invalid safetensors header length %llu (file=%zu)",
                   (unsigned long long)hdr_len, size);
        return -1;
    }
    const uint8_t *data_base = base + 8 + hdr_len;
    uint64_t data_size = (uint64_t)(size - 8 - hdr_len);

    StCursor cur = { (const char *)(base + 8), (const char *)(base + 8 + hdr_len) };
    if (!expect_ch(&cur, '{')) {
        st_set_err(err, err_cap, "safetensors header missing opening '{'");
        return -1;
    }
    skip_ws(&cur);
    if (cur.p < cur.end && *cur.p == '}') return 0;

    for (;;) {
        size_t klen = 0;
        char *key = parse_json_string(&cur, &klen);
        if (!key) { st_set_err(err, err_cap, "invalid JSON key in safetensors header"); return -1; }
        if (!expect_ch(&cur, ':')) { free(key); st_set_err(err, err_cap, "expected ':' after key"); return -1; }

        if (strcmp(key, "__metadata__") == 0) {
            free(key);
            if (!skip_json_value(&cur, 0)) { st_set_err(err, err_cap, "malformed __metadata__"); return -1; }
        } else {
            if (!expect_ch(&cur, '{')) { free(key); st_set_err(err, err_cap, "expected tensor object"); return -1; }
            TriPiStTensor t;
            memset(&t, 0, sizeof(t));
            t.name = key;
            bool got_dtype = false, got_shape = false, got_off = false;
            uint64_t off0 = 0, off1 = 0;

            for (;;) {
                size_t flen = 0;
                char *fld = parse_json_string(&cur, &flen);
                if (!fld || !expect_ch(&cur, ':')) {
                    free(fld); free(t.name);
                    st_set_err(err, err_cap, "malformed field in tensor descriptor");
                    return -1;
                }
                if (strcmp(fld, "dtype") == 0) {
                    size_t dlen = 0;
                    char *ds = parse_json_string(&cur, &dlen);
                    if (!ds) { free(fld); free(t.name); st_set_err(err, err_cap, "bad dtype string"); return -1; }
                    t.dtype = parse_dtype_str(ds, dlen);
                    free(ds);
                    got_dtype = true;
                } else if (strcmp(fld, "shape") == 0) {
                    if (!expect_ch(&cur, '[')) { free(fld); free(t.name); st_set_err(err, err_cap, "bad shape"); return -1; }
                    skip_ws(&cur);
                    t.ndims = 0;
                    if (cur.p < cur.end && *cur.p == ']') {
                        cur.p++;
                    } else {
                        for (;;) {
                            uint64_t dim = 0;
                            if (!parse_u64_exact(&cur, &dim) || t.ndims >= 8) {
                                free(fld); free(t.name);
                                st_set_err(err, err_cap, "invalid/oversized shape in %s", t.name);
                                return -1;
                            }
                            t.dims[t.ndims++] = dim;
                            skip_ws(&cur);
                            if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
                            if (!expect_ch(&cur, ']')) { free(fld); free(t.name); st_set_err(err, err_cap, "unclosed shape"); return -1; }
                            break;
                        }
                    }
                    got_shape = true;
                } else if (strcmp(fld, "data_offsets") == 0) {
                    if (!expect_ch(&cur, '[') || !parse_u64_exact(&cur, &off0) ||
                        !expect_ch(&cur, ',') || !parse_u64_exact(&cur, &off1) ||
                        !expect_ch(&cur, ']')) {
                        free(fld); free(t.name);
                        st_set_err(err, err_cap, "invalid 64-bit data_offsets in %s", t.name);
                        return -1;
                    }
                    got_off = true;
                } else {
                    if (!skip_json_value(&cur, 0)) { free(fld); free(t.name); return -1; }
                }
                free(fld);
                skip_ws(&cur);
                if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
                if (!expect_ch(&cur, '}')) { free(t.name); st_set_err(err, err_cap, "unclosed tensor object"); return -1; }
                break;
            }

            if (!got_dtype || !got_shape || !got_off || t.dtype == TRIPI_ST_UNKNOWN) {
                st_set_err(err, err_cap, "incomplete/unknown tensor descriptor: %s", t.name);
                free(t.name);
                return -1;
            }
            if (off0 > off1 || off1 > data_size) {
                st_set_err(err, err_cap, "data_offsets [%llu, %llu) out of bounds (data=%llu) for %s",
                           (unsigned long long)off0, (unsigned long long)off1,
                           (unsigned long long)data_size, t.name);
                free(t.name);
                return -1;
            }
            uint64_t ne = 1;
            for (int d = 0; d < t.ndims; d++) {
                if (!checked_mul_u64(ne, t.dims[d], &ne)) {
                    st_set_err(err, err_cap, "shape element count overflow for %s", t.name);
                    free(t.name);
                    return -1;
                }
            }
            uint64_t exp_bytes = 0;
            if (!checked_mul_u64(ne, (uint64_t)dtype_elem_bytes(t.dtype), &exp_bytes)) {
                st_set_err(err, err_cap, "shape byte-size overflow for %s", t.name);
                free(t.name);
                return -1;
            }
            if (off1 - off0 != exp_bytes) {
                st_set_err(err, err_cap, "byte-length mismatch for %s (offsets=%llu, shape=%llu)",
                           t.name, (unsigned long long)(off1 - off0), (unsigned long long)exp_bytes);
                free(t.name);
                return -1;
            }
            t.n_elems = ne;
            t.nbytes  = exp_bytes;
            t.ptr     = data_base + off0;
            if (st_insert_tensor(st, &t, err, err_cap) != 0) {
                free(t.name);
                return -1;
            }
        }

        skip_ws(&cur);
        if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
        if (!expect_ch(&cur, '}')) { st_set_err(err, err_cap, "missing closing '}' in safetensors header"); return -1; }
        break;
    }
    return 0;
}

static int add_file_shard(TriPiSafetensors *st, const char *path, char *err, size_t err_cap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { st_set_err(err, err_cap, "cannot open %s: %s", path, strerror(errno)); return -1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 8) {
        close(fd);
        st_set_err(err, err_cap, "invalid safetensors file: %s", path);
        return -1;
    }
    size_t sz = (size_t)sb.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, sz, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) { st_set_err(err, err_cap, "mmap failed on %s", path); return -1; }

    StShard *ns = (StShard *)realloc(st->shards, (size_t)(st->n_shards + 1) * sizeof(StShard));
    if (!ns) { munmap(base, sz); st_set_err(err, err_cap, "OOM"); return -1; }
    st->shards = ns;
    st->shards[st->n_shards].base    = base;
    st->shards[st->n_shards].size    = sz;
    st->shards[st->n_shards].is_mmap = true;
    st->n_shards++;

    return parse_shard_buffer(st, base, sz, err, err_cap);
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

TriPiSafetensors *tripi_st_open(const char *path, char *err_buf, size_t err_cap) {
    if (!path || !path[0]) { st_set_err(err_buf, err_cap, "empty path"); return NULL; }
    struct stat sb;
    if (stat(path, &sb) != 0) { st_set_err(err_buf, err_cap, "stat failed: %s", path); return NULL; }

    TriPiSafetensors *st = (TriPiSafetensors *)calloc(1, sizeof(TriPiSafetensors));
    if (!st) return NULL;

    if (S_ISREG(sb.st_mode)) {
        if (add_file_shard(st, path, err_buf, err_cap) != 0) { tripi_st_close(st); return NULL; }
        return st;
    }
    if (!S_ISDIR(sb.st_mode)) {
        tripi_st_close(st);
        st_set_err(err_buf, err_cap, "not a file or directory: %s", path);
        return NULL;
    }

    /* Scan directory for sorted *.safetensors files */
    DIR *dp = opendir(path);
    if (!dp) { tripi_st_close(st); st_set_err(err_buf, err_cap, "opendir failed: %s", path); return NULL; }
    char **files = NULL;
    int nf = 0, capf = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l > 12 && strcmp(de->d_name + l - 12, ".safetensors") == 0) {
            if (nf == capf) {
                capf = capf ? capf * 2 : 16;
                files = (char **)realloc(files, (size_t)capf * sizeof(char *));
            }
            char full[1024];
            snprintf(full, sizeof(full), "%s/%s", path, de->d_name);
            files[nf++] = strdup(full);
        }
    }
    closedir(dp);
    if (nf == 0) {
        free(files);
        tripi_st_close(st);
        st_set_err(err_buf, err_cap, "no .safetensors files in %s", path);
        return NULL;
    }
    qsort(files, (size_t)nf, sizeof(char *), cmp_str_ptr);
    int rc = 0;
    for (int i = 0; i < nf; i++) {
        if (rc == 0) rc = add_file_shard(st, files[i], err_buf, err_cap);
        free(files[i]);
    }
    free(files);
    if (rc != 0) { tripi_st_close(st); return NULL; }
    return st;
}

TriPiSafetensors *tripi_st_open_buffer(const uint8_t *buf, size_t size, char *err_buf, size_t err_cap) {
    TriPiSafetensors *st = (TriPiSafetensors *)calloc(1, sizeof(TriPiSafetensors));
    if (!st) return NULL;
    if (parse_shard_buffer(st, buf, size, err_buf, err_cap) != 0) {
        tripi_st_close(st);
        return NULL;
    }
    return st;
}

void tripi_st_close(TriPiSafetensors *st) {
    if (!st) return;
    for (uint64_t i = 0; i < st->n_tensors; i++) free(st->tensors[i].name);
    free(st->tensors);
    free(st->ht);
    for (int i = 0; i < st->n_shards; i++) {
        if (st->shards[i].is_mmap && st->shards[i].base && st->shards[i].size > 0) {
            munmap(st->shards[i].base, st->shards[i].size);
        }
    }
    free(st->shards);
    free(st);
}

uint64_t tripi_st_num_tensors(const TriPiSafetensors *st) {
    return st ? st->n_tensors : 0;
}

const TriPiStTensor *tripi_st_tensor_at(const TriPiSafetensors *st, uint64_t idx) {
    if (!st || idx >= st->n_tensors) return NULL;
    return &st->tensors[idx];
}

const TriPiStTensor *tripi_st_find(const TriPiSafetensors *st, const char *name) {
    if (!st || !st->ht || !name) return NULL;
    uint64_t slot = fnv1a_str(name) & st->ht_mask;
    while (st->ht[slot] >= 0) {
        const TriPiStTensor *t = &st->tensors[st->ht[slot]];
        if (strcmp(t->name, name) == 0) return t;
        slot = (slot + 1) & st->ht_mask;
    }
    return NULL;
}

const TriPiStTensor *tripi_st_find_fmt(const TriPiSafetensors *st, const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return tripi_st_find(st, buf);
}

static inline float fp16_to_f32_sw(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static inline uint16_t f32_to_fp16_sw(float f) {
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
}

float *tripi_st_alloc_f32(const TriPiStTensor *t) {
    if (!t || !t->ptr || t->n_elems == 0) return NULL;
    size_t nb = ((size_t)t->n_elems * sizeof(float) + 63u) & ~63u;
    float *out = (float *)aligned_alloc(64, nb);
    if (!out) return NULL;
    if (t->dtype == TRIPI_ST_F32) {
        memcpy(out, t->ptr, (size_t)t->n_elems * sizeof(float));
    } else if (t->dtype == TRIPI_ST_BF16) {
        const uint16_t *src = (const uint16_t *)t->ptr;
        for (uint64_t i = 0; i < t->n_elems; i++) {
            uint32_t u = (uint32_t)src[i] << 16;
            memcpy(&out[i], &u, 4);
        }
    } else if (t->dtype == TRIPI_ST_F16) {
        const uint16_t *src = (const uint16_t *)t->ptr;
        for (uint64_t i = 0; i < t->n_elems; i++) out[i] = fp16_to_f32_sw(src[i]);
    } else {
        free(out);
        return NULL;
    }
    return out;
}

int tripi_st_quant_q8_0(const TriPiStTensor *t, int8_t **out_wq, uint16_t **out_ws) {
    if (!t || !out_wq || !out_ws || t->ndims != 2 || (t->dims[1] & 31ULL) != 0) return -1;
    uint64_t N = t->dims[0], K = t->dims[1], nb = K / 32ULL;
    float *f = tripi_st_alloc_f32(t);
    if (!f) return -1;
    size_t qsz = ((size_t)(N * K) + 63u) & ~63u;
    size_t ssz = ((size_t)(N * nb * 2ULL) + 63u) & ~63u;
    int8_t   *wq = (int8_t *)aligned_alloc(64, qsz);
    uint16_t *ws = (uint16_t *)aligned_alloc(64, ssz);
    if (!wq || !ws) { free(f); free(wq); free(ws); return -1; }
    for (uint64_t r = 0; r < N; r++) {
        const float *row = f + r * K;
        int8_t *qr = wq + r * K;
        uint16_t *sr = ws + r * nb;
        for (uint64_t b = 0; b < nb; b++) {
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(row[b * 32 + j]);
                if (a > amax) amax = a;
            }
            float sc = amax / 127.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sr[b] = f32_to_fp16_sw(sc);
            for (int j = 0; j < 32; j++) {
                int v = (int)lrintf(row[b * 32 + j] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qr[b * 32 + j] = (int8_t)v;
            }
        }
    }
    free(f);
    *out_wq = wq;
    *out_ws = ws;
    return 0;
}
