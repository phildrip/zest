#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

static inline uint64_t f64_to_u64(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline uint32_t f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

// ============================================================================
// 1. dot_f64
// ============================================================================

#define DOT_LEN 262144

static void init_dot_f64(double *a, double *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int32_t ai = (int32_t)(i & 31) - 16;
        int32_t bi = (int32_t)((i * 7 + 3) & 31) - 16;
        a[i] = (double)ai * 0.0625;
        b[i] = (double)bi * 0.0625;
    }
}

NOINLINE static double dot_f64(const double * restrict a, const double * restrict b, size_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

NOINLINE static uint64_t run_dot_f64(double * restrict a, const double * restrict b, size_t n) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 120; iter++) {
        size_t idx = (iter * 997) & (n - 1);
        a[idx] += 0.25;
        double d = dot_f64(a, b, n);
        acc += f64_to_u64(d);
        a[idx] -= 0.25;
    }
    return acc;
}

// ============================================================================
// 2. saxpy_f32
// ============================================================================

#define SAXPY_LEN 262144

static void init_saxpy_f32(float *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        x[i] = (float)((int32_t)(i & 15) - 8) * 0.125f;
        y[i] = (float)((int32_t)((i * 5 + 1) & 15) - 8) * 0.25f;
    }
}

NOINLINE static void saxpy_f32(float * restrict y, const float * restrict x, float a, size_t n) {
    for (size_t i = 0; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
}

NOINLINE static uint64_t run_saxpy_f32(float * restrict y, const float * restrict x, size_t n) {
    for (size_t iter = 0; iter < 200; iter++) {
        float alpha = ((iter & 1) == 0) ? 0.5f : -0.25f;
        saxpy_f32(y, x, alpha, n);
    }
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i += 64) {
        acc = (acc * 0x100000001b3ULL) ^ (uint64_t)f32_to_u32(y[i]);
    }
    return acc;
}

// ============================================================================
// 3. matmul_f64
// ============================================================================

#define MATMUL_N 128
#define MATMUL_TOTAL (MATMUL_N * MATMUL_N)

static void init_matmul_f64(double *a, double *b, double *c, size_t total) {
    for (size_t i = 0; i < total; i++) {
        a[i] = (double)((int32_t)(i & 15) - 8) * 0.125;
        b[i] = (double)((int32_t)((i * 7 + 3) & 15) - 8) * 0.125;
        c[i] = 0.0;
    }
}

NOINLINE static void matmul_f64(double * restrict c, const double * restrict a, const double * restrict b, size_t n) {
    memset(c, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; i++) {
        double * restrict c_row = c + i * n;
        const double * restrict a_row = a + i * n;
        for (size_t k = 0; k < n; k++) {
            double aik = a_row[k];
            const double * restrict b_row = b + k * n;
            for (size_t j = 0; j < n; j++) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

NOINLINE static uint64_t run_matmul_f64(double * restrict c, double * restrict a, const double * restrict b) {
    const size_t n = MATMUL_N;
    const size_t total = MATMUL_TOTAL;
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 30; iter++) {
        size_t idx = (iter * 131) & (total - 1);
        a[idx] += 0.5;
        matmul_f64(c, a, b, n);
        acc += f64_to_u64(c[0]);
        acc += f64_to_u64(c[total / 2 + 13]);
        acc += f64_to_u64(c[total - 1]);
        a[idx] -= 0.5;
    }
    return acc;
}

// ============================================================================
// 4. mandelbrot
// ============================================================================

NOINLINE static uint64_t run_mandelbrot(void) {
    const size_t size = 512;
    const uint32_t max_iter = 256;
    const double inv_size = 1.0 / (double)size;
    uint64_t checksum = 0xcbf29ce484222325ULL;

    for (size_t py = 0; py < size; py++) {
        double ci = ((double)py * inv_size) * 2.5 - 1.25;
        uint64_t row_sum = 0;
        for (size_t px = 0; px < size; px++) {
            double cr = ((double)px * inv_size) * 3.0 - 2.0;
            double zr = 0.0;
            double zi = 0.0;
            uint32_t it = 0;
            while (it < max_iter) {
                double zr2 = zr * zr;
                double zi2 = zi * zi;
                if (zr2 + zi2 > 4.0) break;
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                it++;
            }
            row_sum += (uint64_t)it * ((uint64_t)px + 1ULL);
        }
        checksum = (checksum ^ row_sum) * 0x100000001b3ULL;
    }
    return checksum;
}

// ============================================================================
// 5. crc32_stream
// ============================================================================

#define CRC32_LEN (8 * 1024 * 1024)
static uint32_t crc32_table[256];

static void init_crc32_table(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) {
            c = (c & 1) ? ((c >> 1) ^ 0xedb88320U) : (c >> 1);
        }
        crc32_table[i] = c;
    }
}

static void init_crc32_buf(uint8_t *buf, size_t n) {
    uint32_t s = 0x12345678U;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525U + 1013904223U;
        buf[i] = (uint8_t)(s >> 24);
    }
}

NOINLINE static uint32_t crc32_update(uint32_t init_crc, const uint8_t *data, size_t n) {
    uint32_t crc = ~init_crc;
    for (size_t i = 0; i < n; i++) {
        uint32_t idx = (crc ^ data[i]) & 0xffU;
        crc = (crc >> 8) ^ crc32_table[idx];
    }
    return ~crc;
}

NOINLINE static uint64_t run_crc32_stream(uint8_t *buf, size_t n) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 2; iter++) {
        buf[iter * 4096] ^= (uint8_t)(iter + 1);
        uint32_t c = crc32_update((uint32_t)acc, buf, n);
        acc = (acc << 32) ^ (uint64_t)c;
    }
    return acc;
}

// ============================================================================
// 6. fnv1a_json_scan
// ============================================================================

static const char json_snippet[] =
    "{\"id\":1048576,\"service\":\"zest-ssa\",\"ok\":true,\"err\":null,\"tags\":[\"x86_64\",\"avx2\",\"bce\",\"noalias\"],\"metrics\":{\"compile_ms\":14.2,\"rss_mb\":64.5,\"spills\":0},\"note\":\"escaped \\\"quote\\\" and \\\\slash\\\\\"},";
#define JSON_SNIPPET_LEN (sizeof(json_snippet) - 1)
#define JSON_REPEATS 12000
#define JSON_TOTAL_LEN (JSON_REPEATS * JSON_SNIPPET_LEN + 2)

static void init_json_payload(uint8_t *payload) {
    payload[0] = '[';
    size_t off = 1;
    for (size_t r = 0; r < JSON_REPEATS; r++) {
        memcpy(payload + off, json_snippet, JSON_SNIPPET_LEN);
        payload[off + 6] = (uint8_t)('0' + (r % 10));
        off += JSON_SNIPPET_LEN;
    }
    payload[JSON_TOTAL_LEN - 1] = ']';
}

NOINLINE static uint64_t scan_json_fnv1a(const uint8_t *src, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    size_t pos = 0;
    uint32_t depth = 0;
    uint64_t tokens = 0;

    while (pos < len) {
        uint8_t c = src[pos];
        switch (c) {
            case ' ':
            case '\t':
            case '\n':
            case '\r':
                pos += 1;
                break;
            case '{':
            case '[':
                depth += 1;
                tokens += 1;
                hash = (hash ^ c ^ depth) * 0x100000001b3ULL;
                pos += 1;
                break;
            case '}':
            case ']':
                depth -= 1;
                tokens += 1;
                hash = (hash ^ c ^ depth) * 0x100000001b3ULL;
                pos += 1;
                break;
            case ':':
            case ',':
                tokens += 1;
                hash = (hash ^ c) * 0x100000001b3ULL;
                pos += 1;
                break;
            case '"':
                pos += 1;
                tokens += 1;
                while (pos < len) {
                    uint8_t ch = src[pos];
                    pos += 1;
                    if (ch == '"') break;
                    if (ch == '\\') {
                        if (pos < len) {
                            hash = (hash ^ src[pos]) * 0x100000001b3ULL;
                            pos += 1;
                        }
                    } else {
                        hash = (hash ^ ch) * 0x100000001b3ULL;
                    }
                }
                break;
            case '-':
            case '0': case '1': case '2': case '3': case '4':
            case '5': case '6': case '7': case '8': case '9': {
                tokens += 1;
                uint64_t val = 0;
                while (pos < len) {
                    uint8_t ch = src[pos];
                    if ((ch >= '0' && ch <= '9') || ch == '.' || ch == '-' || ch == '+' || ch == 'e' || ch == 'E') {
                        val = (val * 31ULL) + ch;
                        pos += 1;
                    } else {
                        break;
                    }
                }
                hash = (hash ^ val) * 0x100000001b3ULL;
                break;
            }
            case 't':
            case 'f':
            case 'n':
                tokens += 1;
                while (pos < len && src[pos] >= 'a' && src[pos] <= 'z') {
                    hash = (hash ^ src[pos]) * 0x100000001b3ULL;
                    pos += 1;
                }
                break;
            default:
                pos += 1;
                break;
        }
    }
    return hash ^ (tokens * 0x9e3779b97f4a7c15ULL);
}

NOINLINE static uint64_t run_fnv1a_json_scan(uint8_t *payload, size_t len) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 4; iter++) {
        payload[7 + iter * 16] = (uint8_t)('0' + ((iter + 3) % 10));
        acc ^= scan_json_fnv1a(payload, len) + (uint64_t)iter;
    }
    return acc;
}

// ============================================================================
// 7. utf8_validate
// ============================================================================

static const char utf8_sample[] =
    "The quick brown fox jumps over the lazy dog. "
    "Caf\xc3\xa9 na\xc3\xafve r\xc3\xa9sum\xc3\xa9 "
    "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88 "
    "\xf0\x9f\x9a\x80\xf0\x9f\x94\xa5\xf0\x9f\x8d\x8b\n";
#define UTF8_SAMPLE_LEN (sizeof(utf8_sample) - 1)
#define UTF8_TARGET_LEN (4 * 1024 * 1024)
#define UTF8_REPEATS (UTF8_TARGET_LEN / UTF8_SAMPLE_LEN)
#define UTF8_TOTAL_LEN (UTF8_REPEATS * UTF8_SAMPLE_LEN)

static void init_utf8_buf(uint8_t *buf) {
    size_t off = 0;
    for (size_t r = 0; r < UTF8_REPEATS; r++) {
        memcpy(buf + off, utf8_sample, UTF8_SAMPLE_LEN);
        off += UTF8_SAMPLE_LEN;
    }
}

NOINLINE static uint64_t validate_utf8_count(const uint8_t *data, size_t len) {
    size_t i = 0;
    uint64_t cp_count = 0;
    while (i < len) {
        uint8_t b0 = data[i];
        if (b0 < 0x80) {
            i += 1;
            cp_count += 1;
        } else if (b0 >= 0xc2 && b0 <= 0xdf) {
            if (i + 1 >= len) return 0;
            uint8_t b1 = data[i + 1];
            if ((b1 & 0xc0) != 0x80) return 0;
            i += 2;
            cp_count += 1;
        } else if (b0 >= 0xe0 && b0 <= 0xef) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = data[i + 1];
            uint8_t b2 = data[i + 2];
            if ((b1 & 0xc0) != 0x80 || (b2 & 0xc0) != 0x80) return 0;
            if (b0 == 0xe0 && b1 < 0xa0) return 0;
            if (b0 == 0xed && b1 >= 0xa0) return 0;
            i += 3;
            cp_count += 1;
        } else if (b0 >= 0xf0 && b0 <= 0xf4) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = data[i + 1];
            uint8_t b2 = data[i + 2];
            uint8_t b3 = data[i + 3];
            if ((b1 & 0xc0) != 0x80 || (b2 & 0xc0) != 0x80 || (b3 & 0xc0) != 0x80) return 0;
            if (b0 == 0xf0 && b1 < 0x90) return 0;
            if (b0 == 0xf4 && b1 >= 0x90) return 0;
            i += 4;
            cp_count += 1;
        } else {
            return 0;
        }
    }
    return cp_count;
}

NOINLINE static uint64_t run_utf8_validate(uint8_t *buf, size_t len) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 8; iter++) {
        buf[iter * UTF8_SAMPLE_LEN] = (uint8_t)('A' + (iter % 26));
        uint64_t count = validate_utf8_count(buf, len);
        if (count == 0) {
            fprintf(stderr, "InvalidUtf8\n");
            exit(1);
        }
        acc = (acc * 31ULL) + count + (uint64_t)iter;
    }
    return acc;
}

// ============================================================================
// 8. quicksort_u64
// ============================================================================

#define QSORT_N 100000
#define QSORT_ITERS 3
#define QSORT_TOTAL (QSORT_N * QSORT_ITERS)

static void init_quicksort_buf(uint64_t *buf) {
    for (size_t iter = 0; iter < QSORT_ITERS; iter++) {
        uint64_t s = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)iter * 0xbf58476d1ce4e5b9ULL);
        size_t base = iter * QSORT_N;
        for (size_t i = 0; i < QSORT_N; i++) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            buf[base + i] = s * 0x2545f4914f6cdd1dULL;
        }
    }
}

static void insertion_sort_u64(uint64_t *data, size_t lo, size_t hi) {
    for (size_t i = lo + 1; i <= hi; i++) {
        uint64_t key = data[i];
        size_t j = i;
        while (j > lo && data[j - 1] > key) {
            data[j] = data[j - 1];
            j--;
        }
        data[j] = key;
    }
}

static inline void swap_at(uint64_t *data, size_t a, size_t b) {
    uint64_t tmp = data[a];
    data[a] = data[b];
    data[b] = tmp;
}

NOINLINE static void quicksort_u64(uint64_t *data, size_t len) {
    if (len <= 1) return;
    size_t lo_stack[64] = {0};
    size_t hi_stack[64] = {0};
    size_t sp = 1;
    lo_stack[0] = 0;
    hi_stack[0] = len - 1;

    while (sp > 0) {
        sp--;
        size_t lo = lo_stack[sp];
        size_t hi = hi_stack[sp];

        while (hi > lo) {
            if (hi - lo < 24) {
                insertion_sort_u64(data, lo, hi);
                break;
            }
            size_t mid = lo + ((hi - lo) >> 1);
            if (data[mid] < data[lo]) swap_at(data, mid, lo);
            if (data[hi] < data[lo]) swap_at(data, hi, lo);
            if (data[hi] < data[mid]) swap_at(data, hi, mid);
            uint64_t pivot = data[mid];

            size_t i = lo;
            size_t j = hi;
            for (;;) {
                while (data[i] < pivot) i++;
                while (data[j] > pivot) j--;
                if (i >= j) break;
                swap_at(data, i, j);
                i++;
                j--;
            }

            size_t left_len = j - lo;
            size_t right_len = hi - (j + 1);
            if (left_len > right_len) {
                if (lo < j) {
                    lo_stack[sp] = lo;
                    hi_stack[sp] = j;
                    sp++;
                }
                lo = j + 1;
            } else {
                if (j + 1 < hi) {
                    lo_stack[sp] = j + 1;
                    hi_stack[sp] = hi;
                    sp++;
                }
                hi = j;
            }
        }
    }
}

static uint64_t sort_and_verify_chunk(uint64_t *chunk, size_t len) {
    quicksort_u64(chunk, len);
    for (size_t i = 1; i < len; i++) {
        if (chunk[i - 1] > chunk[i]) {
            fprintf(stderr, "NotSorted\n");
            exit(1);
        }
    }
    return chunk[0] + chunk[len / 2] + chunk[len - 1];
}

NOINLINE static uint64_t run_quicksort_u64(uint64_t *buf) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < QSORT_ITERS; iter++) {
        acc ^= sort_and_verify_chunk(buf + iter * QSORT_N, QSORT_N);
    }
    return acc;
}

// ============================================================================
// 9. hashmap_churn (Wyhash + 7-bit fingerprint metadata open-addressing map,
//    matching Zig/Zest std.AutoHashMap(u64, u64) algorithm & layout)
// ============================================================================

#define HASHMAP_INIT_CAPACITY 32768U
#define HASHMAP_MAX_LOAD_PCT 80U

enum { META_FREE = 0U, META_TOMBSTONE = 1U, META_USED_BIT = 0x80U };

typedef struct {
    uint64_t *values;
    uint64_t *keys;
    uint32_t capacity;
} U64MapHeader;

typedef struct {
    uint8_t *metadata; // points immediately after U64MapHeader
    uint32_t size;
    uint32_t available;
} U64Map;

static inline uint64_t wyhash_mix(uint64_t a, uint64_t b) {
    unsigned __int128 x = (unsigned __int128)a * (unsigned __int128)b;
    return (uint64_t)x ^ (uint64_t)(x >> 64);
}

// Exact match for std.hash.Wyhash.hash(0, std.mem.asBytes(&key)) on u64.
static inline uint64_t wyhash_u64(uint64_t key) {
    const uint64_t s0 = 0xa0761d6478bd642fULL;
    const uint64_t s1 = 0xe7037ed1a0b428dbULL;
    uint64_t state0 = wyhash_mix(s0, s1);
    uint64_t lo = (uint32_t)key;
    uint64_t hi = key >> 32;
    uint64_t a = ((lo << 32) | hi) ^ s1;
    uint64_t b = ((hi << 32) | lo) ^ state0;
    unsigned __int128 x = (unsigned __int128)a * (unsigned __int128)b;
    a = (uint64_t)x;
    b = (uint64_t)(x >> 64);
    return wyhash_mix(a ^ s0 ^ 8ULL, b ^ s1);
}

static inline U64MapHeader *u64map_header(const U64Map *m) {
    return ((U64MapHeader *)m->metadata) - 1;
}

static inline uint8_t u64map_fingerprint(uint64_t h) {
    return (uint8_t)(h >> 57);
}

static void u64map_alloc(U64Map *m, uint32_t new_cap) {
    size_t hdr_bytes = sizeof(U64MapHeader);
    size_t meta_bytes = (size_t)new_cap;
    size_t keys_off = (hdr_bytes + meta_bytes + 7U) & ~(size_t)7U;
    size_t vals_off = keys_off + (size_t)new_cap * sizeof(uint64_t);
    size_t total = vals_off + (size_t)new_cap * sizeof(uint64_t);
    uint8_t *raw = (uint8_t *)malloc(total);
    if (!raw) abort();
    U64MapHeader *hdr = (U64MapHeader *)raw;
    uint8_t *meta = raw + hdr_bytes;
    memset(meta, 0, meta_bytes);
    hdr->keys = (uint64_t *)(raw + keys_off);
    hdr->values = (uint64_t *)(raw + vals_off);
    hdr->capacity = new_cap;
    m->metadata = meta;
    m->size = 0;
    m->available = (uint32_t)(((uint64_t)new_cap * HASHMAP_MAX_LOAD_PCT) / 100ULL);
}

static void u64map_init(U64Map *m) {
    uint64_t min_cap = ((uint64_t)HASHMAP_INIT_CAPACITY * 100ULL) / HASHMAP_MAX_LOAD_PCT + 1ULL;
    uint32_t cap = 8U;
    while ((uint64_t)cap < min_cap) cap <<= 1;
    u64map_alloc(m, cap);
}

static void u64map_deinit(U64Map *m) {
    if (m->metadata) {
        free(u64map_header(m));
        m->metadata = NULL;
    }
}

static void u64map_grow(U64Map *m);

static inline void u64map_put_assume_cap(U64Map *m, uint64_t key, uint64_t val) {
    uint64_t h = wyhash_u64(key);
    U64MapHeader *hdr = u64map_header(m);
    uint32_t cap = hdr->capacity;
    uint32_t mask = cap - 1U;
    uint8_t used_fp = (uint8_t)(META_USED_BIT | u64map_fingerprint(h));
    uint32_t idx = (uint32_t)h & mask;
    uint32_t limit = cap;
    uint32_t first_tomb = cap;
    uint8_t *meta = m->metadata;
    uint64_t *keys = hdr->keys;
    uint64_t *vals = hdr->values;

    while (meta[idx] != META_FREE && limit != 0) {
        uint8_t st = meta[idx];
        if (st == used_fp && keys[idx] == key) {
            vals[idx] = val;
            return;
        }
        if (first_tomb == cap && st == META_TOMBSTONE) {
            first_tomb = idx;
        }
        limit--;
        idx = (idx + 1U) & mask;
    }
    if (first_tomb < cap) idx = first_tomb;
    m->available--;
    meta[idx] = used_fp;
    keys[idx] = key;
    vals[idx] = val;
    m->size++;
}

NOINLINE static void u64map_grow(U64Map *m) {
    U64MapHeader *old_hdr = u64map_header(m);
    uint32_t old_cap = old_hdr->capacity;
    uint8_t *old_meta = m->metadata;
    uint64_t *old_keys = old_hdr->keys;
    uint64_t *old_vals = old_hdr->values;
    U64Map next;
    u64map_alloc(&next, old_cap * 2U);
    for (uint32_t i = 0; i < old_cap; i++) {
        if (old_meta[i] & META_USED_BIT) {
            u64map_put_assume_cap(&next, old_keys[i], old_vals[i]);
        }
    }
    free(old_hdr);
    *m = next;
}

static inline void u64map_put(U64Map *m, uint64_t key, uint64_t val) {
    if (__builtin_expect(m->available == 0, 0)) {
        u64map_grow(m);
    }
    u64map_put_assume_cap(m, key, val);
}

static inline int u64map_get(const U64Map *m, uint64_t key, uint64_t *out_val) {
    if (__builtin_expect(m->size == 0, 0)) return 0;
    uint64_t h = wyhash_u64(key);
    U64MapHeader *hdr = u64map_header(m);
    uint32_t cap = hdr->capacity;
    uint32_t mask = cap - 1U;
    uint8_t used_fp = (uint8_t)(META_USED_BIT | u64map_fingerprint(h));
    uint32_t idx = (uint32_t)h & mask;
    uint32_t limit = cap;
    const uint8_t *meta = m->metadata;
    const uint64_t *keys = hdr->keys;

    while (meta[idx] != META_FREE && limit != 0) {
        if (meta[idx] == used_fp && keys[idx] == key) {
            *out_val = hdr->values[idx];
            return 1;
        }
        limit--;
        idx = (idx + 1U) & mask;
    }
    return 0;
}

static inline int u64map_remove(U64Map *m, uint64_t key) {
    if (__builtin_expect(m->size == 0, 0)) return 0;
    uint64_t h = wyhash_u64(key);
    U64MapHeader *hdr = u64map_header(m);
    uint32_t cap = hdr->capacity;
    uint32_t mask = cap - 1U;
    uint8_t used_fp = (uint8_t)(META_USED_BIT | u64map_fingerprint(h));
    uint32_t idx = (uint32_t)h & mask;
    uint32_t limit = cap;
    uint8_t *meta = m->metadata;
    const uint64_t *keys = hdr->keys;

    while (meta[idx] != META_FREE && limit != 0) {
        if (meta[idx] == used_fp && keys[idx] == key) {
            meta[idx] = META_TOMBSTONE;
            m->size--;
            return 1;
        }
        limit--;
        idx = (idx + 1U) & mask;
    }
    return 0;
}

static inline void u64map_clear(U64Map *m) {
    U64MapHeader *hdr = u64map_header(m);
    uint32_t cap = hdr->capacity;
    memset(m->metadata, 0, cap);
    m->size = 0;
    m->available = (uint32_t)(((uint64_t)cap * HASHMAP_MAX_LOAD_PCT) / 100ULL);
}

NOINLINE static uint64_t run_hashmap_churn(U64Map *map) {
    uint64_t acc = 0;
    for (uint64_t round = 0; round < 36; round++) {
        for (uint64_t i = 0; i < 16384; i++) {
            uint64_t k = (i * 2654435761ULL) ^ (round * 0x517cc1b727220a95ULL);
            u64map_put(map, k, i * 13ULL + round);
        }
        for (uint64_t j = 0; j < 24576; j++) {
            uint64_t k = ((j & 20479ULL) * 2654435761ULL) ^ (round * 0x517cc1b727220a95ULL);
            uint64_t v = 0;
            if (u64map_get(map, k, &v)) {
                uint64_t updated = v + 1ULL;
                u64map_put(map, k, updated);
                acc += updated;
            }
        }
        for (uint64_t d = 0; d < 8192; d++) {
            uint64_t k = ((d * 2ULL) * 2654435761ULL) ^ (round * 0x517cc1b727220a95ULL);
            if (u64map_remove(map, k)) {
                acc += 1ULL;
            }
        }
        u64map_clear(map);
    }
    return acc;
}

// ============================================================================
// 10. sha256_bench
// ============================================================================

#define SHA256_LEN (4 * 1024 * 1024)

static const uint32_t sha256_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

static void init_sha256_buf(uint8_t *buf, size_t len) {
    uint32_t s = 0xdeadbeefU;
    for (size_t i = 0; i < len; i++) {
        s = s * 1103515245U + 12345U;
        buf[i] = (uint8_t)(s >> 16);
    }
}

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << ((32U - n) & 31U));
}

NOINLINE static void sha256_compress_block(uint32_t state[8], const uint8_t *block) {
    uint32_t w[64] = {0};
    for (size_t i = 0; i < 16; i++) {
        size_t off = i * 4;
        w[i] = ((uint32_t)block[off] << 24) |
               ((uint32_t)block[off + 1] << 16) |
               ((uint32_t)block[off + 2] << 8) |
               (uint32_t)block[off + 3];
    }
    for (size_t i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];

    for (size_t r = 0; r < 64; r++) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + s1 + ch + sha256_k[r] + w[r];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

NOINLINE static uint64_t run_sha256(const uint8_t *buf, size_t len) {
    uint32_t state[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    for (size_t off = 0; off + 64 <= len; off += 64) {
        sha256_compress_block(state, buf + off);
    }
    return (((uint64_t)state[0] << 32) | (uint64_t)state[1]) ^
           (((uint64_t)state[2] << 32) | (uint64_t)state[3]) ^
           (((uint64_t)state[4] << 32) | (uint64_t)state[5]) ^
           (((uint64_t)state[6] << 32) | (uint64_t)state[7]);
}

int main(void) {
    init_crc32_table();

    static const char *names[10] = {
        "dot_f64",
        "saxpy_f32",
        "matmul_f64",
        "mandelbrot",
        "crc32_stream",
        "fnv1a_json_scan",
        "utf8_validate",
        "quicksort_u64",
        "hashmap_churn",
        "sha256_bench",
    };

    uint64_t times_ns[10] = {0};
    uint64_t hashes[10] = {0};

    // 1. dot_f64
    {
        double *a = (double *)malloc(DOT_LEN * sizeof(double));
        double *b = (double *)malloc(DOT_LEN * sizeof(double));
        init_dot_f64(a, b, DOT_LEN);
        uint64_t t0 = now_ns();
        hashes[0] = run_dot_f64(a, b, DOT_LEN);
        times_ns[0] = now_ns() - t0;
        free(a);
        free(b);
    }

    // 2. saxpy_f32
    {
        float *x = (float *)malloc(SAXPY_LEN * sizeof(float));
        float *y = (float *)malloc(SAXPY_LEN * sizeof(float));
        init_saxpy_f32(x, y, SAXPY_LEN);
        uint64_t t0 = now_ns();
        hashes[1] = run_saxpy_f32(y, x, SAXPY_LEN);
        times_ns[1] = now_ns() - t0;
        free(x);
        free(y);
    }

    // 3. matmul_f64
    {
        double *a = (double *)malloc(MATMUL_TOTAL * sizeof(double));
        double *b = (double *)malloc(MATMUL_TOTAL * sizeof(double));
        double *c = (double *)malloc(MATMUL_TOTAL * sizeof(double));
        init_matmul_f64(a, b, c, MATMUL_TOTAL);
        uint64_t t0 = now_ns();
        hashes[2] = run_matmul_f64(c, a, b);
        times_ns[2] = now_ns() - t0;
        free(a);
        free(b);
        free(c);
    }

    // 4. mandelbrot
    {
        uint64_t t0 = now_ns();
        hashes[3] = run_mandelbrot();
        times_ns[3] = now_ns() - t0;
    }

    // 5. crc32_stream
    {
        uint8_t *buf = (uint8_t *)malloc(CRC32_LEN);
        init_crc32_buf(buf, CRC32_LEN);
        uint64_t t0 = now_ns();
        hashes[4] = run_crc32_stream(buf, CRC32_LEN);
        times_ns[4] = now_ns() - t0;
        free(buf);
    }

    // 6. fnv1a_json_scan
    {
        uint8_t *payload = (uint8_t *)malloc(JSON_TOTAL_LEN);
        init_json_payload(payload);
        uint64_t t0 = now_ns();
        hashes[5] = run_fnv1a_json_scan(payload, JSON_TOTAL_LEN);
        times_ns[5] = now_ns() - t0;
        free(payload);
    }

    // 7. utf8_validate
    {
        uint8_t *buf = (uint8_t *)malloc(UTF8_TOTAL_LEN);
        init_utf8_buf(buf);
        uint64_t t0 = now_ns();
        hashes[6] = run_utf8_validate(buf, UTF8_TOTAL_LEN);
        times_ns[6] = now_ns() - t0;
        free(buf);
    }

    // 8. quicksort_u64
    {
        uint64_t *data = (uint64_t *)malloc(QSORT_TOTAL * sizeof(uint64_t));
        init_quicksort_buf(data);
        uint64_t t0 = now_ns();
        hashes[7] = run_quicksort_u64(data);
        times_ns[7] = now_ns() - t0;
        free(data);
    }

    // 9. hashmap_churn
    {
        U64Map map;
        u64map_init(&map);
        uint64_t t0 = now_ns();
        hashes[8] = run_hashmap_churn(&map);
        times_ns[8] = now_ns() - t0;
        u64map_deinit(&map);
    }

    // 10. sha256_bench
    {
        uint8_t *buf = (uint8_t *)malloc(SHA256_LEN);
        init_sha256_buf(buf, SHA256_LEN);
        uint64_t t0 = now_ns();
        hashes[9] = run_sha256(buf, SHA256_LEN);
        times_ns[9] = now_ns() - t0;
        free(buf);
    }

    uint64_t total_ns = 0;
    for (int i = 0; i < 10; i++) {
        total_ns += times_ns[i];
        printf("KERNEL %-16s %12llu 0x%016llx\n",
               names[i],
               (unsigned long long)times_ns[i],
               (unsigned long long)hashes[i]);
    }
    printf("TOTAL  %llu\n", (unsigned long long)total_ns);
    return 0;
}
