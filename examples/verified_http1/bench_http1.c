/*
 * Equivalent strict RFC 9110/9112 C baseline for `bench_http1.zest`.
 * Uses the exact same `[256]` lookup table strategy, strict CRLF / header-name /
 * obs-fold / Host / Content-Length / multi-header Transfer-Encoding checks,
 * zero-copy `(start, len)` spans, and bit-exact anti-DCE checksum.
 *
 * Compile: gcc -O3 -march=native -DNDEBUG bench_http1.c -o bench_http1_c
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define FLAG_TCHAR     (1u << 0)
#define FLAG_FIELD_VAL (1u << 1)
#define FLAG_TARGET    (1u << 2)
#define FLAG_DIGIT     (1u << 4)
#define FLAG_OWS       (1u << 6)

#define MAX_BODY_LEN 0x7FFFFFFFFFFFFFFFULL

static uint8_t char_flags[256];
static uint8_t lower_lut[256];

static void init_tables(void) {
    for (int i = 0; i < 256; i++) {
        uint8_t b = (uint8_t)i;
        uint8_t f = 0;
        int is_dig = (b >= '0' && b <= '9');
        int is_up  = (b >= 'A' && b <= 'Z');
        int is_lo  = (b >= 'a' && b <= 'z');
        int is_tchar = is_dig || is_up || is_lo ||
            b == '!' || b == '#' || b == '$' || b == '%' || b == '&' ||
            b == '\'' || b == '*' || b == '+' || b == '-' || b == '.' ||
            b == '^' || b == '_' || b == '`' || b == '|' || b == '~';
        int is_fv = (b == 0x09) || (b >= 0x20 && b <= 0x7E) || (b >= 0x80);
        int is_tgt = (b >= 0x21 && b <= 0x7E && b != '#');
        if (is_tchar) f |= FLAG_TCHAR;
        if (is_fv)    f |= FLAG_FIELD_VAL;
        if (is_tgt)   f |= FLAG_TARGET;
        if (is_dig)   f |= FLAG_DIGIT;
        if (b == ' ' || b == '\t') f |= FLAG_OWS;
        char_flags[i] = f;
        lower_lut[i] = is_up ? (uint8_t)(b + 32) : b;
    }
}

typedef enum { PARSE_OK = 0, PARSE_NEED_MORE = 1, PARSE_ERR = 2 } ParseStatus;
typedef enum { FRAMING_NONE = 0, FRAMING_CL = 1, FRAMING_CHUNKED = 2, FRAMING_REJECT = 3 } FramingKind;
typedef enum { CONN_DEFAULT = 0, CONN_CLOSE = 1, CONN_KEEP_ALIVE = 2 } ConnKind;

typedef struct { uint32_t start, len; } Span;
typedef struct { Span name, value; } Header;

typedef struct {
    int invalid, has_cl, has_te, te_saw_chunked, te_chunked_final, te_header_open, te_header_had_item;
    uint64_t content_length;
} FramingState;

typedef struct {
    Span method, target;
    size_t header_count, bytes_consumed;
    FramingKind framing;
    uint64_t content_length;
    ConnKind connection;
    int has_host;
} Request;

typedef struct {
    ParseStatus status;
    Request req;
} RequestResult;

static inline int is_reg_name_byte(uint8_t b) {
    if ((b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z')) return 1;
    switch (b) {
        case '-': case '.': case '_': case '~': case '%': case '!': case '$':
        case '&': case '\'': case '(': case ')': case '*': case '+': case ',':
        case ';': case '=':
            return 1;
        default:
            return 0;
    }
}

static inline int is_ipv6_byte(uint8_t b) {
    return (b >= '0' && b <= '9') || (b >= 'A' && b <= 'F') || (b >= 'a' && b <= 'f') ||
           b == ':' || b == '.';
}

/* Mirrors `http1_rules.stepHostByte` / `finalizeHost` (RFC 9110 §7.2). */
static int is_valid_host(const uint8_t *s, size_t n) {
    enum { H_START, H_HOST, H_IPV6, H_AFTER_IPV6, H_PORT_START, H_PORT, H_ERR } ph = H_START;
    int had_v6 = 0;
    uint32_t port = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t b = s[i];
        switch (ph) {
            case H_START:
                if (b == '[') { ph = H_IPV6; had_v6 = 0; port = 0; }
                else if (is_reg_name_byte(b)) { ph = H_HOST; }
                else return 0;
                break;
            case H_HOST:
                if (is_reg_name_byte(b)) {}
                else if (b == ':') { ph = H_PORT_START; port = 0; }
                else return 0;
                break;
            case H_IPV6:
                if (b == ']' && had_v6) { ph = H_AFTER_IPV6; }
                else if (is_ipv6_byte(b)) { had_v6 = 1; }
                else return 0;
                break;
            case H_AFTER_IPV6:
                if (b == ':') { ph = H_PORT_START; port = 0; }
                else return 0;
                break;
            case H_PORT_START:
            case H_PORT:
                if (b >= '0' && b <= '9') {
                    uint32_t d = (uint32_t)(b - '0');
                    if (port > (65535u - d) / 10u) return 0;
                    port = port * 10u + d;
                    ph = H_PORT;
                } else return 0;
                break;
            case H_ERR:
                return 0;
        }
    }
    return ph == H_HOST || ph == H_AFTER_IPV6 || ph == H_PORT;
}

static inline int eq_ic(const uint8_t *s, size_t n, const char *lit, size_t lit_n) {
    if (n != lit_n) return 0;
    for (size_t i = 0; i < n; i++) {
        if (lower_lut[s[i]] != (uint8_t)lit[i]) return 0;
    }
    return 1;
}

static inline void trim_ows(const uint8_t *buf, size_t s_in, size_t e_in, size_t *s_out, size_t *e_out) {
    size_t s = s_in, e = e_in;
    while (s < e && (char_flags[buf[s]] & FLAG_OWS)) s++;
    while (e > s && (char_flags[buf[e - 1]] & FLAG_OWS)) e--;
    *s_out = s;
    *e_out = e;
}

static int parse_cl(const uint8_t *s, size_t n, uint64_t *out) {
    if (n == 0) return 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t b = s[i];
        if (b < '0' || b > '9') return 0;
        uint64_t d = (uint64_t)(b - '0');
        if (acc > (MAX_BODY_LEN - d) / 10) return 0;
        acc = acc * 10 + d;
    }
    *out = acc;
    return 1;
}

static int apply_te(FramingState *st, const uint8_t *s, size_t n) {
    if (st->invalid || st->has_cl || st->te_header_open) { st->invalid = 1; return 0; }
    st->has_te = 1;
    st->te_header_open = 1;
    st->te_header_had_item = 0;

    size_t start = 0;
    for (size_t i = 0; ; i++) {
        if (i == n || s[i] == ',') {
            size_t ts, te;
            trim_ows(s, start, i, &ts, &te);
            size_t tlen = te - ts;
            if (tlen == 0 || st->te_saw_chunked) { st->invalid = 1; return 0; }
            const uint8_t *tok = s + ts;
            if (eq_ic(tok, tlen, "chunked", 7)) {
                st->te_saw_chunked = 1;
                st->te_chunked_final = 1;
                st->te_header_had_item = 1;
            } else if (eq_ic(tok, tlen, "gzip", 4) ||
                       eq_ic(tok, tlen, "deflate", 7) ||
                       eq_ic(tok, tlen, "compress", 8)) {
                st->te_saw_chunked = 0;
                st->te_chunked_final = 0;
                st->te_header_had_item = 1;
            } else {
                st->invalid = 1;
                return 0;
            }
            if (i == n) break;
            start = i + 1;
        }
    }
    if (!st->te_header_had_item) { st->invalid = 1; return 0; }
    st->te_header_open = 0;
    return 1;
}

static ConnKind apply_conn(ConnKind cur, const uint8_t *s, size_t n) {
    size_t start = 0;
    for (size_t i = 0; ; i++) {
        if (i == n || s[i] == ',') {
            size_t ts, te;
            trim_ows(s, start, i, &ts, &te);
            size_t tlen = te - ts;
            if (eq_ic(s + ts, tlen, "close", 5)) cur = CONN_CLOSE;
            else if (eq_ic(s + ts, tlen, "keep-alive", 10) && cur != CONN_CLOSE) cur = CONN_KEEP_ALIVE;
            if (i == n) break;
            start = i + 1;
        }
    }
    return cur;
}

static RequestResult parse_request(const uint8_t *buf, size_t len, Header *hdrs, size_t max_hdrs) {
    RequestResult out = {0};
    out.status = PARSE_ERR;
    if (len > 0xFFFFFFFFu) return out;
    size_t pos = 0;
    if (pos >= len) { out.status = PARSE_NEED_MORE; return out; }

    size_t m_start = pos;
    while (pos < len && (char_flags[buf[pos]] & FLAG_TCHAR)) pos++;
    if (pos >= len) { out.status = PARSE_NEED_MORE; return out; }
    if (pos == m_start || buf[pos] != ' ') return out;
    size_t m_end = pos++;

    size_t t_start = pos;
    while (pos < len && (char_flags[buf[pos]] & FLAG_TARGET)) pos++;
    if (pos >= len) { out.status = PARSE_NEED_MORE; return out; }
    if (pos == t_start || buf[pos] != ' ') return out;
    size_t t_end = pos++;

    if (len - pos < 8) { out.status = PARSE_NEED_MORE; return out; }
    if (memcmp(buf + pos, "HTTP/1.", 7) != 0) return out;
    int is_11 = (buf[pos + 7] == '1');
    if (!is_11 && buf[pos + 7] != '0') return out;
    pos += 8;

    if (pos >= len) { out.status = PARSE_NEED_MORE; return out; }
    if (buf[pos] != '\r') return out;
    if (pos + 1 >= len) { out.status = PARSE_NEED_MORE; return out; }
    if (buf[pos + 1] != '\n') return out;
    pos += 2;

    FramingState fs = {0};
    ConnKind conn = CONN_DEFAULT;
    int has_host = 0;
    size_t count = 0;

    for (;;) {
        if (pos >= len) { out.status = PARSE_NEED_MORE; return out; }
        uint8_t first = buf[pos];
        if (first == '\r') {
            if (pos + 1 >= len) { out.status = PARSE_NEED_MORE; return out; }
            if (buf[pos + 1] != '\n') return out;
            pos += 2;
            break;
        }
        if (!(char_flags[first] & FLAG_TCHAR)) return out;
        size_t n_start = pos++;
        while (pos < len && (char_flags[buf[pos]] & FLAG_TCHAR)) pos++;
        if (pos >= len) { out.status = PARSE_NEED_MORE; return out; }
        if (buf[pos] != ':') return out;
        size_t n_end = pos++;
        size_t n_len = n_end - n_start;

        size_t v_raw_s = pos;
        while (pos < len && (char_flags[buf[pos]] & FLAG_FIELD_VAL)) pos++;
        if (pos >= len) { out.status = PARSE_NEED_MORE; return out; }
        size_t v_raw_e = pos;
        if (buf[pos] != '\r') return out;
        if (pos + 1 >= len) { out.status = PARSE_NEED_MORE; return out; }
        if (buf[pos + 1] != '\n') return out;
        pos += 2;

        size_t vs, ve;
        trim_ows(buf, v_raw_s, v_raw_e, &vs, &ve);
        size_t v_len = ve - vs;

        switch (n_len) {
            case 4:
                if (eq_ic(buf + n_start, 4, "host", 4)) {
                    if (has_host || !is_valid_host(buf + vs, v_len)) return out;
                    has_host = 1;
                }
                break;
            case 10:
                if (eq_ic(buf + n_start, 10, "connection", 10)) {
                    conn = apply_conn(conn, buf + vs, v_len);
                }
                break;
            case 14:
                if (eq_ic(buf + n_start, 14, "content-length", 14)) {
                    uint64_t cl = 0;
                    if (!parse_cl(buf + vs, v_len, &cl)) return out;
                    if (fs.invalid || fs.has_te || fs.has_cl || fs.te_header_open) return out;
                    fs.has_cl = 1;
                    fs.content_length = cl;
                }
                break;
            case 17:
                if (eq_ic(buf + n_start, 17, "transfer-encoding", 17)) {
                    if (!apply_te(&fs, buf + vs, v_len)) return out;
                }
                break;
            default:
                break;
        }
        if (count >= max_hdrs) return out;
        hdrs[count].name.start = (uint32_t)n_start;
        hdrs[count].name.len = (uint32_t)n_len;
        hdrs[count].value.start = (uint32_t)vs;
        hdrs[count].value.len = (uint32_t)v_len;
        count++;
    }

    if (is_11 && !has_host) return out;
    if (fs.invalid || fs.te_header_open) return out;
    if (!is_11 && fs.has_te) return out;
    FramingKind fk = FRAMING_NONE;
    if (fs.has_te) {
        if (fs.has_cl || !fs.te_saw_chunked || !fs.te_chunked_final) return out;
        fk = FRAMING_CHUNKED;
    } else if (fs.has_cl) {
        fk = FRAMING_CL;
    }

    out.status = PARSE_OK;
    out.req.method.start = (uint32_t)m_start;
    out.req.method.len = (uint32_t)(m_end - m_start);
    out.req.target.start = (uint32_t)t_start;
    out.req.target.len = (uint32_t)(t_end - t_start);
    out.req.header_count = count;
    out.req.bytes_consumed = pos;
    out.req.framing = fk;
    out.req.content_length = fs.has_cl ? fs.content_length : 0;
    out.req.connection = conn;
    out.req.has_host = has_host;
    return out;
}

static inline uint64_t mix(uint64_t acc, const Request *r, const Header *h0, const Header *hlast) {
    uint64_t h = ((uint64_t)r->bytes_consumed * 0x9e3779b97f4a7c15ULL) +
        ((uint64_t)r->header_count << 17) +
        ((uint64_t)r->framing << 9) +
        r->content_length +
        ((uint64_t)h0->name.len << 3) +
        (uint64_t)h0->value.len +
        ((uint64_t)hlast->name.len << 5) +
        (uint64_t)hlast->value.len;
    uint64_t a = (acc * 0xbf58476d1ce4e5b9ULL) + h;
    return (a << 13) | (a >> 51);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t median3(uint64_t a, uint64_t b, uint64_t c) {
    if (a > b) { uint64_t t = a; a = b; b = t; }
    if (b > c) { uint64_t t = b; b = c; c = t; }
    if (a > b) { uint64_t t = a; a = b; b = t; }
    return b;
}

static void run_bench(const char *label, const char *req_str) {
    const uint8_t *buf = (const uint8_t *)req_str;
    size_t len = strlen(req_str);
    const size_t iters = 1000000;
    Header hdrs[32];
    memset(hdrs, 0, sizeof(hdrs));

    uint64_t warm = 0;
    for (size_t i = 0; i < 10000; i++) {
        RequestResult r = parse_request(buf, len, hdrs, 32);
        if (r.status != PARSE_OK) __builtin_trap();
        warm = mix(warm, &r.req, &hdrs[0], &hdrs[r.req.header_count - 1]);
    }
    asm volatile("" : "+r"(warm));

    uint64_t times[3];
    uint64_t checksum = 0;
    for (int t = 0; t < 3; t++) {
        uint64_t acc = 0;
        uint64_t t0 = now_ns();
        for (size_t i = 0; i < iters; i++) {
            const uint8_t *p = buf;
            asm volatile("" : "+r"(p));
            RequestResult r = parse_request(p, len, hdrs, 32);
            if (r.status != PARSE_OK) __builtin_trap();
            acc = mix(acc, &r.req, &hdrs[0], &hdrs[r.req.header_count - 1]);
        }
        uint64_t dt = now_ns() - t0;
        asm volatile("" : "+r"(acc));
        times[t] = dt;
        checksum = acc;
    }
    uint64_t med_ns = median3(times[0], times[1], times[2]);
    double total_bytes = (double)iters * (double)len;
    double secs = (double)med_ns / 1e9;
    double gbps = (total_bytes / 1e9) / secs;
    double mreqs = ((double)iters / 1e6) / secs;
    double ns_per_req = (double)med_ns / (double)iters;
    printf("%s: len=%zuB iters=%zu med_ms=%.2f ns/req=%.1f Mreq/s=%.2f GB/s=%.3f checksum=0x%016llx\n",
           label, len, iters, secs * 1e3, ns_per_req, mreqs, gbps, (unsigned long long)checksum);
}

int main(void) {
    init_tables();
    const char *get_req =
        "GET /api/v2/projects/zest-verified-http1/issues?state=open&label=security&sort=updated&page=2 HTTP/1.1\r\n"
        "Host: api.example.com:8443\r\n"
        "User-Agent: Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0\r\n"
        "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8\r\n"
        "Accept-Language: en-US,en;q=0.9\r\n"
        "Accept-Encoding: gzip, deflate, br, zstd\r\n"
        "Referer: https://console.example.com/dashboard/security/audit-log\r\n"
        "Cookie: session=v2_9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08; theme=dark\r\n"
        "Connection: keep-alive\r\n"
        "\r\n";
    const char *post_req =
        "POST /api/v2/telemetry/events/ingest?region=us-east-1&schema=v4 HTTP/1.1\r\n"
        "Host: ingest.example.com\r\n"
        "User-Agent: zest-agent/0.3.0 (linux-x86_64)\r\n"
        "Content-Type: application/x-ndjson; charset=utf-8\r\n"
        "Accept: application/json\r\n"
        "Authorization: Bearer tok_live_0123456789abcdef0123456789abcdef\r\n"
        "X-Request-Id: 550e8400-e29b-41d4-a716-446655440000\r\n"
        "X-Trace-Flags: 01\r\n"
        "Transfer-Encoding: gzip, chunked\r\n"
        "Connection: keep-alive\r\n"
        "\r\n";
    run_bench("GET", get_req);
    run_bench("POST_TE", post_req);
    return 0;
}
