/*
 * Pure C 4-worker Linux epoll (SO_REUSEPORT) HTTP/1.1 keep-alive server.
 *
 * Implements the exact same minimal raw-TCP HTTP/1.1 framing, deterministic
 * FNV-1a work kernel, and 79-byte keep-alive response as Zest, Zig, Rust, and Go.
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>

#define NUM_WORKERS 4
#define MAX_EVENTS 256
#define READ_BUF_CAP 4096
#define WRITE_BUF_CAP 4096

static const char REQUEST_PREFIX[] = "GET /work?n=";
static const size_t REQUEST_PREFIX_LEN = sizeof(REQUEST_PREFIX) - 1;
static const char HTTP_SUFFIX[] = " HTTP/1.1\r\n";
static const size_t HTTP_SUFFIX_LEN = sizeof(HTTP_SUFFIX) - 1;
static const char RESPONSE_PREFIX[] =
    "HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n";
static const size_t RESPONSE_PREFIX_LEN = sizeof(RESPONSE_PREFIX) - 1;
#define RESPONSE_LEN (sizeof(RESPONSE_PREFIX) - 1 + 16)
static const char BAD_REQUEST_RESP[] =
    "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
static const size_t BAD_REQUEST_RESP_LEN = sizeof(BAD_REQUEST_RESP) - 1;
static const char HEX_DIGITS[] = "0123456789abcdef";

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static int set_nonblocking(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

static void set_tcp_nodelay(int fd) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

static int create_listener(uint16_t port, uint16_t *out_port) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    int one = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) < 0) {
        close(fd);
        return -1;
    }
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one)) < 0) {
        close(fd);
        return -1;
    }

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 4096) < 0) {
        close(fd);
        return -1;
    }

    if (out_port != NULL) {
        socklen_t len = sizeof(addr);
        if (getsockname(fd, (struct sockaddr *)&addr, &len) < 0) {
            close(fd);
            return -1;
        }
        *out_port = ntohs(addr.sin_port);
    }
    return fd;
}

enum parse_status {
    PARSE_INCOMPLETE = 0,
    PARSE_INVALID = 1,
    PARSE_OK = 2
};

static int find_header_end(const uint8_t *buf, size_t len, size_t *out_end) {
    if (len < 4) return 0;
    size_t limit = len - 3;
    for (size_t i = 0; i < limit; i++) {
        if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') {
            *out_end = i + 4;
            return 1;
        }
    }
    return 0;
}

static enum parse_status parse_request(const uint8_t *buf, size_t len, uint32_t *out_n, size_t *out_consumed) {
    size_t header_end = 0;
    if (!find_header_end(buf, len, &header_end)) return PARSE_INCOMPLETE;
    if (header_end < REQUEST_PREFIX_LEN + 1 + HTTP_SUFFIX_LEN) return PARSE_INVALID;
    if (memcmp(buf, REQUEST_PREFIX, REQUEST_PREFIX_LEN) != 0) return PARSE_INVALID;

    size_t p = REQUEST_PREFIX_LEN;
    uint32_t n = 0;
    size_t digits = 0;
    while (p < header_end) {
        uint8_t ch = buf[p];
        if (ch == ' ') break;
        if (ch < '0' || ch > '9') return PARSE_INVALID;
        uint32_t d = (uint32_t)(ch - '0');
        if (n > (UINT32_MAX - d) / 10u) return PARSE_INVALID;
        n = n * 10u + d;
        digits++;
        p++;
    }
    if (digits == 0) return PARSE_INVALID;
    if (p + HTTP_SUFFIX_LEN > header_end) return PARSE_INVALID;
    if (memcmp(buf + p, HTTP_SUFFIX, HTTP_SUFFIX_LEN) != 0) return PARSE_INVALID;

    *out_n = n;
    *out_consumed = header_end;
    return PARSE_OK;
}

__attribute__((noinline)) static uint64_t compute_work(uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    uint64_t limit = (uint64_t)n;
    for (uint64_t i = 0; i < limit; i++) {
        h = (h ^ (i * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL)) * 0x100000001b3ULL;
    }
    return h;
}

static void format_response(uint64_t checksum, uint8_t *out) {
    memcpy(out, RESPONSE_PREFIX, RESPONSE_PREFIX_LEN);
    int shift = 60;
    for (int d = 0; d < 16; d++) {
        out[RESPONSE_PREFIX_LEN + (size_t)d] = (uint8_t)HEX_DIGITS[(checksum >> shift) & 0x0fULL];
        shift -= 4;
    }
}

typedef struct conn_state {
    int fd;
    int epoll_out_armed;
    int peer_closed;
    size_t rlen;
    size_t wpos;
    size_t wlen;
    uint8_t rbuf[READ_BUF_CAP];
    uint8_t wbuf[WRITE_BUF_CAP];
} conn_state_t;

static void close_conn(int epfd, conn_state_t *c) {
    epoll_ctl(epfd, EPOLL_CTL_DEL, c->fd, NULL);
    close(c->fd);
    free(c);
}

static void compact_write_buf(conn_state_t *c) {
    if (c->wpos == 0) return;
    size_t rem = c->wlen - c->wpos;
    if (rem > 0) {
        memmove(c->wbuf, c->wbuf + c->wpos, rem);
    }
    c->wpos = 0;
    c->wlen = rem;
}

static int flush_write(int epfd, conn_state_t *c) {
    while (c->wpos < c->wlen) {
        ssize_t n = send(c->fd, c->wbuf + c->wpos, c->wlen - c->wpos, MSG_NOSIGNAL);
        if (n > 0) {
            c->wpos += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            compact_write_buf(c);
            if (!c->epoll_out_armed) {
                struct epoll_event ev;
                ev.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP;
                ev.data.ptr = c;
                if (epoll_ctl(epfd, EPOLL_CTL_MOD, c->fd, &ev) < 0) return -1;
                c->epoll_out_armed = 1;
            }
            return 0;
        } else {
            return -1;
        }
    }
    c->wpos = 0;
    c->wlen = 0;
    if (c->epoll_out_armed) {
        struct epoll_event ev;
        ev.events = EPOLLIN | EPOLLRDHUP;
        ev.data.ptr = c;
        if (epoll_ctl(epfd, EPOLL_CTL_MOD, c->fd, &ev) < 0) return -1;
        c->epoll_out_armed = 0;
    }
    return 0;
}

static int process_read(int epfd, conn_state_t *c) {
    for (;;) {
        if (c->rlen == READ_BUF_CAP) return -1;
        ssize_t n = recv(c->fd, c->rbuf + c->rlen, READ_BUF_CAP - c->rlen, 0);
        if (n > 0) {
            c->rlen += (size_t)n;
        } else if (n == 0) {
            c->peer_closed = 1;
            break;
        } else if (errno == EINTR) {
            continue;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
            break;
        } else {
            return -1;
        }

        while (c->rlen > 0) {
            uint32_t work_n = 0;
            size_t consumed = 0;
            enum parse_status st = parse_request(c->rbuf, c->rlen, &work_n, &consumed);
            if (st == PARSE_INCOMPLETE) break;
            if (st == PARSE_INVALID) {
                compact_write_buf(c);
                if (WRITE_BUF_CAP - c->wlen >= BAD_REQUEST_RESP_LEN) {
                    memcpy(c->wbuf + c->wlen, BAD_REQUEST_RESP, BAD_REQUEST_RESP_LEN);
                    c->wlen += BAD_REQUEST_RESP_LEN;
                    (void)flush_write(epfd, c);
                }
                return -1;
            }

            compact_write_buf(c);
            if (WRITE_BUF_CAP - c->wlen < RESPONSE_LEN) {
                if (flush_write(epfd, c) < 0) return -1;
                compact_write_buf(c);
                if (WRITE_BUF_CAP - c->wlen < RESPONSE_LEN) return -1;
            }

            uint64_t checksum = compute_work(work_n);
            format_response(checksum, c->wbuf + c->wlen);
            c->wlen += RESPONSE_LEN;

            size_t rem = c->rlen - consumed;
            if (rem > 0) {
                memmove(c->rbuf, c->rbuf + consumed, rem);
            }
            c->rlen = rem;
        }

        if (c->wlen > c->wpos) {
            if (flush_write(epfd, c) < 0) return -1;
        }
    }
    return 0;
}

typedef struct worker_arg {
    int listen_fd;
} worker_arg_t;

static void *worker_main(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    int listen_fd = wa->listen_fd;

    int epfd = epoll_create1(EPOLL_CLOEXEC);
    if (epfd < 0) return NULL;

    struct epoll_event lev;
    lev.events = EPOLLIN;
    lev.data.ptr = NULL; /* NULL sentinel identifies listen_fd */
    if (epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd, &lev) < 0) {
        close(epfd);
        return NULL;
    }

    struct epoll_event events[MAX_EVENTS];
    while (!g_stop) {
        int nfds = epoll_wait(epfd, events, MAX_EVENTS, 200);
        if (nfds < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < nfds; i++) {
            if (events[i].data.ptr == NULL) {
                for (;;) {
                    int cfd = accept4(listen_fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
                    if (cfd < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    set_tcp_nodelay(cfd);
                    (void)set_nonblocking(cfd);
                    conn_state_t *c = (conn_state_t *)calloc(1, sizeof(conn_state_t));
                    if (!c) {
                        close(cfd);
                        continue;
                    }
                    c->fd = cfd;
                    struct epoll_event cev;
                    cev.events = EPOLLIN | EPOLLRDHUP;
                    cev.data.ptr = c;
                    if (epoll_ctl(epfd, EPOLL_CTL_ADD, cfd, &cev) < 0) {
                        close(cfd);
                        free(c);
                    }
                }
            } else {
                conn_state_t *c = (conn_state_t *)events[i].data.ptr;
                uint32_t ev = events[i].events;
                if (ev & (EPOLLERR | EPOLLHUP)) {
                    close_conn(epfd, c);
                    continue;
                }
                if (ev & EPOLLOUT) {
                    if (flush_write(epfd, c) < 0) {
                        close_conn(epfd, c);
                        continue;
                    }
                }
                if (ev & EPOLLIN) {
                    if (process_read(epfd, c) < 0) {
                        close_conn(epfd, c);
                        continue;
                    }
                }
                if (ev & EPOLLRDHUP) {
                    c->peer_closed = 1;
                }
                if (c->peer_closed && c->wpos == c->wlen) {
                    close_conn(epfd, c);
                }
            }
        }
    }

    close(epfd);
    close(listen_fd);
    return NULL;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    worker_arg_t args[NUM_WORKERS];
    uint16_t port = 0;

    args[0].listen_fd = create_listener(0, &port);
    if (args[0].listen_fd < 0) {
        perror("create_listener[0]");
        return 1;
    }
    for (int i = 1; i < NUM_WORKERS; i++) {
        args[i].listen_fd = create_listener(port, NULL);
        if (args[i].listen_fd < 0) {
            perror("create_listener");
            return 1;
        }
    }

    pthread_t threads[NUM_WORKERS];
    for (int i = 1; i < NUM_WORKERS; i++) {
        if (pthread_create(&threads[i], NULL, worker_main, &args[i]) != 0) {
            perror("pthread_create");
            return 1;
        }
    }

    printf("READY %u\n", (unsigned)port);
    fflush(stdout);

    worker_main(&args[0]);

    for (int i = 1; i < NUM_WORKERS; i++) {
        pthread_join(threads[i], NULL);
    }
    return 0;
}
