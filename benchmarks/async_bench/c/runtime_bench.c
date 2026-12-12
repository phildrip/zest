/*
 * Pure C 4-worker pthreads in-process async runtime micro-benchmark suite.
 *
 * Executes the exact same 3 workloads (`fanout_fanin`, `channel_ring`,
 * `mutex_cancel_race`) with bit-exact identical u64 checksums:
 *   1. fanout_fanin: 4-worker pthread pool running 50 batches x 1,000 tasks.
 *   2. channel_ring: 64 pthreads communicating over 64 bounded mutex+condvar
 *      ring buffers (cap 16), passing 200,000 token hops.
 *   3. mutex_cancel_race: 64 pthreads racing a fast compute branch against a
 *      cancelable 10s pthread_cond_timedwait branch (canceling & joining the
 *      loser before continuing), then updating shared state under pthread_mutex.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define POOL_WORKERS 4

#define FANOUT_BATCHES 50ULL
#define FANOUT_TASKS_PER_BATCH 1000ULL
#define FANOUT_TOTAL_OPS (FANOUT_BATCHES * FANOUT_TASKS_PER_BATCH)

#define RING_SIZE 64
#define RING_CHAN_CAP 16
#define RING_IN_FLIGHT 8ULL
#define RING_HOPS_PER_TOKEN 25000ULL
#define RING_TOTAL_OPS (RING_IN_FLIGHT * RING_HOPS_PER_TOKEN)

#define RACE_TASKS 64
#define RACE_ROUNDS 100ULL
#define RACE_TOTAL_OPS ((uint64_t)RACE_TASKS * RACE_ROUNDS)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void check_pthread_create(int rc, const char *ctx) {
    if (rc != 0) {
        fprintf(stderr, "pthread_create failed (%s): %s\n", ctx, strerror(rc));
        exit(1);
    }
}

/* ---------------- Workload 1: Structured Fan-Out / Fan-In ---------------- */

__attribute__((noinline)) static uint64_t task_hash(uint64_t batch, uint64_t idx) {
    uint64_t h = 0xcbf29ce484222325ULL ^ (batch * 0x9e3779b97f4a7c15ULL) ^ idx;
    for (uint64_t r = 0; r < 8; r++) {
        h = (h ^ (r + idx)) * 0x100000001b3ULL;
    }
    return h;
}

typedef void (*pool_fn_t)(void *);

typedef struct pool_item {
    pool_fn_t fn;
    void *arg;
} pool_item_t;

typedef struct fanout_pool {
    pthread_mutex_t mu;
    pthread_cond_t work_cv;
    pthread_cond_t space_cv;
    pthread_cond_t done_cv;
    pool_item_t queue[FANOUT_TASKS_PER_BATCH];
    size_t head;
    size_t count;
    size_t pending;
    int shutdown;
    pthread_t threads[POOL_WORKERS];
} fanout_pool_t;

static void *fanout_worker_fn(void *arg) {
    fanout_pool_t *pool = (fanout_pool_t *)arg;
    for (;;) {
        pthread_mutex_lock(&pool->mu);
        while (pool->count == 0 && !pool->shutdown) {
            pthread_cond_wait(&pool->work_cv, &pool->mu);
        }
        if (pool->shutdown && pool->count == 0) {
            pthread_mutex_unlock(&pool->mu);
            return NULL;
        }
        pool_item_t item = pool->queue[pool->head];
        pool->head = (pool->head + 1) % FANOUT_TASKS_PER_BATCH;
        pool->count--;
        pthread_cond_signal(&pool->space_cv);
        pthread_mutex_unlock(&pool->mu);

        item.fn(item.arg);

        pthread_mutex_lock(&pool->mu);
        pool->pending--;
        if (pool->pending == 0) {
            pthread_cond_signal(&pool->done_cv);
        }
        pthread_mutex_unlock(&pool->mu);
    }
}

static void pool_submit(fanout_pool_t *pool, pool_fn_t fn, void *arg) {
    pthread_mutex_lock(&pool->mu);
    while (pool->count == FANOUT_TASKS_PER_BATCH) {
        pthread_cond_wait(&pool->space_cv, &pool->mu);
    }
    size_t tail = (pool->head + pool->count) % FANOUT_TASKS_PER_BATCH;
    pool->queue[tail].fn = fn;
    pool->queue[tail].arg = arg;
    pool->count++;
    pool->pending++;
    pthread_cond_signal(&pool->work_cv);
    pthread_mutex_unlock(&pool->mu);
}

static void pool_wait(fanout_pool_t *pool) {
    pthread_mutex_lock(&pool->mu);
    while (pool->pending > 0) {
        pthread_cond_wait(&pool->done_cv, &pool->mu);
    }
    pthread_mutex_unlock(&pool->mu);
}

typedef struct fanout_task_arg {
    uint64_t batch;
    uint64_t idx;
    _Atomic uint64_t *batch_acc;
} fanout_task_arg_t;

static void fanout_task_exec(void *arg) {
    fanout_task_arg_t *ta = (fanout_task_arg_t *)arg;
    uint64_t h = task_hash(ta->batch, ta->idx);
    atomic_fetch_add_explicit(ta->batch_acc, h, memory_order_relaxed);
}

static uint64_t run_fanout_fanin(void) {
    fanout_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    pthread_mutex_init(&pool.mu, NULL);
    pthread_cond_init(&pool.work_cv, NULL);
    pthread_cond_init(&pool.space_cv, NULL);
    pthread_cond_init(&pool.done_cv, NULL);

    for (int i = 0; i < POOL_WORKERS; i++) {
        check_pthread_create(pthread_create(&pool.threads[i], NULL, fanout_worker_fn, &pool), "fanout_pool");
    }

    fanout_task_arg_t task_args[FANOUT_TASKS_PER_BATCH];
    uint64_t total_checksum = 0;
    for (uint64_t batch = 0; batch < FANOUT_BATCHES; batch++) {
        _Atomic uint64_t batch_acc = 0;
        for (uint64_t idx = 0; idx < FANOUT_TASKS_PER_BATCH; idx++) {
            task_args[idx].batch = batch;
            task_args[idx].idx = idx;
            task_args[idx].batch_acc = &batch_acc;
            pool_submit(&pool, fanout_task_exec, &task_args[idx]);
        }
        pool_wait(&pool);
        total_checksum += atomic_load_explicit(&batch_acc, memory_order_acquire);
    }

    pthread_mutex_lock(&pool.mu);
    pool.shutdown = 1;
    pthread_cond_broadcast(&pool.work_cv);
    pthread_mutex_unlock(&pool.mu);
    for (int i = 0; i < POOL_WORKERS; i++) {
        pthread_join(pool.threads[i], NULL);
    }
    pthread_cond_destroy(&pool.done_cv);
    pthread_cond_destroy(&pool.space_cv);
    pthread_cond_destroy(&pool.work_cv);
    pthread_mutex_destroy(&pool.mu);
    return total_checksum;
}

/* ---------------- Workload 2: Bounded Channel Ring ---------------- */

typedef struct ring_token {
    uint64_t remaining;
    uint64_t value;
} ring_token_t;

typedef struct bounded_chan {
    pthread_mutex_t mu;
    pthread_cond_t not_empty;
    pthread_cond_t not_full;
    ring_token_t buf[RING_CHAN_CAP];
    size_t head;
    size_t count;
} bounded_chan_t;

static void chan_init(bounded_chan_t *ch) {
    memset(ch, 0, sizeof(*ch));
    pthread_mutex_init(&ch->mu, NULL);
    pthread_cond_init(&ch->not_empty, NULL);
    pthread_cond_init(&ch->not_full, NULL);
}

static void chan_destroy(bounded_chan_t *ch) {
    pthread_cond_destroy(&ch->not_full);
    pthread_cond_destroy(&ch->not_empty);
    pthread_mutex_destroy(&ch->mu);
}

static void chan_put(bounded_chan_t *ch, ring_token_t tok) {
    pthread_mutex_lock(&ch->mu);
    while (ch->count == RING_CHAN_CAP) {
        pthread_cond_wait(&ch->not_full, &ch->mu);
    }
    size_t idx = (ch->head + ch->count) % RING_CHAN_CAP;
    ch->buf[idx] = tok;
    ch->count++;
    pthread_cond_signal(&ch->not_empty);
    pthread_mutex_unlock(&ch->mu);
}

static ring_token_t chan_get(bounded_chan_t *ch) {
    pthread_mutex_lock(&ch->mu);
    while (ch->count == 0) {
        pthread_cond_wait(&ch->not_empty, &ch->mu);
    }
    ring_token_t tok = ch->buf[ch->head];
    ch->head = (ch->head + 1) % RING_CHAN_CAP;
    ch->count--;
    pthread_cond_signal(&ch->not_full);
    pthread_mutex_unlock(&ch->mu);
    return tok;
}

typedef struct ring_worker_arg {
    size_t node_id;
    uint64_t recv_count;
    bounded_chan_t *rx;
    bounded_chan_t *tx;
    _Atomic uint64_t *checksum;
} ring_worker_arg_t;

static void *ring_worker_fn(void *arg) {
    ring_worker_arg_t *wa = (ring_worker_arg_t *)arg;
    uint64_t id_u64 = (uint64_t)wa->node_id;
    for (uint64_t c = 0; c < wa->recv_count; c++) {
        ring_token_t tok = chan_get(wa->rx);
        if (tok.remaining == 0) {
            atomic_fetch_add_explicit(wa->checksum, tok.value, memory_order_relaxed);
        } else {
            uint64_t next_val = (tok.value ^ (id_u64 + tok.remaining)) * 0x100000001b3ULL;
            ring_token_t out = { .remaining = tok.remaining - 1, .value = next_val };
            chan_put(wa->tx, out);
        }
    }
    return NULL;
}

static uint64_t run_channel_ring(void) {
    bounded_chan_t chans[RING_SIZE];
    for (size_t i = 0; i < RING_SIZE; i++) {
        chan_init(&chans[i]);
    }
    for (uint64_t k = 0; k < RING_IN_FLIGHT; k++) {
        ring_token_t tok = {
            .remaining = RING_HOPS_PER_TOKEN,
            .value = 0xcbf29ce484222325ULL ^ (k + 1),
        };
        chan_put(&chans[0], tok);
    }

    _Atomic uint64_t checksum = 0;
    uint64_t full_laps = RING_HOPS_PER_TOKEN / (uint64_t)RING_SIZE;
    size_t final_node = (size_t)(RING_HOPS_PER_TOKEN % (uint64_t)RING_SIZE);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64 * 1024);

    pthread_t threads[RING_SIZE];
    ring_worker_arg_t args[RING_SIZE];
    for (size_t node = 0; node < RING_SIZE; node++) {
        uint64_t extra = (node <= final_node) ? 1ULL : 0ULL;
        args[node].node_id = node;
        args[node].recv_count = RING_IN_FLIGHT * (full_laps + extra);
        args[node].rx = &chans[node];
        args[node].tx = &chans[(node + 1) % RING_SIZE];
        args[node].checksum = &checksum;
        check_pthread_create(pthread_create(&threads[node], &attr, ring_worker_fn, &args[node]), "ring_worker");
    }
    for (size_t node = 0; node < RING_SIZE; node++) {
        pthread_join(threads[node], NULL);
    }
    pthread_attr_destroy(&attr);
    for (size_t i = 0; i < RING_SIZE; i++) {
        chan_destroy(&chans[i]);
    }
    return atomic_load_explicit(&checksum, memory_order_acquire);
}

/* ---------------- Workload 3: Contended Mutex + Cancellation Race ---------------- */

__attribute__((noinline)) static uint64_t fast_race_work(uint64_t task_id, uint64_t round) {
    uint64_t h = 0xcbf29ce484222325ULL ^ (task_id * 0x9e3779b97f4a7c15ULL) ^ round;
    for (uint64_t i = 0; i < 16; i++) {
        h = (h ^ (i + round)) * 0x100000001b3ULL;
    }
    return h;
}

typedef struct shared_state {
    pthread_mutex_t mu;
    uint64_t ops;
    uint64_t checksum;
} shared_state_t;

typedef struct race_ctx {
    pthread_mutex_t mu;
    pthread_cond_t done_cv;
    pthread_cond_t cancel_cv;
    int done;
    int winner; /* 1 = fast, 2 = slow */
    int canceled;
    uint64_t result;
    uint64_t task_id;
    uint64_t round;
} race_ctx_t;

static void *race_fast_fn(void *arg) {
    race_ctx_t *rc = (race_ctx_t *)arg;
    uint64_t v = fast_race_work(rc->task_id, rc->round);
    pthread_mutex_lock(&rc->mu);
    if (!rc->done) {
        rc->done = 1;
        rc->winner = 1;
        rc->result = v;
        pthread_cond_signal(&rc->done_cv);
    }
    pthread_mutex_unlock(&rc->mu);
    return NULL;
}

static void *race_slow_fn(void *arg) {
    race_ctx_t *rc = (race_ctx_t *)arg;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    ts.tv_sec += 10;

    pthread_mutex_lock(&rc->mu);
    while (!rc->canceled) {
        int err = pthread_cond_timedwait(&rc->cancel_cv, &rc->mu, &ts);
        if (err == ETIMEDOUT) {
            if (!rc->done) {
                rc->done = 1;
                rc->winner = 2;
                rc->result = 0;
                pthread_cond_signal(&rc->done_cv);
            }
            break;
        }
    }
    pthread_mutex_unlock(&rc->mu);
    return NULL;
}

typedef struct race_worker_arg {
    uint64_t task_id;
    shared_state_t *state;
} race_worker_arg_t;

static void *race_worker_fn(void *arg) {
    race_worker_arg_t *wa = (race_worker_arg_t *)arg;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64 * 1024);

    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);

    for (uint64_t r = 0; r < RACE_ROUNDS; r++) {
        race_ctx_t rc;
        memset(&rc, 0, sizeof(rc));
        pthread_mutex_init(&rc.mu, NULL);
        pthread_cond_init(&rc.done_cv, &cattr);
        pthread_cond_init(&rc.cancel_cv, &cattr);
        rc.task_id = wa->task_id;
        rc.round = r;

        pthread_t tf, ts;
        check_pthread_create(pthread_create(&tf, &attr, race_fast_fn, &rc), "race_fast");
        check_pthread_create(pthread_create(&ts, &attr, race_slow_fn, &rc), "race_slow");

        pthread_mutex_lock(&rc.mu);
        while (!rc.done) {
            pthread_cond_wait(&rc.done_cv, &rc.mu);
        }
        uint64_t val = rc.result;
        rc.canceled = 1;
        pthread_cond_signal(&rc.cancel_cv);
        pthread_mutex_unlock(&rc.mu);

        /* Structured cancellation: join BOTH branches before returning. */
        pthread_join(tf, NULL);
        pthread_join(ts, NULL);
        pthread_cond_destroy(&rc.cancel_cv);
        pthread_cond_destroy(&rc.done_cv);
        pthread_mutex_destroy(&rc.mu);

        pthread_mutex_lock(&wa->state->mu);
        wa->state->ops++;
        wa->state->checksum += val;
        pthread_mutex_unlock(&wa->state->mu);
    }

    pthread_condattr_destroy(&cattr);
    pthread_attr_destroy(&attr);
    return NULL;
}

static uint64_t run_mutex_cancel_race(void) {
    shared_state_t state;
    memset(&state, 0, sizeof(state));
    pthread_mutex_init(&state.mu, NULL);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64 * 1024);

    pthread_t threads[RACE_TASKS];
    race_worker_arg_t args[RACE_TASKS];
    for (int t = 0; t < RACE_TASKS; t++) {
        args[t].task_id = (uint64_t)t;
        args[t].state = &state;
        check_pthread_create(pthread_create(&threads[t], &attr, race_worker_fn, &args[t]), "race_worker");
    }
    for (int t = 0; t < RACE_TASKS; t++) {
        pthread_join(threads[t], NULL);
    }
    pthread_attr_destroy(&attr);
    pthread_mutex_destroy(&state.mu);

    return state.checksum ^ (state.ops * 0x9e3779b97f4a7c15ULL);
}

static unsigned long long read_vmhwm_kib(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long val = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            if (sscanf(line + 6, "%llu", &val) == 1) {
                break;
            }
        }
    }
    fclose(f);
    return val;
}

int main(int argc, char **argv) {
    const char *workload = "all";
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--workload") == 0) {
            workload = argv[i + 1];
        }
    }

    if (strcmp(workload, "all") == 0 || strcmp(workload, "fanout_fanin") == 0) {
        double t0 = now_ms();
        uint64_t cs = run_fanout_fanin();
        double ms = now_ms() - t0;
        printf("WORKLOAD fanout_fanin ms=%.3f ops=%llu checksum=0x%016llx vmhwm_kib=%llu\n",
               ms, (unsigned long long)FANOUT_TOTAL_OPS, (unsigned long long)cs, read_vmhwm_kib());
    }
    if (strcmp(workload, "all") == 0 || strcmp(workload, "channel_ring") == 0) {
        double t0 = now_ms();
        uint64_t cs = run_channel_ring();
        double ms = now_ms() - t0;
        printf("WORKLOAD channel_ring ms=%.3f ops=%llu checksum=0x%016llx vmhwm_kib=%llu\n",
               ms, (unsigned long long)RING_TOTAL_OPS, (unsigned long long)cs, read_vmhwm_kib());
    }
    if (strcmp(workload, "all") == 0 || strcmp(workload, "mutex_cancel_race") == 0) {
        double t0 = now_ms();
        uint64_t cs = run_mutex_cancel_race();
        double ms = now_ms() - t0;
        printf("WORKLOAD mutex_cancel_race ms=%.3f ops=%llu checksum=0x%016llx vmhwm_kib=%llu\n",
               ms, (unsigned long long)RACE_TOTAL_OPS, (unsigned long long)cs, read_vmhwm_kib());
    }
    fflush(stdout);
    return 0;
}
