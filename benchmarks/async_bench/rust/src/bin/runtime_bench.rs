//! Rust (Tokio) in-process async runtime micro-benchmark suite.
//!
//! Runs a 4-worker Tokio multi-threaded runtime executing the exact same 3
//! workloads (`fanout_fanin`, `channel_ring`, `mutex_cancel_race`) and
//! producing bit-exact identical checksums.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Mutex};
use tokio::task::JoinSet;

const FANOUT_BATCHES: u64 = 50;
const FANOUT_TASKS_PER_BATCH: u64 = 1000;
const FANOUT_TOTAL_OPS: u64 = FANOUT_BATCHES * FANOUT_TASKS_PER_BATCH;

const RING_SIZE: usize = 64;
const RING_CHAN_CAP: usize = 16;
const RING_IN_FLIGHT: u64 = 8;
const RING_HOPS_PER_TOKEN: u64 = 25_000;
const RING_TOTAL_OPS: u64 = RING_IN_FLIGHT * RING_HOPS_PER_TOKEN;

const RACE_TASKS: u64 = 64;
const RACE_ROUNDS: u64 = 100;
const RACE_TOTAL_OPS: u64 = RACE_TASKS * RACE_ROUNDS;

#[inline(never)]
fn task_hash(batch: u64, idx: u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ batch.wrapping_mul(0x9e3779b97f4a7c15) ^ idx;
    let mut r: u64 = 0;
    while r < 8 {
        h = (h ^ r.wrapping_add(idx)).wrapping_mul(0x100000001b3);
        r += 1;
    }
    h
}

async fn run_fanout_fanin() -> u64 {
    let mut total_checksum: u64 = 0;
    for batch in 0..FANOUT_BATCHES {
        let mut set = JoinSet::new();
        for idx in 0..FANOUT_TASKS_PER_BATCH {
            set.spawn(async move { task_hash(batch, idx) });
        }
        let mut batch_sum: u64 = 0;
        while let Some(res) = set.join_next().await {
            batch_sum = batch_sum.wrapping_add(res.expect("task panicked"));
        }
        total_checksum = total_checksum.wrapping_add(batch_sum);
    }
    total_checksum
}

#[derive(Clone, Copy)]
struct RingToken {
    remaining: u64,
    value: u64,
}

async fn run_channel_ring() -> u64 {
    let mut senders = Vec::with_capacity(RING_SIZE);
    let mut receivers = Vec::with_capacity(RING_SIZE);
    for _ in 0..RING_SIZE {
        let (tx, rx) = mpsc::channel::<RingToken>(RING_CHAN_CAP);
        senders.push(tx);
        receivers.push(rx);
    }

    for k in 0..RING_IN_FLIGHT {
        senders[0]
            .send(RingToken {
                remaining: RING_HOPS_PER_TOKEN,
                value: 0xcbf29ce484222325 ^ (k + 1),
            })
            .await
            .expect("initial seed send");
    }

    let checksum = Arc::new(AtomicU64::new(0));
    let full_laps = RING_HOPS_PER_TOKEN / (RING_SIZE as u64);
    let final_node = (RING_HOPS_PER_TOKEN % (RING_SIZE as u64)) as usize;

    let mut set = JoinSet::new();
    for (node, mut rx) in receivers.into_iter().enumerate() {
        let tx = senders[(node + 1) % RING_SIZE].clone();
        let cs = Arc::clone(&checksum);
        let extra = if node <= final_node { 1 } else { 0 };
        let recv_count = RING_IN_FLIGHT * (full_laps + extra);
        let id_u64 = node as u64;
        set.spawn(async move {
            for _ in 0..recv_count {
                let tok = rx.recv().await.expect("ring channel closed early");
                if tok.remaining == 0 {
                    cs.fetch_add(tok.value, Ordering::Relaxed);
                } else {
                    let next_val = (tok.value ^ id_u64.wrapping_add(tok.remaining))
                        .wrapping_mul(0x100000001b3);
                    tx.send(RingToken {
                        remaining: tok.remaining - 1,
                        value: next_val,
                    })
                    .await
                    .expect("ring forward send");
                }
            }
        });
    }
    drop(senders);

    while let Some(res) = set.join_next().await {
        res.expect("ring task panicked");
    }
    checksum.load(Ordering::Acquire)
}

struct SharedState {
    ops: u64,
    checksum: u64,
}

#[inline(never)]
fn fast_race_work(task_id: u64, round: u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ task_id.wrapping_mul(0x9e3779b97f4a7c15) ^ round;
    let mut i: u64 = 0;
    while i < 16 {
        h = (h ^ i.wrapping_add(round)).wrapping_mul(0x100000001b3);
        i += 1;
    }
    h
}

async fn run_mutex_cancel_race() -> u64 {
    let state = Arc::new(Mutex::new(SharedState {
        ops: 0,
        checksum: 0,
    }));

    let mut set = JoinSet::new();
    for task_id in 0..RACE_TASKS {
        let st = Arc::clone(&state);
        set.spawn(async move {
            for r in 0..RACE_ROUNDS {
                let mut fast_h = tokio::spawn(async move { fast_race_work(task_id, r) });
                let mut slow_h = tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    0u64
                });
                let val = tokio::select! {
                    res = &mut fast_h => {
                        slow_h.abort();
                        let _ = slow_h.await;
                        res.expect("fast branch panicked")
                    }
                    res = &mut slow_h => {
                        fast_h.abort();
                        let _ = fast_h.await;
                        res.expect("slow branch panicked")
                    }
                };
                let mut guard = st.lock().await;
                guard.ops += 1;
                guard.checksum = guard.checksum.wrapping_add(val);
            }
        });
    }

    while let Some(res) = set.join_next().await {
        res.expect("race task panicked");
    }

    let guard = state.lock().await;
    guard.checksum ^ guard.ops.wrapping_mul(0x9e3779b97f4a7c15)
}

fn read_vmhwm_kib() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<u64>() {
                        return v;
                    }
                }
            }
        }
    }
    0
}

fn main() {
    let mut workload = String::from("all");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--workload" {
            workload = args.next().expect("missing --workload value");
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("build tokio runtime");

    rt.block_on(async move {
        if workload == "all" || workload == "fanout_fanin" {
            let t0 = Instant::now();
            let cs = run_fanout_fanin().await;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "WORKLOAD fanout_fanin ms={:.3} ops={} checksum=0x{:016x} vmhwm_kib={}",
                ms,
                FANOUT_TOTAL_OPS,
                cs,
                read_vmhwm_kib()
            );
        }
        if workload == "all" || workload == "channel_ring" {
            let t0 = Instant::now();
            let cs = run_channel_ring().await;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "WORKLOAD channel_ring ms={:.3} ops={} checksum=0x{:016x} vmhwm_kib={}",
                ms,
                RING_TOTAL_OPS,
                cs,
                read_vmhwm_kib()
            );
        }
        if workload == "all" || workload == "mutex_cancel_race" {
            let t0 = Instant::now();
            let cs = run_mutex_cancel_race().await;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "WORKLOAD mutex_cancel_race ms={:.3} ops={} checksum=0x{:016x} vmhwm_kib={}",
                ms,
                RACE_TOTAL_OPS,
                cs,
                read_vmhwm_kib()
            );
        }
    });
}
