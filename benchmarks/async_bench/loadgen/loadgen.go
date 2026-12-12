package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math/bits"
	"net"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// Fixed-size log-linear microsecond histogram:
// - Buckets [0..512): exact 1 us resolution for 0..511 us.
// - Buckets [512..1472): 15 power-of-2 octaves (512 us .. 16.77 s) with 64 linear sub-buckets each (~1.5% max width).
// - Bucket 1472: overflow (>= 16.77 s).
// Total: 1473 * 8 bytes = 11.8 KB per connection (zero locks, zero allocations on hot path).
const (
	linearBuckets = 512
	subBits       = 6
	subBuckets    = 1 << subBits
	octaves       = 15
	totalBuckets  = linearBuckets + octaves*subBuckets + 1
)

type latencyHist struct {
	counts [totalBuckets]uint64
	total  uint64
}

func (h *latencyHist) recordUs(us uint64) {
	h.total++
	if us < linearBuckets {
		h.counts[us]++
		return
	}
	// us >= 512 => bitLen >= 10, octave = bitLen - 10 (0 for [512, 1024), 1 for [1024, 2048), ...).
	octave := bits.Len64(us) - 10
	if octave >= octaves {
		h.counts[totalBuckets-1]++
		return
	}
	shift := uint(octave + 9 - subBits)
	sub := (us >> shift) & (subBuckets - 1)
	h.counts[linearBuckets+octave*subBuckets+int(sub)]++
}

func (h *latencyHist) merge(other *latencyHist) {
	h.total += other.total
	for i := range h.counts {
		h.counts[i] += other.counts[i]
	}
}

func bucketUpperUs(idx int) float64 {
	if idx < linearBuckets {
		return float64(idx + 1)
	}
	if idx >= totalBuckets-1 {
		return float64(uint64(1) << (9 + octaves))
	}
	rel := idx - linearBuckets
	octave := rel / subBuckets
	sub := rel % subBuckets
	base := uint64(1) << uint(9+octave)
	step := uint64(1) << uint(octave+9-subBits)
	return float64(base + uint64(sub+1)*step)
}

func (h *latencyHist) percentileUs(p float64) float64 {
	if h.total == 0 {
		return 0
	}
	target := uint64(float64(h.total) * p)
	if target == 0 {
		target = 1
	}
	var acc uint64
	for i, c := range h.counts {
		acc += c
		if acc >= target {
			return bucketUpperUs(i)
		}
	}
	return bucketUpperUs(totalBuckets - 1)
}

func computeWork(n uint32) uint64 {
	var h uint64 = 0xcbf29ce484222325
	for i := uint64(0); i < uint64(n); i++ {
		h = (h ^ (i*0x9e3779b97f4a7c15 + 0x517cc1b727220a95)) * 0x100000001b3
	}
	return h
}

type resultJSON struct {
	Conns    int     `json:"conns"`
	ElapsedS float64 `json:"elapsed_s"`
	Requests uint64  `json:"requests"`
	RPS      float64 `json:"rps"`
	P50Us    float64 `json:"p50_us"`
	P99Us    float64 `json:"p99_us"`
	P999Us   float64 `json:"p999_us"`
	Errors   uint64  `json:"errors"`
	Checksum string  `json:"checksum"`
	FirstErr string  `json:"first_err,omitempty"`
}

func main() {
	addr := flag.String("addr", "", "target host:port")
	conns := flag.Int("conns", 64, "concurrent keep-alive connections")
	warmupMs := flag.Int("warmup-ms", 1000, "warmup duration in ms")
	durationMs := flag.Int("duration-ms", 5000, "measurement duration in ms")
	workN := flag.Uint("n", 64, "work iterations parameter")
	procs := flag.Int("procs", 4, "GOMAXPROCS for load generator")
	flag.Parse()

	if *addr == "" {
		fmt.Fprintln(os.Stderr, "error: --addr is required")
		os.Exit(2)
	}
	runtime.GOMAXPROCS(*procs)

	n := uint32(*workN)
	golden := computeWork(n)
	checksumHex := fmt.Sprintf("%016x", golden)
	reqBytes := []byte(fmt.Sprintf("GET /work?n=%d HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n", n))
	expectedResp := []byte(fmt.Sprintf("HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n%s", checksumHex))

	// Connect all clients in bounded parallel waves to avoid SYN backlog spikes on low-backlog kernels.
	rawConns := make([]net.Conn, *conns)
	var dialWg sync.WaitGroup
	sem := make(chan struct{}, 64)
	var dialErrCount atomic.Uint64
	var firstErrMu sync.Mutex
	firstErr := ""
	setFirstErr := func(msg string) {
		firstErrMu.Lock()
		if firstErr == "" {
			firstErr = msg
		}
		firstErrMu.Unlock()
	}

	dialer := net.Dialer{Timeout: 10 * time.Second}
	for i := 0; i < *conns; i++ {
		dialWg.Add(1)
		sem <- struct{}{}
		go func(idx int) {
			defer dialWg.Done()
			defer func() { <-sem }()
			var c net.Conn
			var err error
			for attempt := 0; attempt < 10; attempt++ {
				c, err = dialer.Dial("tcp", *addr)
				if err == nil {
					break
				}
				time.Sleep(time.Duration(10*(attempt+1)) * time.Millisecond)
			}
			if err != nil {
				dialErrCount.Add(1)
				setFirstErr(fmt.Sprintf("dial[%d]: %v", idx, err))
				return
			}
			if tc, ok := c.(*net.TCPConn); ok {
				_ = tc.SetNoDelay(true)
			}
			rawConns[idx] = c
		}(i)
	}
	dialWg.Wait()
	if dialErrCount.Load() > 0 {
		res := resultJSON{
			Conns:    *conns,
			Errors:   dialErrCount.Load(),
			Checksum: checksumHex,
			FirstErr: firstErr,
		}
		_ = json.NewEncoder(os.Stdout).Encode(res)
		os.Exit(1)
	}

	// Phase transitions: 0 = warmup, 1 = measure, 2 = stop.
	var phase atomic.Int32
	var errCount atomic.Uint64
	hists := make([]latencyHist, *conns)

	var workerWg sync.WaitGroup
	var startGate sync.WaitGroup
	startGate.Add(*conns)
	goSignal := make(chan struct{})

	for i := 0; i < *conns; i++ {
		workerWg.Add(1)
		go func(idx int, c net.Conn) {
			defer workerWg.Done()
			defer c.Close()
			respBuf := make([]byte, len(expectedResp))
			hist := &hists[idx]

			startGate.Done()
			<-goSignal

			for {
				p := phase.Load()
				if p == 2 {
					return
				}
				t0 := time.Now()
				if _, err := c.Write(reqBytes); err != nil {
					if phase.Load() != 2 {
						errCount.Add(1)
						setFirstErr(fmt.Sprintf("write[%d]: %v", idx, err))
					}
					return
				}
				if _, err := io.ReadFull(c, respBuf); err != nil {
					if phase.Load() != 2 {
						errCount.Add(1)
						setFirstErr(fmt.Sprintf("read[%d]: %v", idx, err))
					}
					return
				}
				dt := time.Since(t0)
				if !bytes.Equal(respBuf, expectedResp) {
					errCount.Add(1)
					setFirstErr(fmt.Sprintf("mismatch[%d]: got %q want %q", idx, string(respBuf), string(expectedResp)))
					return
				}
				if p == 1 && phase.Load() == 1 {
					us := dt.Microseconds()
					if us < 0 {
						us = 0
					}
					hist.recordUs(uint64(us))
				}
			}
		}(i, rawConns[i])
	}

	startGate.Wait()
	close(goSignal)

	if *warmupMs > 0 {
		time.Sleep(time.Duration(*warmupMs) * time.Millisecond)
	}
	measureStart := time.Now()
	phase.Store(1)
	time.Sleep(time.Duration(*durationMs) * time.Millisecond)
	phase.Store(2)
	elapsed := time.Since(measureStart).Seconds()

	// Set a short read deadline to unblock any worker stuck waiting on a slow peer during shutdown.
	deadline := time.Now().Add(2 * time.Second)
	for _, c := range rawConns {
		if c != nil {
			_ = c.SetDeadline(deadline)
		}
	}
	workerWg.Wait()

	var merged latencyHist
	for i := range hists {
		merged.merge(&hists[i])
	}

	errs := errCount.Load()
	rps := 0.0
	if elapsed > 0 {
		rps = float64(merged.total) / elapsed
	}
	res := resultJSON{
		Conns:    *conns,
		ElapsedS: elapsed,
		Requests: merged.total,
		RPS:      rps,
		P50Us:    merged.percentileUs(0.50),
		P99Us:    merged.percentileUs(0.99),
		P999Us:   merged.percentileUs(0.999),
		Errors:   errs,
		Checksum: checksumHex,
		FirstErr: firstErr,
	}
	_ = json.NewEncoder(os.Stdout).Encode(res)
	if errs > 0 || merged.total == 0 {
		os.Exit(1)
	}
}
