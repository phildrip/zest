package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/bits"
	"net"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Fixed-size log-linear microsecond histogram:
// - Buckets [0..512): exact 1 us resolution for 0..511 us.
// - Buckets [512..1472): 15 power-of-2 octaves (512 us .. 16.77 s) with 64 linear sub-buckets each (~1.5% max width).
// - Bucket 1472: overflow (>= 16.77 s).
// - Padding: 6 uint64s align the struct to 1480 * 8 = 11,840 bytes (185 x 64-byte cache lines)
//   so adjacent per-connection/per-tier slots never share a CPU cache line across worker goroutines.
// Zero locks, zero allocations on the hot path.
const (
	linearBuckets = 512
	subBits       = 6
	subBuckets    = 1 << subBits
	octaves       = 15
	totalBuckets  = linearBuckets + octaves*subBuckets + 1

	defaultSeed uint64 = 0x9e3779b97f4a7c15
)

type latencyHist struct {
	counts [totalBuckets]uint64
	total  uint64
	_      [6]uint64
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

// workTier stores all precomputed request/response wire bytes and golden
// checksum metadata for one workload tier so worker loops perform zero
// allocations per request.
type workTier struct {
	weight       uint64
	cumWeight    uint64
	n            uint32
	checksumHex  string
	reqBytes     []byte
	expectedResp []byte
}

// newWorkTier constructs one workTier with its golden FNV-1a checksum and
// pre-formatted HTTP/1.1 keep-alive request and expected response byte slices.
// Why: pre-formatting once at setup keeps the hot request path purely slice-driven.
func newWorkTier(weight, cumWeight uint64, n uint32) workTier {
	golden := computeWork(n)
	checksumHex := fmt.Sprintf("%016x", golden)
	reqBytes := []byte(fmt.Sprintf("GET /work?n=%d HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n", n))
	expectedResp := []byte(fmt.Sprintf("HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n%s", checksumHex))
	return workTier{
		weight:       weight,
		cumWeight:    cumWeight,
		n:            n,
		checksumHex:  checksumHex,
		reqBytes:     reqBytes,
		expectedResp: expectedResp,
	}
}

// parseMixSpec parses a comma-separated "<weight>:<n>" mix specification (for
// example "90:64,9:2000,1:200000") into a flat contiguous slice of workTier
// entries and returns the cumulative total weight.
// Rejects empty, malformed, zero-weight, duplicate-n, or overflowing specs before dialing.
func parseMixSpec(spec string) ([]workTier, uint64, error) {
	if spec == "" {
		return nil, 0, fmt.Errorf("mix spec cannot be empty")
	}
	rawParts := strings.Split(spec, ",")
	tiers := make([]workTier, 0, len(rawParts))
	seenN := make(map[uint32]struct{}, len(rawParts))
	var cumWeight uint64

	for i, part := range rawParts {
		colon := strings.IndexByte(part, ':')
		if colon <= 0 || colon == len(part)-1 || strings.IndexByte(part[colon+1:], ':') != -1 {
			return nil, 0, fmt.Errorf("invalid mix tier[%d] %q: expected <weight>:<n>", i, part)
		}
		wStr := part[:colon]
		nStr := part[colon+1:]

		weight, err := strconv.ParseUint(wStr, 10, 64)
		if err != nil || weight == 0 {
			return nil, 0, fmt.Errorf("invalid weight in mix tier[%d] %q", i, part)
		}
		if cumWeight > math.MaxUint64-weight {
			return nil, 0, fmt.Errorf("cumulative weight overflow at mix tier[%d] %q", i, part)
		}
		cumWeight += weight

		nVal, err := strconv.ParseUint(nStr, 10, 32)
		if err != nil {
			return nil, 0, fmt.Errorf("invalid n in mix tier[%d] %q", i, part)
		}
		n32 := uint32(nVal)
		if _, dup := seenN[n32]; dup {
			return nil, 0, fmt.Errorf("duplicate n=%d in mix tier[%d] %q", n32, i, part)
		}
		seenN[n32] = struct{}{}
		tiers = append(tiers, newWorkTier(weight, cumWeight, n32))
	}

	return tiers, cumWeight, nil
}

// splitmix64 advances a 64-bit PRNG state in-place and returns a mixed u64.
// Why: fast, zero-allocation, deterministic per-connection randomness.
func splitmix64(state *uint64) uint64 {
	*state += 0x9e3779b97f4a7c15
	z := *state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// connSeed derives the deterministic initial splitmix64 state for connection idx.
// Why: isolates each connection's RNG stream with zero cross-thread sharing.
func connSeed(baseSeed uint64, idx int) uint64 {
	return baseSeed ^ (uint64(idx+1) * 0x9e3779b97f4a7c15)
}

// selectTier draws a weighted tier index from tiers using Lemire's division-free
// multiply-high reduction over totalWeight.
// How: uses a branch-friendly linear scan for <= 8 L1-resident tiers and
// falls back to inline binary search for larger tier counts.
func selectTier(tiers []workTier, totalWeight uint64, rngState *uint64) int {
	r, _ := bits.Mul64(splitmix64(rngState), totalWeight)
	if len(tiers) <= 8 {
		for i := range tiers {
			if r < tiers[i].cumWeight {
				return i
			}
		}
		return len(tiers) - 1
	}
	lo, hi := 0, len(tiers)-1
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if r < tiers[mid].cumWeight {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	return lo
}

// tierResultJSON reports per-tier throughput, percentiles, and verified checksum
// in --mix mode.
type tierResultJSON struct {
	N        uint32  `json:"n"`
	Weight   uint64  `json:"weight"`
	Requests uint64  `json:"requests"`
	P50Us    float64 `json:"p50_us"`
	P99Us    float64 `json:"p99_us"`
	P999Us   float64 `json:"p999_us"`
	Checksum string  `json:"checksum"`
}

// resultJSON is the JSON summary emitted to stdout by loadgen.
// Uniform --n runs omit Mix and Tiers to stay 100% backwards-compatible.
type resultJSON struct {
	Conns    int              `json:"conns"`
	ElapsedS float64          `json:"elapsed_s"`
	Requests uint64           `json:"requests"`
	RPS      float64          `json:"rps"`
	P50Us    float64          `json:"p50_us"`
	P99Us    float64          `json:"p99_us"`
	P999Us   float64          `json:"p999_us"`
	Errors   uint64           `json:"errors"`
	Checksum string           `json:"checksum"`
	Mix      string           `json:"mix,omitempty"`
	Tiers    []tierResultJSON `json:"tiers,omitempty"`
	FirstErr string           `json:"first_err,omitempty"`
}

// config captures validated loadgen execution parameters for main and unit tests.
type config struct {
	addr       string
	conns      int
	warmupMs   int
	durationMs int
	workN      uint32
	mixSpec    string
	seed       uint64
	procs      int
}

// runLoadgen dials all client connections, executes warmup + measurement phases,
// merges per-connection and per-tier histograms, and returns the summary.
// Why: separating execution from CLI flag parsing enables fast in-process TDD tests.
func runLoadgen(cfg config) (resultJSON, error) {
	if cfg.addr == "" {
		return resultJSON{}, fmt.Errorf("addr is required")
	}
	if cfg.conns <= 0 {
		return resultJSON{}, fmt.Errorf("conns must be > 0, got %d", cfg.conns)
	}
	if cfg.warmupMs < 0 {
		return resultJSON{}, fmt.Errorf("warmup-ms must be >= 0, got %d", cfg.warmupMs)
	}
	if cfg.durationMs <= 0 {
		return resultJSON{}, fmt.Errorf("duration-ms must be > 0, got %d", cfg.durationMs)
	}
	if cfg.procs > 0 {
		runtime.GOMAXPROCS(cfg.procs)
	}

	mixMode := cfg.mixSpec != ""
	var tiers []workTier
	var totalWeight uint64
	if mixMode {
		var err error
		tiers, totalWeight, err = parseMixSpec(cfg.mixSpec)
		if err != nil {
			return resultJSON{}, err
		}
	} else {
		tiers = []workTier{newWorkTier(1, 1, cfg.workN)}
		totalWeight = 1
	}

	maxRespLen := 0
	for i := range tiers {
		if len(tiers[i].expectedResp) > maxRespLen {
			maxRespLen = len(tiers[i].expectedResp)
		}
	}

	// Connect all clients in bounded parallel waves to avoid SYN backlog spikes on low-backlog kernels.
	rawConns := make([]net.Conn, cfg.conns)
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
	for i := 0; i < cfg.conns; i++ {
		dialWg.Add(1)
		sem <- struct{}{}
		go func(idx int) {
			defer dialWg.Done()
			defer func() { <-sem }()
			var c net.Conn
			var err error
			for attempt := 0; attempt < 10; attempt++ {
				c, err = dialer.Dial("tcp", cfg.addr)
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
	if errs := dialErrCount.Load(); errs > 0 {
		for _, c := range rawConns {
			if c != nil {
				_ = c.Close()
			}
		}
		res := resultJSON{
			Conns:    cfg.conns,
			Errors:   errs,
			Mix:      cfg.mixSpec,
			FirstErr: firstErr,
		}
		return res, fmt.Errorf("dial failed: %s", firstErr)
	}

	// Phase transitions: 0 = warmup, 1 = measure, 2 = stop.
	var phase atomic.Int32
	var errCount atomic.Uint64

	// Allocate one flat slice of cache-line-padded histograms across all connections:
	// histStride == len(tiers) (1 in uniform mode, T in --mix mode). Overall metrics
	// are aggregated post-run by merging the T per-tier histograms, avoiding a second
	// histogram write and an extra conns * 11.8 KB allocation on the hot path.
	histStride := len(tiers)
	hists := make([]latencyHist, cfg.conns*histStride)

	var workerWg sync.WaitGroup
	var startGate sync.WaitGroup
	startGate.Add(cfg.conns)
	goSignal := make(chan struct{})

	for i := 0; i < cfg.conns; i++ {
		workerWg.Add(1)
		go func(idx int, c net.Conn) {
			defer workerWg.Done()
			defer c.Close()
			respBuf := make([]byte, maxRespLen)
			connHists := hists[idx*histStride : (idx+1)*histStride]
			rng := connSeed(cfg.seed, idx)

			startGate.Done()
			<-goSignal

			for {
				p := phase.Load()
				if p == 2 {
					return
				}
				tierIdx := 0
				if mixMode {
					tierIdx = selectTier(tiers, totalWeight, &rng)
				}
				tier := &tiers[tierIdx]
				expected := tier.expectedResp
				buf := respBuf[:len(expected)]

				t0 := time.Now()
				if _, err := c.Write(tier.reqBytes); err != nil {
					if phase.Load() != 2 {
						errCount.Add(1)
						setFirstErr(fmt.Sprintf("write[%d]: %v", idx, err))
					}
					return
				}
				if _, err := io.ReadFull(c, buf); err != nil {
					if phase.Load() != 2 {
						errCount.Add(1)
						setFirstErr(fmt.Sprintf("read[%d]: %v", idx, err))
					}
					return
				}
				dt := time.Since(t0)
				if !bytes.Equal(buf, expected) {
					errCount.Add(1)
					setFirstErr(fmt.Sprintf("mismatch[%d] (n=%d): got %q want %q", idx, tier.n, string(buf), string(expected)))
					return
				}
				if p == 1 && phase.Load() == 1 {
					us := dt.Microseconds()
					if us < 0 {
						us = 0
					}
					connHists[tierIdx].recordUs(uint64(us))
				}
			}
		}(i, rawConns[i])
	}

	startGate.Wait()
	close(goSignal)

	if cfg.warmupMs > 0 {
		time.Sleep(time.Duration(cfg.warmupMs) * time.Millisecond)
	}
	measureStart := time.Now()
	phase.Store(1)
	time.Sleep(time.Duration(cfg.durationMs) * time.Millisecond)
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
	var overallChecksum string
	var tierResults []tierResultJSON

	if mixMode {
		mergedTiers := make([]latencyHist, len(tiers))
		for idx := 0; idx < cfg.conns; idx++ {
			base := idx * histStride
			for t := range tiers {
				mergedTiers[t].merge(&hists[base+t])
			}
		}
		tierResults = make([]tierResultJSON, len(tiers))
		tierChecksums := make([]string, len(tiers))
		for t := range tiers {
			th := &mergedTiers[t]
			merged.merge(th)
			// Only report the verified golden checksum when at least one request for this
			// tier actually completed and passed byte-exact verification.
			tierCS := ""
			overallSlot := "untested"
			if th.total > 0 {
				tierCS = tiers[t].checksumHex
				overallSlot = tierCS
			}
			tierChecksums[t] = overallSlot
			tierResults[t] = tierResultJSON{
				N:        tiers[t].n,
				Weight:   tiers[t].weight,
				Requests: th.total,
				P50Us:    th.percentileUs(0.50),
				P99Us:    th.percentileUs(0.99),
				P999Us:   th.percentileUs(0.999),
				Checksum: tierCS,
			}
		}
		overallChecksum = strings.Join(tierChecksums, ",")
	} else {
		for idx := 0; idx < cfg.conns; idx++ {
			merged.merge(&hists[idx])
		}
		if merged.total > 0 {
			overallChecksum = tiers[0].checksumHex
		}
	}

	errs := errCount.Load()
	rps := 0.0
	if elapsed > 0 {
		rps = float64(merged.total) / elapsed
	}
	res := resultJSON{
		Conns:    cfg.conns,
		ElapsedS: elapsed,
		Requests: merged.total,
		RPS:      rps,
		P50Us:    merged.percentileUs(0.50),
		P99Us:    merged.percentileUs(0.99),
		P999Us:   merged.percentileUs(0.999),
		Errors:   errs,
		Checksum: overallChecksum,
		Mix:      cfg.mixSpec,
		Tiers:    tierResults,
		FirstErr: firstErr,
	}
	return res, nil
}

// parseCLIArgs parses and validates loadgen CLI arguments into a config.
// Why: using an isolated FlagSet + Visit detects explicit empty --mix "" and
// mutually exclusive --mix / --n combinations while remaining unit-testable.
func parseCLIArgs(args []string, errOut io.Writer) (config, error) {
	fs := flag.NewFlagSet("loadgen", flag.ContinueOnError)
	fs.SetOutput(errOut)

	addr := fs.String("addr", "", "target host:port")
	conns := fs.Int("conns", 64, "concurrent keep-alive connections")
	warmupMs := fs.Int("warmup-ms", 1000, "warmup duration in ms")
	durationMs := fs.Int("duration-ms", 5000, "measurement duration in ms")
	workN := fs.Uint("n", 64, "work iterations parameter")
	mixSpec := fs.String("mix", "", "comma-separated weight:n tiers (e.g. 90:64,9:2000,1:200000)")
	seed := fs.Uint64("seed", defaultSeed, "PRNG seed for deterministic --mix tier selection")
	procs := fs.Int("procs", 4, "GOMAXPROCS for load generator")

	if err := fs.Parse(args); err != nil {
		return config{}, err
	}

	seen := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		seen[f.Name] = true
	})

	if seen["mix"] && *mixSpec == "" {
		return config{}, fmt.Errorf("--mix cannot be empty when specified")
	}
	if seen["mix"] && seen["n"] {
		return config{}, fmt.Errorf("--mix and --n are mutually exclusive")
	}
	if *addr == "" {
		return config{}, fmt.Errorf("--addr is required")
	}
	if *workN > math.MaxUint32 {
		return config{}, fmt.Errorf("--n exceeds u32 max: %d", *workN)
	}
	if *conns <= 0 {
		return config{}, fmt.Errorf("--conns must be > 0, got %d", *conns)
	}
	if *warmupMs < 0 {
		return config{}, fmt.Errorf("--warmup-ms must be >= 0, got %d", *warmupMs)
	}
	if *durationMs <= 0 {
		return config{}, fmt.Errorf("--duration-ms must be > 0, got %d", *durationMs)
	}

	return config{
		addr:       *addr,
		conns:      *conns,
		warmupMs:   *warmupMs,
		durationMs: *durationMs,
		workN:      uint32(*workN),
		mixSpec:    *mixSpec,
		seed:       *seed,
		procs:      *procs,
	}, nil
}

func main() {
	cfg, err := parseCLIArgs(os.Args[1:], os.Stderr)
	if err != nil {
		if err != flag.ErrHelp {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
		}
		os.Exit(2)
	}

	res, err := runLoadgen(cfg)
	if err != nil && res.Errors == 0 {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(2)
	}

	_ = json.NewEncoder(os.Stdout).Encode(res)
	if err != nil || res.Errors > 0 || res.Requests == 0 {
		os.Exit(1)
	}
}
