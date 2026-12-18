package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"strconv"
	"strings"
	"sync"
	"testing"
	"unsafe"
)

func TestParseMixSpecValid(t *testing.T) {
	tiers, totalWeight, err := parseMixSpec("90:64,9:2000,1:200000")
	if err != nil {
		t.Fatalf("parseMixSpec returned unexpected error: %v", err)
	}
	if totalWeight != 100 {
		t.Fatalf("totalWeight = %d, want 100", totalWeight)
	}
	if len(tiers) != 3 {
		t.Fatalf("len(tiers) = %d, want 3", len(tiers))
	}

	want := []struct {
		weight    uint64
		cumWeight uint64
		n         uint32
	}{
		{90, 90, 64},
		{9, 99, 2000},
		{1, 100, 200000},
	}
	for i, w := range want {
		got := tiers[i]
		if got.weight != w.weight || got.cumWeight != w.cumWeight || got.n != w.n {
			t.Fatalf("tier[%d] = {weight:%d cum:%d n:%d}, want %+v", i, got.weight, got.cumWeight, got.n, w)
		}
		wantHex := fmt.Sprintf("%016x", computeWork(w.n))
		if got.checksumHex != wantHex {
			t.Fatalf("tier[%d].checksumHex = %q, want %q", i, got.checksumHex, wantHex)
		}
		wantReq := fmt.Sprintf("GET /work?n=%d HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n", w.n)
		if string(got.reqBytes) != wantReq {
			t.Fatalf("tier[%d].reqBytes = %q, want %q", i, string(got.reqBytes), wantReq)
		}
		wantResp := fmt.Sprintf("HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n%s", wantHex)
		if string(got.expectedResp) != wantResp {
			t.Fatalf("tier[%d].expectedResp = %q, want %q", i, string(got.expectedResp), wantResp)
		}
	}
}

func TestParseMixSpecSingleTier(t *testing.T) {
	tiers, totalWeight, err := parseMixSpec("1:64")
	if err != nil {
		t.Fatalf("parseMixSpec returned unexpected error: %v", err)
	}
	if totalWeight != 1 || len(tiers) != 1 {
		t.Fatalf("got len=%d totalWeight=%d, want len=1 totalWeight=1", len(tiers), totalWeight)
	}
	if tiers[0].weight != 1 || tiers[0].cumWeight != 1 || tiers[0].n != 64 {
		t.Fatalf("unexpected tier: %+v", tiers[0])
	}
}

func TestParseMixSpecInvalid(t *testing.T) {
	cases := []string{
		"",
		",",
		"90:64,",
		",90:64",
		"90",
		"90:64:1",
		"0:64",
		"90:64,0:2000",
		"-1:64",
		"1:-5",
		"abc:64",
		"10:xyz",
		"1:4294967296",
		"18446744073709551616:64",
		"18446744073709551615:64,1:2000",
		"50:64,50:64",
		"10:64,20:2000,30:64",
	}
	for _, spec := range cases {
		if _, _, err := parseMixSpec(spec); err == nil {
			t.Errorf("parseMixSpec(%q) succeeded, expected error", spec)
		}
	}
}

func TestDeterministicTierSelection(t *testing.T) {
	tiers, totalWeight, err := parseMixSpec("90:64,9:2000,1:200000")
	if err != nil {
		t.Fatalf("parseMixSpec failed: %v", err)
	}

	const draws = 10000
	counts := make([]int, len(tiers))
	rng0 := connSeed(defaultSeed, 0)
	seq0 := make([]int, 100)
	for i := 0; i < draws; i++ {
		idx := selectTier(tiers, totalWeight, &rng0)
		counts[idx]++
		if i < len(seq0) {
			seq0[i] = idx
		}
	}

	if counts[0]+counts[1]+counts[2] != draws {
		t.Fatalf("counts sum = %d, want %d", counts[0]+counts[1]+counts[2], draws)
	}
	// Expected: 9000, 900, 100; generous >6 sigma tolerances to guarantee non-flakiness.
	if counts[0] < 8750 || counts[0] > 9250 {
		t.Fatalf("tier 0 count = %d, want within [8750, 9250]", counts[0])
	}
	if counts[1] < 750 || counts[1] > 1050 {
		t.Fatalf("tier 1 count = %d, want within [750, 1050]", counts[1])
	}
	if counts[2] < 50 || counts[2] > 160 {
		t.Fatalf("tier 2 count = %d, want within [50, 160]", counts[2])
	}

	// Reproducibility: identical seed + conn idx yields exact same sequence.
	rng0Repeat := connSeed(defaultSeed, 0)
	for i := 0; i < len(seq0); i++ {
		if got := selectTier(tiers, totalWeight, &rng0Repeat); got != seq0[i] {
			t.Fatalf("draw[%d] = %d, want %d (non-deterministic)", i, got, seq0[i])
		}
	}

	// Connection diversity: conn idx=1 produces a distinct sequence from idx=0.
	rng1 := connSeed(defaultSeed, 1)
	same := 0
	for i := 0; i < len(seq0); i++ {
		if selectTier(tiers, totalWeight, &rng1) == seq0[i] {
			same++
		}
	}
	if same == len(seq0) {
		t.Fatalf("connection 0 and connection 1 produced identical 100-draw sequences")
	}
}

func TestSelectTierBinarySearchManyTiers(t *testing.T) {
	// 12 tiers exercises the >8 binary search path in selectTier.
	var parts []string
	for i := 1; i <= 12; i++ {
		parts = append(parts, fmt.Sprintf("1:%d", i*10))
	}
	tiers, totalWeight, err := parseMixSpec(strings.Join(parts, ","))
	if err != nil {
		t.Fatalf("parseMixSpec failed: %v", err)
	}
	if totalWeight != 12 || len(tiers) != 12 {
		t.Fatalf("unexpected totalWeight=%d len=%d", totalWeight, len(tiers))
	}
	seen := make([]int, 12)
	rng := connSeed(defaultSeed, 3)
	for i := 0; i < 1200; i++ {
		idx := selectTier(tiers, totalWeight, &rng)
		if idx < 0 || idx >= 12 {
			t.Fatalf("out-of-range tier index %d", idx)
		}
		seen[idx]++
	}
	for i, c := range seen {
		if c == 0 {
			t.Fatalf("tier %d never selected in 1200 uniform draws", i)
		}
	}
}

// startMockWorkServer starts a minimal HTTP/1.1 keep-alive TCP server for testing.
// If corruptN is non-nil, responses for *corruptN return a mismatched checksum.
func startMockWorkServer(t *testing.T, corruptN *uint32) (string, func()) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen failed: %v", err)
	}

	var wg sync.WaitGroup
	done := make(chan struct{})

	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			conn, err := ln.Accept()
			if err != nil {
				select {
				case <-done:
					return
				default:
					return
				}
			}
			wg.Add(1)
			go func(c net.Conn) {
				defer wg.Done()
				defer c.Close()
				r := bufio.NewReader(c)
				for {
					line, err := r.ReadString('\n')
					if err != nil {
						return
					}
					// Expect "GET /work?n=<u32> HTTP/1.1\r\n"
					fields := strings.Fields(line)
					if len(fields) < 2 || !strings.HasPrefix(fields[1], "/work?n=") {
						return
					}
					nVal, err := strconv.ParseUint(strings.TrimPrefix(fields[1], "/work?n="), 10, 32)
					if err != nil {
						return
					}
					// Drain remaining headers until blank line.
					for {
						hLine, err := r.ReadString('\n')
						if err != nil {
							return
						}
						if hLine == "\r\n" || hLine == "\n" {
							break
						}
					}

					n32 := uint32(nVal)
					sum := computeWork(n32)
					if corruptN != nil && n32 == *corruptN {
						sum ^= 0x1
					}
					resp := fmt.Sprintf(
						"HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n%016x",
						sum,
					)
					if _, err := io.WriteString(c, resp); err != nil {
						return
					}
				}
			}(conn)
		}
	}()

	stop := func() {
		close(done)
		_ = ln.Close()
		wg.Wait()
	}
	return ln.Addr().String(), stop
}

func TestEndToEndMixedLoad(t *testing.T) {
	addr, stop := startMockWorkServer(t, nil)
	defer stop()

	mix := "90:64,9:2000,1:200000"
	res, err := runLoadgen(config{
		addr:       addr,
		conns:      8,
		warmupMs:   50,
		durationMs: 250,
		workN:      64,
		mixSpec:    mix,
		seed:       defaultSeed,
		procs:      2,
	})
	if err != nil {
		t.Fatalf("runLoadgen failed: %v (res=%+v)", err, res)
	}
	if res.Errors != 0 {
		t.Fatalf("Errors = %d, want 0 (first_err=%q)", res.Errors, res.FirstErr)
	}
	if res.Requests == 0 {
		t.Fatalf("Requests = 0, want > 0")
	}
	if res.Mix != mix {
		t.Fatalf("Mix = %q, want %q", res.Mix, mix)
	}
	if len(res.Tiers) != 3 {
		t.Fatalf("len(Tiers) = %d, want 3", len(res.Tiers))
	}

	var tierSum uint64
	var tierChecksums []string
	for i, tr := range res.Tiers {
		if tr.Requests == 0 {
			t.Fatalf("tier[%d] requests = 0, want > 0", i)
		}
		tierSum += tr.Requests
		wantHex := fmt.Sprintf("%016x", computeWork(tr.N))
		if tr.Checksum != wantHex {
			t.Fatalf("tier[%d].Checksum = %q, want %q", i, tr.Checksum, wantHex)
		}
		if tr.P50Us <= 0 || tr.P99Us < tr.P50Us || tr.P999Us < tr.P99Us {
			t.Fatalf("tier[%d] invalid latency histogram percentiles: p50=%v p99=%v p999=%v", i, tr.P50Us, tr.P99Us, tr.P999Us)
		}
		tierChecksums = append(tierChecksums, wantHex)
	}
	if tierSum != res.Requests {
		t.Fatalf("sum of tier requests = %d, want %d", tierSum, res.Requests)
	}
	wantCombined := strings.Join(tierChecksums, ",")
	if res.Checksum != wantCombined {
		t.Fatalf("res.Checksum = %q, want %q", res.Checksum, wantCombined)
	}

	// Verify JSON serialization matches expected schema.
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("json.Unmarshal failed: %v", err)
	}
	if decoded["mix"] != mix {
		t.Fatalf("JSON mix = %v, want %q", decoded["mix"], mix)
	}
	if _, ok := decoded["tiers"].([]any); !ok {
		t.Fatalf("JSON tiers missing or wrong type: %T", decoded["tiers"])
	}
}

func TestEndToEndUniformBackwardsCompatible(t *testing.T) {
	addr, stop := startMockWorkServer(t, nil)
	defer stop()

	res, err := runLoadgen(config{
		addr:       addr,
		conns:      4,
		warmupMs:   20,
		durationMs: 100,
		workN:      64,
		mixSpec:    "",
		seed:       defaultSeed,
		procs:      2,
	})
	if err != nil {
		t.Fatalf("runLoadgen failed: %v", err)
	}
	if res.Errors != 0 || res.Requests == 0 {
		t.Fatalf("unexpected result: errors=%d requests=%d first_err=%q", res.Errors, res.Requests, res.FirstErr)
	}
	if res.Mix != "" || len(res.Tiers) != 0 {
		t.Fatalf("uniform mode populated mix/tiers: mix=%q len(tiers)=%d", res.Mix, len(res.Tiers))
	}
	wantHex := fmt.Sprintf("%016x", computeWork(64))
	if res.Checksum != wantHex {
		t.Fatalf("Checksum = %q, want %q", res.Checksum, wantHex)
	}
}

func TestEndToEndMismatchDetection(t *testing.T) {
	badN := uint32(2000)
	addr, stop := startMockWorkServer(t, &badN)
	defer stop()

	res, _ := runLoadgen(config{
		addr:       addr,
		conns:      4,
		warmupMs:   10,
		durationMs: 150,
		workN:      64,
		mixSpec:    "50:64,50:2000",
		seed:       defaultSeed,
		procs:      2,
	})
	if res.Errors == 0 {
		t.Fatalf("expected non-zero Errors on checksum mismatch, got 0")
	}
	if !strings.Contains(res.FirstErr, "mismatch") {
		t.Fatalf("expected FirstErr to describe mismatch, got %q", res.FirstErr)
	}
}

func TestLatencyHistCacheLinePadding(t *testing.T) {
	sz := unsafe.Sizeof(latencyHist{})
	if sz%64 != 0 {
		t.Fatalf("unsafe.Sizeof(latencyHist{}) = %d, not a multiple of 64 bytes", sz)
	}
	if sz != 11840 {
		t.Fatalf("unsafe.Sizeof(latencyHist{}) = %d, want 11840", sz)
	}
}

func TestZeroRequestTierChecksumOmitted(t *testing.T) {
	addr, stop := startMockWorkServer(t, nil)
	defer stop()

	// Tier 1 has weight 1 out of 1,000,000,000 so it receives 0 requests in a 15ms run.
	res, err := runLoadgen(config{
		addr:       addr,
		conns:      1,
		warmupMs:   0,
		durationMs: 15,
		mixSpec:    "999999999:64,1:2000",
		seed:       defaultSeed,
		procs:      1,
	})
	if err != nil {
		t.Fatalf("runLoadgen failed: %v", err)
	}
	if len(res.Tiers) != 2 {
		t.Fatalf("len(Tiers) = %d, want 2", len(res.Tiers))
	}
	if res.Tiers[0].Requests == 0 || res.Tiers[0].Requests != res.Requests {
		t.Fatalf("unexpected tier 0 requests=%d total=%d", res.Tiers[0].Requests, res.Requests)
	}
	if res.Tiers[1].Requests != 0 {
		t.Fatalf("expected tier 1 to receive 0 requests, got %d", res.Tiers[1].Requests)
	}
	if res.Tiers[1].Checksum != "" {
		t.Fatalf("expected zero-request tier checksum to be empty, got %q", res.Tiers[1].Checksum)
	}
	wantOverall := fmt.Sprintf("%016x,untested", computeWork(64))
	if res.Checksum != wantOverall {
		t.Fatalf("overall Checksum = %q, want %q", res.Checksum, wantOverall)
	}
}

func TestRunLoadgenBoundsValidation(t *testing.T) {
	cases := []struct {
		name string
		cfg  config
	}{
		{
			name: "zero_duration",
			cfg:  config{addr: "127.0.0.1:1", conns: 1, warmupMs: 0, durationMs: 0, workN: 64},
		},
		{
			name: "negative_duration",
			cfg:  config{addr: "127.0.0.1:1", conns: 1, warmupMs: 0, durationMs: -10, workN: 64},
		},
		{
			name: "negative_warmup",
			cfg:  config{addr: "127.0.0.1:1", conns: 1, warmupMs: -1, durationMs: 100, workN: 64},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := runLoadgen(tc.cfg); err == nil {
				t.Fatalf("runLoadgen(%+v) succeeded, expected error", tc.cfg)
			}
		})
	}
}

func TestParseCLIArgsValidation(t *testing.T) {
	validCases := [][]string{
		{"--addr", "127.0.0.1:8080", "--n", "64"},
		{"--addr", "127.0.0.1:8080", "--mix", "90:64,10:2000"},
	}
	for _, argv := range validCases {
		if _, err := parseCLIArgs(argv, io.Discard); err != nil {
			t.Errorf("parseCLIArgs(%v) failed unexpectedly: %v", argv, err)
		}
	}

	invalidCases := [][]string{
		{"--n", "64"},
		{"--addr", "127.0.0.1:8080", "--mix", ""},
		{"--addr", "127.0.0.1:8080", "--mix", "90:64,10:2000", "--n", "64"},
		{"--addr", "127.0.0.1:8080", "--duration-ms", "0"},
		{"--addr", "127.0.0.1:8080", "--warmup-ms", "-5"},
	}
	for _, argv := range invalidCases {
		if _, err := parseCLIArgs(argv, io.Discard); err == nil {
			t.Errorf("parseCLIArgs(%v) succeeded, expected error", argv)
		}
	}
}
