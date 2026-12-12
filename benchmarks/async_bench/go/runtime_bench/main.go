package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	fanoutBatches       = 50
	fanoutTasksPerBatch = 1000
	fanoutTotalOps      = fanoutBatches * fanoutTasksPerBatch

	ringSize         = 64
	ringChanCap      = 16
	ringInFlight     = 8
	ringHopsPerToken = 25000
	ringTotalOps     = ringInFlight * ringHopsPerToken

	raceTasks    = 64
	raceRounds   = 100
	raceTotalOps = raceTasks * raceRounds
)

//go:noinline
func taskHash(batch, idx uint64) uint64 {
	h := uint64(0xcbf29ce484222325) ^ (batch * 0x9e3779b97f4a7c15) ^ idx
	for r := uint64(0); r < 8; r++ {
		h = (h ^ (r + idx)) * 0x100000001b3
	}
	return h
}

func runFanoutFanin() uint64 {
	var totalChecksum uint64
	for batch := uint64(0); batch < fanoutBatches; batch++ {
		var batchAcc atomic.Uint64
		var wg sync.WaitGroup
		wg.Add(fanoutTasksPerBatch)
		for idx := uint64(0); idx < fanoutTasksPerBatch; idx++ {
			b, i := batch, idx
			go func() {
				defer wg.Done()
				batchAcc.Add(taskHash(b, i))
			}()
		}
		wg.Wait()
		totalChecksum += batchAcc.Load()
	}
	return totalChecksum
}

type ringToken struct {
	remaining uint64
	value     uint64
}

func runChannelRing() uint64 {
	chans := make([]chan ringToken, ringSize)
	for i := 0; i < ringSize; i++ {
		chans[i] = make(chan ringToken, ringChanCap)
	}

	for k := uint64(0); k < ringInFlight; k++ {
		chans[0] <- ringToken{
			remaining: ringHopsPerToken,
			value:     uint64(0xcbf29ce484222325) ^ (k + 1),
		}
	}

	var checksum atomic.Uint64
	fullLaps := uint64(ringHopsPerToken / ringSize)
	finalNode := int(ringHopsPerToken % ringSize)

	var wg sync.WaitGroup
	wg.Add(ringSize)
	for node := 0; node < ringSize; node++ {
		n := node
		rx := chans[n]
		tx := chans[(n+1)%ringSize]
		extra := uint64(0)
		if n <= finalNode {
			extra = 1
		}
		recvCount := ringInFlight * (fullLaps + extra)
		idU64 := uint64(n)
		go func() {
			defer wg.Done()
			for c := uint64(0); c < recvCount; c++ {
				tok := <-rx
				if tok.remaining == 0 {
					checksum.Add(tok.value)
				} else {
					nextVal := (tok.value ^ (idU64 + tok.remaining)) * 0x100000001b3
					tx <- ringToken{
						remaining: tok.remaining - 1,
						value:     nextVal,
					}
				}
			}
		}()
	}
	wg.Wait()
	return checksum.Load()
}

type sharedState struct {
	mu       sync.Mutex
	ops      uint64
	checksum uint64
}

//go:noinline
func fastRaceWork(taskID, round uint64) uint64 {
	h := uint64(0xcbf29ce484222325) ^ (taskID * 0x9e3779b97f4a7c15) ^ round
	for i := uint64(0); i < 16; i++ {
		h = (h ^ (i + round)) * 0x100000001b3
	}
	return h
}

func runMutexCancelRace() uint64 {
	var state sharedState
	var wg sync.WaitGroup
	wg.Add(raceTasks)
	for t := uint64(0); t < raceTasks; t++ {
		taskID := t
		go func() {
			defer wg.Done()
			for r := uint64(0); r < raceRounds; r++ {
				ctx, cancel := context.WithCancel(context.Background())
				fastCh := make(chan uint64, 1)
				slowDone := make(chan struct{})

				round := r
				go func() {
					fastCh <- fastRaceWork(taskID, round)
				}()
				go func() {
					defer close(slowDone)
					timer := time.NewTimer(10 * time.Second)
					defer timer.Stop()
					select {
					case <-ctx.Done():
					case <-timer.C:
					}
				}()

				var val uint64
				select {
				case val = <-fastCh:
					cancel()
					<-slowDone
				case <-slowDone:
					cancel()
					val = 0
				}

				state.mu.Lock()
				state.ops++
				state.checksum += val
				state.mu.Unlock()
			}
		}()
	}
	wg.Wait()
	return state.checksum ^ (state.ops * 0x9e3779b97f4a7c15)
}

func readVmHwmKiB() uint64 {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "VmHWM:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if v, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
					return v
				}
			}
		}
	}
	return 0
}

func main() {
	workload := flag.String("workload", "all", "workload to run")
	flag.Parse()
	runtime.GOMAXPROCS(4)

	if *workload == "all" || *workload == "fanout_fanin" {
		t0 := time.Now()
		cs := runFanoutFanin()
		ms := float64(time.Since(t0).Nanoseconds()) / 1e6
		fmt.Printf("WORKLOAD fanout_fanin ms=%.3f ops=%d checksum=0x%016x vmhwm_kib=%d\n", ms, fanoutTotalOps, cs, readVmHwmKiB())
	}
	if *workload == "all" || *workload == "channel_ring" {
		t0 := time.Now()
		cs := runChannelRing()
		ms := float64(time.Since(t0).Nanoseconds()) / 1e6
		fmt.Printf("WORKLOAD channel_ring ms=%.3f ops=%d checksum=0x%016x vmhwm_kib=%d\n", ms, ringTotalOps, cs, readVmHwmKiB())
	}
	if *workload == "all" || *workload == "mutex_cancel_race" {
		t0 := time.Now()
		cs := runMutexCancelRace()
		ms := float64(time.Since(t0).Nanoseconds()) / 1e6
		fmt.Printf("WORKLOAD mutex_cancel_race ms=%.3f ops=%d checksum=0x%016x vmhwm_kib=%d\n", ms, raceTotalOps, cs, readVmHwmKiB())
	}
}
