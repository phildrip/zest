package main

import (
	"bytes"
	"context"
	"fmt"
	"net"
	"os"
	"runtime"
	"syscall"
)

const (
	requestPrefix  = "GET /work?n="
	httpSuffix     = " HTTP/1.1\r\n"
	responsePrefix = "HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n"
	responseLen    = len(responsePrefix) + 16
	hexDigits      = "0123456789abcdef"
)

var (
	reqPrefixBytes  = []byte(requestPrefix)
	httpSuffixBytes = []byte(httpSuffix)
	headerEndBytes  = []byte("\r\n\r\n")
	badReqResp      = []byte("HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
)

const (
	parseIncomplete = 0
	parseInvalid    = 1
	parseOK         = 2
)

func parseRequest(buf []byte) (status int, n uint32, consumed int) {
	idx := bytes.Index(buf, headerEndBytes)
	if idx < 0 {
		return parseIncomplete, 0, 0
	}
	headerEnd := idx + 4
	if headerEnd < len(reqPrefixBytes)+1+len(httpSuffixBytes) {
		return parseInvalid, 0, 0
	}
	if !bytes.HasPrefix(buf[:headerEnd], reqPrefixBytes) {
		return parseInvalid, 0, 0
	}

	p := len(reqPrefixBytes)
	var val uint32
	digits := 0
	for p < headerEnd {
		ch := buf[p]
		if ch == ' ' {
			break
		}
		if ch < '0' || ch > '9' {
			return parseInvalid, 0, 0
		}
		d := uint32(ch - '0')
		if val > (0xffffffff-d)/10 {
			return parseInvalid, 0, 0
		}
		val = val*10 + d
		digits++
		p++
	}
	if digits == 0 {
		return parseInvalid, 0, 0
	}
	if p+len(httpSuffixBytes) > headerEnd || !bytes.Equal(buf[p:p+len(httpSuffixBytes)], httpSuffixBytes) {
		return parseInvalid, 0, 0
	}
	return parseOK, val, headerEnd
}

//go:noinline
func computeWork(n uint32) uint64 {
	var h uint64 = 0xcbf29ce484222325
	limit := uint64(n)
	for i := uint64(0); i < limit; i++ {
		h = (h ^ (i*0x9e3779b97f4a7c15 + 0x517cc1b727220a95)) * 0x100000001b3
	}
	return h
}

func formatResponse(checksum uint64, out *[responseLen]byte) {
	copy(out[:len(responsePrefix)], responsePrefix)
	shift := uint(60)
	for d := 0; d < 16; d++ {
		nibble := (checksum >> shift) & 0x0f
		out[len(responsePrefix)+d] = hexDigits[nibble]
		if d < 15 {
			shift -= 4
		}
	}
}

func writeAll(conn net.Conn, data []byte) bool {
	for len(data) > 0 {
		n, err := conn.Write(data)
		if err != nil || n == 0 {
			return false
		}
		data = data[n:]
	}
	return true
}

func handleConnection(conn net.Conn) {
	defer conn.Close()
	if tc, ok := conn.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}

	var readBuf [4096]byte
	var respBuf [responseLen]byte
	filled := 0

	for {
		for filled > 0 {
			status, n, consumed := parseRequest(readBuf[:filled])
			if status == parseIncomplete {
				break
			}
			if status == parseInvalid {
				_ = writeAll(conn, badReqResp)
				return
			}
			checksum := computeWork(n)
			formatResponse(checksum, &respBuf)
			if !writeAll(conn, respBuf[:]) {
				return
			}
			rem := filled - consumed
			if rem > 0 {
				copy(readBuf[:rem], readBuf[consumed:filled])
			}
			filled = rem
		}

		if filled == len(readBuf) {
			return
		}
		n, err := conn.Read(readBuf[filled:])
		if err != nil || n == 0 {
			return
		}
		filled += n
	}
}

func main() {
	runtime.GOMAXPROCS(4)

	lc := net.ListenConfig{
		Control: func(network, address string, c syscall.RawConn) error {
			var sockErr error
			if err := c.Control(func(fd uintptr) {
				sockErr = syscall.SetsockoptInt(int(fd), syscall.SOL_SOCKET, syscall.SO_REUSEADDR, 1)
			}); err != nil {
				return err
			}
			return sockErr
		},
	}
	ln, err := lc.Listen(context.Background(), "tcp4", "127.0.0.1:0")
	if err != nil {
		fmt.Fprintf(os.Stderr, "listen failed: %v\n", err)
		os.Exit(1)
	}
	defer ln.Close()

	tcpAddr := ln.Addr().(*net.TCPAddr)
	fmt.Printf("READY %d\n", tcpAddr.Port)
	_ = os.Stdout.Sync()

	for {
		conn, err := ln.Accept()
		if err != nil {
			continue
		}
		go handleConnection(conn)
	}
}
