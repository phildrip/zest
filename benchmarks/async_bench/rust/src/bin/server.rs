//! Rust (Tokio) HTTP/1.1 keep-alive benchmark server.
//!
//! Runs a 4-worker Tokio multi-threaded runtime with identical minimal raw-TCP
//! HTTP/1.1 framing, FNV-1a work kernel, and 79-byte response formatting.

use socket2::{Domain, Protocol, Socket, Type};
use std::io::Write;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const REQUEST_PREFIX: &[u8] = b"GET /work?n=";
const HTTP_SUFFIX: &[u8] = b" HTTP/1.1\r\n";
const RESPONSE_PREFIX: &[u8] =
    b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n";
const RESPONSE_LEN: usize = RESPONSE_PREFIX.len() + 16;
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

enum ParseResult {
    Incomplete,
    Invalid,
    Ok { n: u32, consumed: usize },
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    let mut i = 0;
    let limit = buf.len() - 3;
    while i < limit {
        if buf[i] == b'\r' && buf[i + 1] == b'\n' && buf[i + 2] == b'\r' && buf[i + 3] == b'\n' {
            return Some(i + 4);
        }
        i += 1;
    }
    None
}

fn parse_request(buf: &[u8]) -> ParseResult {
    let header_end = match find_header_end(buf) {
        Some(end) => end,
        None => return ParseResult::Incomplete,
    };
    if header_end < REQUEST_PREFIX.len() + 1 + HTTP_SUFFIX.len() {
        return ParseResult::Invalid;
    }
    if !buf[..header_end].starts_with(REQUEST_PREFIX) {
        return ParseResult::Invalid;
    }

    let mut p = REQUEST_PREFIX.len();
    let mut n: u32 = 0;
    let mut digits: usize = 0;
    while p < header_end {
        let ch = buf[p];
        if ch == b' ' {
            break;
        }
        if !ch.is_ascii_digit() {
            return ParseResult::Invalid;
        }
        let d = (ch - b'0') as u32;
        n = match n.checked_mul(10).and_then(|v| v.checked_add(d)) {
            Some(v) => v,
            None => return ParseResult::Invalid,
        };
        digits += 1;
        p += 1;
    }
    if digits == 0 {
        return ParseResult::Invalid;
    }
    if p + HTTP_SUFFIX.len() > header_end || &buf[p..p + HTTP_SUFFIX.len()] != HTTP_SUFFIX {
        return ParseResult::Invalid;
    }

    ParseResult::Ok {
        n,
        consumed: header_end,
    }
}

#[inline(never)]
fn compute_work(n: u32) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut i: u64 = 0;
    let limit = n as u64;
    while i < limit {
        h = (h ^ i
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(0x517cc1b727220a95))
            .wrapping_mul(0x100000001b3);
        i += 1;
    }
    h
}

fn format_response(checksum: u64, out: &mut [u8; RESPONSE_LEN]) {
    out[..RESPONSE_PREFIX.len()].copy_from_slice(RESPONSE_PREFIX);
    let mut shift: u32 = 60;
    for d in 0..16 {
        let nibble = ((checksum >> shift) & 0x0f) as usize;
        out[RESPONSE_PREFIX.len() + d] = HEX_DIGITS[nibble];
        if d < 15 {
            shift -= 4;
        }
    }
}

async fn handle_connection(mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let mut read_buf = [0u8; 4096];
    let mut resp_buf = [0u8; RESPONSE_LEN];
    let mut filled: usize = 0;

    loop {
        while filled > 0 {
            match parse_request(&read_buf[..filled]) {
                ParseResult::Incomplete => break,
                ParseResult::Invalid => {
                    let _ = stream
                        .write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    return;
                }
                ParseResult::Ok { n, consumed } => {
                    let checksum = compute_work(n);
                    format_response(checksum, &mut resp_buf);
                    if stream.write_all(&resp_buf).await.is_err() {
                        return;
                    }
                    let rem = filled - consumed;
                    if rem > 0 {
                        read_buf.copy_within(consumed..filled, 0);
                    }
                    filled = rem;
                }
            }
        }

        if filled == read_buf.len() {
            return;
        }
        match stream.read(&mut read_buf[filled..]).await {
            Ok(0) | Err(_) => return,
            Ok(n) => filled += n,
        }
    }
}

fn bind_listener() -> std::io::Result<std::net::TcpListener> {
    let sock = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP))?;
    sock.set_reuse_address(true)?;
    sock.set_nonblocking(true)?;
    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    sock.bind(&addr.into())?;
    sock.listen(4096)?;
    Ok(sock.into())
}

fn main() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("build tokio runtime");

    rt.block_on(async {
        let std_listener = bind_listener().expect("bind listener");
        let port = std_listener.local_addr().expect("local_addr").port();
        let listener = TcpListener::from_std(std_listener).expect("from_std");

        println!("READY {}", port);
        let _ = std::io::stdout().flush();

        loop {
            match listener.accept().await {
                Ok((stream, _)) => {
                    tokio::spawn(handle_connection(stream));
                }
                Err(_) => continue,
            }
        }
    });
}
