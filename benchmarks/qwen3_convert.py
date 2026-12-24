#!/usr/bin/env python3
"""Convert HuggingFace Qwen3 (Qwen3ForCausalLM — 0.6B, 4B, etc.) safetensors checkpoints
into Zest's 256-byte-aligned ZQW3 v1 flat binary format for zero-LLVM cross-GPU inference.

Supports:
  - Single-file `model.safetensors` (e.g. Qwen3-0.6B)
  - Sharded `model.safetensors.index.json` (e.g. Qwen3-4B, 8B, 14B)
  - Pure Python stdlib + NumPy (no PyTorch dependency required)
  - Optional `--ref-tokens` + `--ref-gen` NumPy reference forward pass for exact parity
  - Optional `--decode` using `tokenizer.json` (ByteLevel BPE) to inspect generated text
"""

import argparse
import json
import math
import os
import struct
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

ALIGN_BYTES = 256
HEADER_SIZE = 128
ZQW3_MAGIC = b"ZQW3"
ZQW3_VERSION = 1


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def bf16_to_f32(raw_bytes: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def raw_to_f32(raw_bytes: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return bf16_to_f32(raw_bytes)
    if dtype == "F16":
        return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw_bytes, dtype=np.float32).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def raw_to_f16_bytes(raw_bytes: bytes, dtype: str) -> bytes:
    if dtype == "F16":
        return raw_bytes
    f32 = raw_to_f32(raw_bytes, dtype)
    # Clamp finite values within FP16 range to prevent Inf overflow on outlier weights.
    f32 = np.clip(f32, -65504.0, 65504.0)
    return np.ascontiguousarray(f32.astype(np.float16)).tobytes()


class SafetensorsStore:
    """Lazy reader over either a single `model.safetensors` or sharded index."""

    def __init__(self, hf_dir: str):
        self.hf_dir = hf_dir
        self.files: Dict[str, Tuple[int, dict]] = {}
        self.weight_map: Dict[str, str] = {}

        idx_path = os.path.join(hf_dir, "model.safetensors.index.json")
        single_path = os.path.join(hf_dir, "model.safetensors")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            self.weight_map = idx["weight_map"]
            for shard in sorted(set(self.weight_map.values())):
                self._index_file(os.path.join(hf_dir, shard), shard)
        elif os.path.exists(single_path):
            self._index_file(single_path, "model.safetensors")
            _, hdr = self.files["model.safetensors"]
            for k in hdr.keys():
                if k != "__metadata__":
                    self.weight_map[k] = "model.safetensors"
        else:
            raise FileNotFoundError(
                f"Neither model.safetensors nor model.safetensors.index.json found in {hf_dir}"
            )

    def _index_file(self, path: str, rel_name: str) -> None:
        with open(path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors header length in {path}")
            hlen = struct.unpack("<Q", raw_len)[0]
            raw_hdr = f.read(hlen)
            if len(raw_hdr) != hlen:
                raise ValueError(f"Truncated safetensors JSON header in {path}")
            hdr = json.loads(raw_hdr)
        self.files[rel_name] = (8 + hlen, hdr)

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def read_raw(self, name: str) -> Tuple[bytes, str, List[int]]:
        shard = self.weight_map[name]
        base_off, hdr = self.files[shard]
        meta = hdr[name]
        s, e = meta["data_offsets"]
        if e < s:
            raise ValueError(f"Invalid data_offsets [{s}, {e}] for tensor {name}")
        dtype = meta["dtype"]
        shape = meta["shape"]
        itemsize = {"BF16": 2, "F16": 2, "F32": 4}.get(dtype)
        if itemsize is None:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
        expected_bytes = math.prod(shape) * itemsize
        with open(os.path.join(self.hf_dir, shard), "rb") as f:
            f.seek(base_off + s)
            data = f.read(e - s)
        if len(data) != e - s:
            raise ValueError(f"Short read for tensor {name}: got {len(data)} bytes, expected {e - s}")
        if len(data) != expected_bytes:
            raise ValueError(
                f"Byte length mismatch for tensor {name}: got {len(data)}, shape {shape} * {itemsize} = {expected_bytes}"
            )
        return data, dtype, shape


def compute_layer_layout(
    hidden: int, inter: int, n_heads: int, n_kv_heads: int, head_dim: int
) -> Tuple[Dict[str, int], int]:
    """Deterministic 256-byte-aligned relative byte offsets within one layer block."""
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    qkv_dim = q_dim + 2 * kv_dim

    off = 0
    layout: Dict[str, int] = {}

    def alloc(name: str, nbytes: int) -> None:
        nonlocal off
        off = align_up(off)
        layout[name] = off
        off += nbytes

    alloc("input_layernorm", hidden * 4)
    alloc("qkv_weight", qkv_dim * hidden * 2)
    alloc("q_norm", head_dim * 4)
    alloc("k_norm", head_dim * 4)
    alloc("o_proj", hidden * q_dim * 2)
    alloc("post_attention_layernorm", hidden * 4)
    alloc("gate_up_weight", 2 * inter * hidden * 2)
    alloc("down_proj", hidden * inter * 2)
    stride = align_up(off)
    return layout, stride


def write_padded(f, data: bytes) -> None:
    pos = f.tell()
    aligned = align_up(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    f.write(data)


def convert_model(hf_dir: str, out_path: str) -> None:
    cfg_path = os.path.join(hf_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    vocab_size = int(cfg["vocab_size"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    num_hidden_layers = int(cfg["num_hidden_layers"])
    num_attention_heads = int(cfg["num_attention_heads"])
    num_key_value_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", hidden_size // num_attention_heads))
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    max_pos = int(cfg.get("max_position_embeddings", 40960))
    bos_token_id = int(cfg.get("bos_token_id", 151643))
    eos_token_id = int(cfg.get("eos_token_id", 151645))
    cfg_tie = bool(cfg.get("tie_word_embeddings", True))

    q_dim = num_attention_heads * head_dim
    kv_dim = num_key_value_heads * head_dim

    store = SafetensorsStore(hf_dir)

    emb_raw, emb_dtype, emb_shape = store.read_raw("model.embed_tokens.weight")
    if emb_shape != [vocab_size, hidden_size]:
        raise ValueError(f"embed shape mismatch: {emb_shape} != {[vocab_size, hidden_size]}")
    emb_f16 = raw_to_f16_bytes(emb_raw, emb_dtype)

    tie = 1
    lm_head_f16: Optional[bytes] = None
    if store.has("lm_head.weight"):
        lm_raw, lm_dtype, lm_shape = store.read_raw("lm_head.weight")
        if lm_shape != [vocab_size, hidden_size]:
            raise ValueError(f"lm_head shape mismatch: {lm_shape} != {[vocab_size, hidden_size]}")
        if cfg_tie and lm_dtype == emb_dtype and lm_raw == emb_raw:
            tie = 1
        else:
            lm_head_f16 = raw_to_f16_bytes(lm_raw, lm_dtype)
            if lm_head_f16 == emb_f16:
                tie = 1
                lm_head_f16 = None
            else:
                tie = 0
    elif not cfg_tie:
        raise KeyError("tie_word_embeddings=false but lm_head.weight is missing")

    layout, layer_stride = compute_layer_layout(
        hidden_size, intermediate_size, num_attention_heads, num_key_value_heads, head_dim
    )

    embed_off = align_up(HEADER_SIZE)
    layers_off = align_up(embed_off + len(emb_f16))
    final_norm_off = align_up(layers_off + num_hidden_layers * layer_stride)
    if tie == 1:
        lm_head_off = embed_off
        total_bytes = align_up(final_norm_off + hidden_size * 4)
    else:
        lm_head_off = align_up(final_norm_off + hidden_size * 4)
        total_bytes = align_up(lm_head_off + vocab_size * hidden_size * 2)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as out:
            header = struct.pack(
                "<4s9I2f4I8Q",
                ZQW3_MAGIC,
                ZQW3_VERSION,
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                tie,
                rms_norm_eps,
                rope_theta,
                max_pos,
                bos_token_id,
                eos_token_id,
                0,  # reserved_u32
                embed_off,
                layers_off,
                layer_stride,
                final_norm_off,
                lm_head_off,
                total_bytes,
                0,  # reserved_u64[0]
                0,  # reserved_u64[1]
            )
            if len(header) != HEADER_SIZE:
                raise ValueError(f"Unexpected header size {len(header)} != {HEADER_SIZE}")
            out.write(header)

            write_padded(out, emb_f16)
            if out.tell() != embed_off + len(emb_f16):
                raise ValueError("Embed offset layout mismatch")

            for l in range(num_hidden_layers):
                layer_base = layers_off + l * layer_stride
                cur = out.tell()
                if layer_base > cur:
                    out.write(b"\x00" * (layer_base - cur))
                if out.tell() != layer_base:
                    raise ValueError(f"Layer {l} offset layout mismatch")

                pfx = f"model.layers.{l}"

                def write_f32_norm(key: str, expect_len: int, rel_name: str) -> None:
                    raw, dt, shp = store.read_raw(f"{pfx}.{key}")
                    if shp != [expect_len]:
                        raise ValueError(f"{pfx}.{key} shape {shp} != [{expect_len}]")
                    arr = np.ascontiguousarray(raw_to_f32(raw, dt), dtype=np.float32)
                    pad = (layer_base + layout[rel_name]) - out.tell()
                    if pad < 0:
                        raise ValueError(f"Overlapping offset for {pfx}.{key}")
                    if pad:
                        out.write(b"\x00" * pad)
                    out.write(arr.tobytes())

                def write_f16_mat(keys: List[Tuple[str, List[int]]], rel_name: str) -> None:
                    pad = (layer_base + layout[rel_name]) - out.tell()
                    if pad < 0:
                        raise ValueError(f"Overlapping offset for {pfx}.{rel_name}")
                    if pad:
                        out.write(b"\x00" * pad)
                    for key, expect_shp in keys:
                        raw, dt, shp = store.read_raw(f"{pfx}.{key}")
                        if shp != expect_shp:
                            raise ValueError(f"{pfx}.{key} shape {shp} != {expect_shp}")
                        out.write(raw_to_f16_bytes(raw, dt))

                write_f32_norm("input_layernorm.weight", hidden_size, "input_layernorm")
                write_f16_mat(
                    [
                        ("self_attn.q_proj.weight", [q_dim, hidden_size]),
                        ("self_attn.k_proj.weight", [kv_dim, hidden_size]),
                        ("self_attn.v_proj.weight", [kv_dim, hidden_size]),
                    ],
                    "qkv_weight",
                )
                write_f32_norm("self_attn.q_norm.weight", head_dim, "q_norm")
                write_f32_norm("self_attn.k_norm.weight", head_dim, "k_norm")
                write_f16_mat([("self_attn.o_proj.weight", [hidden_size, q_dim])], "o_proj")
                write_f32_norm("post_attention_layernorm.weight", hidden_size, "post_attention_layernorm")
                write_f16_mat(
                    [
                        ("mlp.gate_proj.weight", [intermediate_size, hidden_size]),
                        ("mlp.up_proj.weight", [intermediate_size, hidden_size]),
                    ],
                    "gate_up_weight",
                )
                write_f16_mat([("mlp.down_proj.weight", [hidden_size, intermediate_size])], "down_proj")

                if (l + 1) % 7 == 0 or l + 1 == num_hidden_layers:
                    print(
                        f"  converted layer {l + 1}/{num_hidden_layers} "
                        f"({out.tell() / (1024 * 1024):.1f} MiB)",
                        flush=True,
                    )

            # Final norm
            cur = out.tell()
            if final_norm_off < cur:
                raise ValueError("final_norm_off overlaps previous layer")
            if final_norm_off > cur:
                out.write(b"\x00" * (final_norm_off - cur))
            fn_raw, fn_dt, fn_shp = store.read_raw("model.norm.weight")
            if fn_shp != [hidden_size]:
                raise ValueError(f"model.norm.weight shape {fn_shp} != [{hidden_size}]")
            out.write(np.ascontiguousarray(raw_to_f32(fn_raw, fn_dt), dtype=np.float32).tobytes())

            if tie == 0:
                if lm_head_f16 is None:
                    raise ValueError("Missing untied lm_head_f16 payload")
                cur = out.tell()
                if lm_head_off < cur:
                    raise ValueError("lm_head_off overlaps final_norm")
                if lm_head_off > cur:
                    out.write(b"\x00" * (lm_head_off - cur))
                out.write(lm_head_f16)

            cur = out.tell()
            if total_bytes < cur:
                raise ValueError("total_bytes smaller than written payload")
            if total_bytes > cur:
                out.write(b"\x00" * (total_bytes - cur))
            if out.tell() != total_bytes:
                raise ValueError(f"Final file size {out.tell()} != {total_bytes}")

        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    print(
        f"Wrote {out_path}: {total_bytes / (1024 * 1024):.2f} MiB "
        f"(layers={num_hidden_layers}, hidden={hidden_size}, q_dim={q_dim}, "
        f"kv_dim={kv_dim}, inter={intermediate_size}, vocab={vocab_size}, tie={tie})"
    )


def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def decode_tokens(hf_dir: str, token_ids: List[int]) -> str:
    tok_path = os.path.join(hf_dir, "tokenizer.json")
    with open(tok_path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    vocab = tj["model"]["vocab"]
    id_to_tok = {v: k for k, v in vocab.items()}
    for added in tj.get("added_tokens", []):
        id_to_tok[added["id"]] = added["content"]
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    out_chunks: List[str] = []
    byte_buf = bytearray()
    added_ids = {a["id"] for a in tj.get("added_tokens", [])}
    for tid in token_ids:
        piece = id_to_tok.get(tid, f"<unk:{tid}>")
        if tid in added_ids:
            if byte_buf:
                out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()
            out_chunks.append(piece)
        else:
            for ch in piece:
                if ch in u2b:
                    byte_buf.append(u2b[ch])
                else:
                    if byte_buf:
                        out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
                        byte_buf.clear()
                    out_chunks.append(ch)
    if byte_buf:
        out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
    return "".join(out_chunks)


def rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = 1.0 / np.sqrt(ms + np.float32(eps))
    return (x * inv) * w


def run_numpy_ref(zqw3_path: str, prompt_tokens: List[int], gen_steps: int) -> Tuple[List[int], List[float]]:
    """Exact NumPy FP32-compute + FP16-weight reference forward pass on a ZQW3 binary."""
    mm = np.memmap(zqw3_path, mode="r", dtype=np.uint8)
    hdr = struct.unpack_from("<4s9I2f4I8Q", mm, 0)
    magic, ver = hdr[0], hdr[1]
    if magic != ZQW3_MAGIC or ver != ZQW3_VERSION:
        raise ValueError(f"Invalid ZQW3 header: magic={magic!r}, version={ver}")
    vocab, hidden, inter, n_layers, n_heads, n_kv, head_dim, tie = hdr[2:10]
    eps, theta = hdr[10], hdr[11]
    embed_off, layers_off, layer_stride, final_norm_off, lm_head_off = hdr[16:21]
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    qkv_dim = q_dim + 2 * kv_dim
    gqa = n_heads // n_kv
    scale = np.float32(1.0 / math.sqrt(head_dim))

    layout, _ = compute_layer_layout(hidden, inter, n_heads, n_kv, head_dim)

    embed = np.ndarray((vocab, hidden), dtype=np.float16, buffer=mm, offset=embed_off)
    lm_head = np.ndarray((vocab, hidden), dtype=np.float16, buffer=mm, offset=lm_head_off)
    final_norm = np.ndarray((hidden,), dtype=np.float32, buffer=mm, offset=final_norm_off)

    max_seq = len(prompt_tokens) + gen_steps + 4
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / head_dim))
    pos_arr = np.arange(max_seq, dtype=np.float64)[:, None]
    angles = pos_arr * inv_freq[None, :]
    cos_tab = np.cos(angles).astype(np.float32)
    sin_tab = np.sin(angles).astype(np.float32)

    k_caches = [np.zeros((max_seq, kv_dim), dtype=np.float32) for _ in range(n_layers)]
    v_caches = [np.zeros((max_seq, kv_dim), dtype=np.float32) for _ in range(n_layers)]

    def forward_tokens(toks: List[int], pos_start: int) -> Tuple[int, float]:
        t_len = len(toks)
        x = embed[toks].astype(np.float32)  # [T, hidden]
        for l in range(n_layers):
            lb = layers_off + l * layer_stride
            in_ln = np.ndarray((hidden,), dtype=np.float32, buffer=mm, offset=lb + layout["input_layernorm"])
            w_qkv = np.ndarray((qkv_dim, hidden), dtype=np.float16, buffer=mm, offset=lb + layout["qkv_weight"])
            q_nw = np.ndarray((head_dim,), dtype=np.float32, buffer=mm, offset=lb + layout["q_norm"])
            k_nw = np.ndarray((head_dim,), dtype=np.float32, buffer=mm, offset=lb + layout["k_norm"])
            w_o = np.ndarray((hidden, q_dim), dtype=np.float16, buffer=mm, offset=lb + layout["o_proj"])
            post_ln = np.ndarray((hidden,), dtype=np.float32, buffer=mm, offset=lb + layout["post_attention_layernorm"])
            w_gu = np.ndarray((2 * inter, hidden), dtype=np.float16, buffer=mm, offset=lb + layout["gate_up_weight"])
            w_down = np.ndarray((hidden, inter), dtype=np.float16, buffer=mm, offset=lb + layout["down_proj"])

            h = rmsnorm_np(x, in_ln, eps)
            qkv = h @ w_qkv.astype(np.float32).T  # [T, qkv_dim]
            q = qkv[:, :q_dim].reshape(t_len, n_heads, head_dim)
            k = qkv[:, q_dim : q_dim + kv_dim].reshape(t_len, n_kv, head_dim)
            v = qkv[:, q_dim + kv_dim :].reshape(t_len, n_kv, head_dim)

            q = rmsnorm_np(q, q_nw, eps)
            k = rmsnorm_np(k, k_nw, eps)

            c = cos_tab[pos_start : pos_start + t_len, None, :]
            s = sin_tab[pos_start : pos_start + t_len, None, :]
            q0, q1 = q[:, :, :half], q[:, :, half:]
            q = np.concatenate([q0 * c - q1 * s, q1 * c + q0 * s], axis=-1)
            k0, k1 = k[:, :, :half], k[:, :, half:]
            k = np.concatenate([k0 * c - k1 * s, k1 * c + k0 * s], axis=-1)

            k_caches[l][pos_start : pos_start + t_len] = k.reshape(t_len, kv_dim)
            v_caches[l][pos_start : pos_start + t_len] = v.reshape(t_len, kv_dim)

            attn_out = np.zeros((t_len, n_heads, head_dim), dtype=np.float32)
            for ti in range(t_len):
                kv_len = pos_start + ti + 1
                kc = k_caches[l][:kv_len].reshape(kv_len, n_kv, head_dim)
                vc = v_caches[l][:kv_len].reshape(kv_len, n_kv, head_dim)
                for qh in range(n_heads):
                    kvh = qh // gqa
                    scores = (kc[:, kvh, :] @ q[ti, qh, :]) * scale
                    scores = scores - np.max(scores)
                    probs = np.exp(scores)
                    probs /= np.sum(probs)
                    attn_out[ti, qh, :] = probs @ vc[:, kvh, :]

            x = x + (attn_out.reshape(t_len, q_dim) @ w_o.astype(np.float32).T)
            h2 = rmsnorm_np(x, post_ln, eps)
            gu = h2 @ w_gu.astype(np.float32).T
            g = gu[:, :inter]
            u = gu[:, inter:]
            mid = (g / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))) * u
            x = x + (mid @ w_down.astype(np.float32).T)

        xf = rmsnorm_np(x[-1:], final_norm, eps)[0]
        logits = lm_head.astype(np.float32) @ xf
        best = int(np.argmax(logits))
        return best, float(logits[best])

    out_toks: List[int] = []
    out_logits: List[float] = []
    nxt, top_val = forward_tokens(prompt_tokens, 0)
    out_toks.append(nxt)
    out_logits.append(top_val)
    pos = len(prompt_tokens)
    for _ in range(1, gen_steps):
        nxt, top_val = forward_tokens([nxt], pos)
        out_toks.append(nxt)
        out_logits.append(top_val)
        pos += 1
    return out_toks, out_logits


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert HuggingFace Qwen3 checkpoint to ZQW3 v1.")
    ap.add_argument("--hf-dir", help="HuggingFace Qwen3 model directory")
    ap.add_argument("--out", help="Output ZQW3 binary file path")
    ap.add_argument("--ref-zqw3", help="Existing ZQW3 binary for NumPy reference parity run")
    ap.add_argument("--ref-tokens", help="Comma-separated prompt token IDs for NumPy reference")
    ap.add_argument("--ref-gen", type=int, default=8, help="Number of greedy tokens to generate")
    ap.add_argument("--decode", help="Comma-separated token IDs to decode with tokenizer.json")
    args = ap.parse_args()

    if args.hf_dir and args.out:
        convert_model(args.hf_dir, args.out)

    if args.ref_tokens:
        zqw3 = args.ref_zqw3 or args.out
        if not zqw3:
            ap.error("--ref-tokens requires --out or --ref-zqw3")
        prompt = [int(x) for x in args.ref_tokens.split(",") if x.strip()]
        toks, vals = run_numpy_ref(zqw3, prompt, args.ref_gen)
        print("REF_TOKENS=" + ",".join(str(t) for t in toks))
        print("REF_TOP_LOGITS=" + ",".join(f"{v:.4f}" for v in vals))
        if args.hf_dir:
            print("REF_TEXT=" + repr(decode_tokens(args.hf_dir, toks)))

    if args.decode:
        if not args.hf_dir:
            ap.error("--decode requires --hf-dir")
        toks = [int(x) for x in args.decode.split(",") if x.strip()]
        print(decode_tokens(args.hf_dir, toks))


if __name__ == "__main__":
    main()
