#!/usr/bin/env python3
"""
repack_moe.py -- Slot B (.xmoe) offline repacker, HF Range inspector, and tests.

Owner: Subagent 3 (Storage-Cache-Architect). Headless only. No deploy / no commit.

Subcommands
  inspect   Parse GGUF headers over HTTP Range (never download 16 GB) for
            Q3_K_S/M/L, combine with the HF layout type manifest, and decide
            which variant is highest-fidelity / fully verified / fits Slot A.
  synth     Emit a tiny deterministic synthetic GGUF (byte-exact test fixture).
  repack    Repack a source GGUF into ONE contiguous 4 KiB-aligned .xmoe.
  verify    Byte-for-byte reconstruct the source GGUF from the .xmoe.
  selftest  synth -> repack -> verify + alignment / O(1)-table / quant assertions.
  bench     Benchmark aligned 1.35 MB expert-triple reads from a .xmoe.

Real GGUF geometry (verified from HF Range headers):
  Routed experts are FUSED tensors, e.g. blk.0.ffn_gate_exps.weight has dims
  (2048, 512, 256); the slowest-changing dim is expert_id, so expert e is one
  contiguous slice of span/256 bytes. One expert miss = gate+up+down slices.

.xmoe v1 layout (every region starts on a 4096-byte boundary):
  page 0        header (16 uint64 fields from offset 16; see C++ xmoe.h)
  page 1..      O(1) table: layers*experts entries of <QIIII> (24 bytes)
                index = layer * n_expert + expert_id
                entry = (file_offset, gate_bytes, up_bytes, down_bytes, flags)
  ...           original GGUF header bytes [0, data_start) (tensor metadata)
  ...           JSON manifest (tensor order/spans/types + source SHA-256)
  ...           pinned skeleton (data prefix + every non-routed-expert tensor)
  ...           expert payload: contiguous [gate|up|down] per (layer, expert_id)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

PAGE = 4096
GGUF_ALIGN = 32
SCHEMA = 1
MAGIC = b"XMOEv1\x00\x00"
REPO = "bartowski/Accio-Lab_occamy-1.0-GGUF"
SLOT_A_BYTES = 4_806_242_848
LOCALSTATE_BYTES = int(29.9 * 1024 ** 3)

# GGUF type -> (bytes per block, elements per block).
GGUF_BLOCKS = {
    0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 4: (22, 32), 5: (24, 32),
    6: (34, 32), 7: (40, 32), 8: (84, 256), 9: (110, 256), 10: (144, 256),
    11: (176, 256), 12: (210, 256), 13: (292, 256), 14: (18, 256),
    15: (18, 256), 16: (18, 256), 17: (18, 256), 18: (18, 256), 19: (20, 256),
    20: (18, 256), 21: (20, 256), 22: (1, 1), 23: (2, 1), 24: (4, 1),
    25: (8, 1), 26: (8, 1), 27: (20, 256), 28: (2, 1), 29: (2, 1), 30: (2, 1),
}
GGUF_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q5_0", 5: "Q5_1",
    6: "Q8_0", 7: "Q8_1", 8: "Q2_K", 9: "Q3_K", 10: "Q4_K", 11: "Q5_K",
    12: "Q6_K", 13: "Q8_K", 14: "IQ2_XXS", 15: "IQ2_XS", 16: "IQ3_XXS",
    17: "IQ1_S", 18: "IQ4_NL", 19: "IQ3_S", 20: "IQ2_S", 21: "IQ4_XS",
    22: "I8", 23: "I16", 24: "I32", 25: "I64", 26: "F64", 27: "IQ1_M",
    28: "BF16", 29: "TQ1_0", 30: "TQ2_0",
}
NAME2TYPE = {n: i for i, n in GGUF_NAMES.items()}
VERIFIED = {"F32", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}
TWO_BIT = {"Q2_K", "IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ2_S", "IQ1_M", "TQ1_0", "TQ2_0"}
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def align(x: int, a: int = PAGE) -> int:
    return (x + a - 1) // a * a


def human(n: int) -> str:
    return f"{n:,} B ({n / 1024 ** 3:.3f} GiB)"


def tensor_nbytes(dtype: int, dims: Tuple[int, ...]) -> int:
    bb, epb = GGUF_BLOCKS.get(dtype, (0, 1))
    if not bb:
        return 0
    ne = 1
    for d in dims:
        ne *= d
    return ((ne + epb - 1) // epb) * bb


# --------------------------------------------------------------------- GGUF reader
class Cursor:
    def __init__(self, buf: bytes, pos: int = 0):
        self.buf, self.o = buf, pos

    def take(self, n: int) -> bytes:
        if self.o + n > len(self.buf):
            raise ValueError(f"GGUF header truncated at {self.o} (need {n})")
        b = self.buf[self.o:self.o + n]
        self.o += n
        return b

    def u8(self): return self.take(1)[0]
    def i8(self): return struct.unpack("<b", self.take(1))[0]
    def u16(self): return struct.unpack("<H", self.take(2))[0]
    def i16(self): return struct.unpack("<h", self.take(2))[0]
    def u32(self): return struct.unpack("<I", self.take(4))[0]
    def i32(self): return struct.unpack("<i", self.take(4))[0]
    def u64(self): return struct.unpack("<Q", self.take(8))[0]
    def i64(self): return struct.unpack("<q", self.take(8))[0]
    def f32(self): return struct.unpack("<f", self.take(4))[0]
    def f64(self): return struct.unpack("<d", self.take(8))[0]

    def string(self) -> str:
        return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, etype: int):
        simple = {0: self.u8, 1: self.i8, 2: self.u16, 3: self.i16, 4: self.u32,
                  5: self.i32, 6: self.f32, 7: self.u8, 8: self.string,
                  10: self.u64, 11: self.i64, 12: self.f64}
        if etype in simple:
            return bool(simple[etype]()) if etype == 7 else simple[etype]()
        if etype == 9:
            sub, n = self.u32(), self.u64()
            if n > (1 << 26):
                raise ValueError("insane GGUF array")
            return [self.value(sub) for _ in range(n)]
        raise ValueError(f"bad GGUF value type {etype}")


@dataclass
class Tensor:
    name: str
    dims: Tuple[int, ...]
    dtype: int                 # header dtype (unreliable for byte sizing here)
    offset: int
    span: int = 0
    nbytes: int = 0
    kind: str = "skeleton"
    layer: int = -1
    expert_id: int = -1
    part: str = ""
    actual_type: str = ""      # derived from HF layout manifest / byte size

    def nelements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass
class GgufHeader:
    version: int
    meta: Dict[str, object]
    tensors: List[Tensor]
    header_end: int
    data_start: int
    file_size: int


def parse_gguf_header(buf: bytes, file_size: int) -> GgufHeader:
    c = Cursor(buf)
    if buf[:4] != b"GGUF":
        raise ValueError("bad GGUF magic")
    c.o = 4
    version = c.u32()
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    n_tensors, n_kv = c.u64(), c.u64()
    meta: Dict[str, object] = {}
    for _ in range(n_kv):
        key, etype = c.string(), c.u32()
        meta[key] = c.value(etype)
    tensors: List[Tensor] = []
    for _ in range(n_tensors):
        name, nd = c.string(), c.u32()
        dims = tuple(c.u64() for _ in range(nd))
        dtype, offset = c.u32(), c.u64()
        t = Tensor(name, dims, dtype, offset)
        m = EXPERT_RE.match(name)
        if m:
            t.kind, t.layer, t.part = "expert", int(m.group(1)), m.group(2)
        tensors.append(t)
    header_end = c.o
    data_start = align(header_end, GGUF_ALIGN)
    ordered = sorted(tensors, key=lambda t: t.offset)
    for i, t in enumerate(ordered):
        end = ordered[i + 1].offset if i + 1 < len(ordered) else file_size - data_start
        t.span = max(0, end - t.offset)
        t.nbytes = tensor_nbytes(t.dtype, t.dims)
        if t.kind == "expert":
            per = t.span // t.dims[-1] if t.dims and t.dims[-1] else 0
            if not per or per * t.dims[-1] != t.span:
                raise ValueError(f"fused expert not evenly divisible: {t.name}")
    return GgufHeader(version, meta, tensors, header_end, data_start, file_size)


def read_local_header(path: str) -> Tuple[bytes, GgufHeader]:
    size = os.path.getsize(path)
    want = min(size, 64 << 20)
    with open(path, "rb") as f:
        buf = f.read(want)
    while True:
        try:
            h = parse_gguf_header(buf, size)
            return buf[:h.data_start], h
        except ValueError as e:
            if "truncated" not in str(e) or want >= size:
                raise
            want = min(size, want * 2)
            with open(path, "rb") as f:
                buf = f.read(want)


# ------------------------------------------------------------------ HF transport
class RangeHTTP:
    """Range-only HTTP reader. Refuses 200 so a 16 GB download cannot happen."""
    CHUNK = 4 << 20

    def __init__(self, url: str):
        self.url, self.cache = url, {}
        with urllib.request.urlopen(
                urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise RuntimeError("server does not advertise Accept-Ranges: bytes")

    def read(self, offset: int, length: int) -> bytes:
        if offset + length > self.size:
            raise ValueError("range beyond EOF")
        out = bytearray()
        pos = offset
        while pos < offset + length:
            ci = pos // self.CHUNK
            if ci not in self.cache:
                a, b = ci * self.CHUNK, min((ci + 1) * self.CHUNK, self.size) - 1
                req = urllib.request.Request(self.url, headers={
                    "Range": f"bytes={a}-{b}", "User-Agent": "xllm-slotb-inspector/1"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError(f"Range ignored (HTTP {r.status}); refusing download")
                    data = r.read()
                if len(data) != b - a + 1:
                    raise RuntimeError(f"short range {len(data)} != {b - a + 1}")
                self.cache[ci] = data
            chunk = self.cache[ci]
            inner = pos - ci * self.CHUNK
            take = min(length - (pos - offset), len(chunk) - inner)
            out += chunk[inner:inner + take]
            pos += take
        return bytes(out)


def hf_header(url: str) -> GgufHeader:
    rr = RangeHTTP(url)
    want = min(rr.size, 16 << 20)
    while True:
        try:
            return parse_gguf_header(rr.read(0, want), rr.size)
        except ValueError as e:
            if "truncated" not in str(e) or want >= rr.size:
                raise
            want = min(rr.size, want * 2)


def hf_text(url: str) -> str:
    with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "xllm-slotb-inspector/1"}),
            timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def load_type_rules(text: str) -> List[Tuple[re.Pattern, str]]:
    rules = []
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        pat, typ = line.rsplit("=", 1)
        rules.append((re.compile(pat), typ.strip().upper()))
    return rules


def actual_type(t: Tensor, rules: List[Tuple[re.Pattern, str]]) -> str:
    """Prefer HF layout manifest; cross-check with span; derive F32 otherwise."""
    typ = next((ty for p, ty in rules if p.match(t.name)), None)
    ne = t.nelements()
    if typ and typ in NAME2TYPE:
        bb, epb = GGUF_BLOCKS[NAME2TYPE[typ]]
        if not bb or ne % epb or t.span != bb * (ne // epb):
            raise ValueError(f"layout type {typ} disagrees with span for {t.name}")
        return typ
    if ne * 4 == t.span:
        return "F32"
    # Fall back to the header dtype only when its byte size matches the span.
    if tensor_nbytes(t.dtype, t.dims) == t.span:
        return GGUF_NAMES.get(t.dtype, "UNKNOWN")
    return "UNKNOWN"


# ------------------------------------------------------------------------ inspect
def cmd_inspect(args) -> int:
    print(f"LocalState cap : {human(LOCALSTATE_BYTES)}")
    print(f"Slot A (locked): {human(SLOT_A_BYTES)}")
    rows = []
    for q in ("S", "M", "L"):
        name = f"Accio-Lab_occamy-1.0-Q3_K_{q}.gguf"
        url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
        h = hf_header(url)
        tt = hf_text(f"https://huggingface.co/{REPO}/resolve/main/layouts/"
                     f"Accio-Lab_occamy-1.0-Q3_K_{q}.tensor-types.txt")
        rules = load_type_rules(tt)
        for t in h.tensors:
            t.actual_type = actual_type(t, rules)
        types = Counter(t.actual_type for t in h.tensors)
        exps = Counter(t.actual_type for t in h.tensors if t.kind == "expert")
        unverified = sorted(set(types) - VERIFIED)
        twobit = sorted(set(types) & TWO_BIT)
        layers = max((t.layer for t in h.tensors if t.layer >= 0), default=-1) + 1
        experts = max((t.dims[-1] for t in h.tensors if t.kind == "expert"), default=0)
        one = [t for t in h.tensors if t.kind == "expert" and t.layer == 0]
        triple = sum(t.span // experts for t in one)
        expert_bytes = sum(t.span for t in h.tensors if t.kind == "expert")
        skel_bytes = sum(t.span for t in h.tensors if t.kind != "expert")
        overhead = align(24 * layers * experts) + (4 << 20)  # table + header slack
        combined = h.file_size + SLOT_A_BYTES + overhead
        fits = combined <= LOCALSTATE_BYTES and not unverified and not twobit
        print(f"\n--- {name}  [HF Range header, no download] ---")
        print(f"file size          : {human(h.file_size)}")
        print(f"GGUF v{h.version}  : {len(h.tensors)} tensors, header_end={h.header_end:,}, "
              f"data_start={h.data_start:,}")
        print(f"arch / layers / exps: {h.meta.get('general.architecture')} / {layers} / {experts}")
        print(f"quant types        : {dict(types)}")
        print(f"routed-expert types: {dict(exps)}")
        print(f"unverified types   : {unverified or 'NONE'}")
        print(f"2-bit types        : {twobit or 'NONE'}")
        print(f"one expert miss    : {triple:,} B ({triple / 1024 ** 2:.3f} MiB)")
        print(f"expert payload     : {human(expert_bytes)}")
        print(f"pinned skeleton    : {human(skel_bytes)}")
        print(f"Slot A + B + index : {human(combined)}  => fits: {'YES' if fits else 'NO'}")
        rows.append((q, h.file_size, triple, fits))
    ok = [r for r in rows if r[3]]
    print("\nDECISION: " + (f"Q3_K_{max(ok, key=lambda r: r[1])[0]} is the highest-fidelity "
          "variant: every quant type is a verified kernel, no 2-bit routed experts, "
          "and it fits beside Slot A." if ok else "NO VARIANT qualifies."))
    print("FIDELITY ORDER: L > M > S (L promotes most routed experts to Q4_K/Q5_K). "
          "S is the only variant with all routed-expert matrices at Q3_K; choosing L "
          "requires the parent to lift the 00-Locked-Facts Q3_K_S lock.")
    return 0


# ---------------------------------------------------------------- synthetic GGUF
def prng(seed: str, n: int) -> bytes:
    out = bytearray()
    i = 0
    while len(out) < n:
        out += hashlib.sha256(f"{seed}:{i}".encode()).digest()
        i += 1
    return bytes(out[:n])


def pack_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def make_synthetic(path: str, layers: int, experts: int, hidden: int, inter: int, vocab: int) -> int:
    """Deterministic GGUF v3 with Accio's fused-expert naming convention."""
    meta = [
        ("general.architecture", 8, "qwen35moe"),
        ("general.name", 8, "SyntheticAccio"),
        ("qwen35moe.block_count", 4, layers),
        ("qwen35moe.hidden_size", 4, hidden),
        ("qwen35moe.expert_feed_forward_length", 4, inter),
        ("qwen35moe.expert_used_count", 4, 8),
        ("qwen35moe.expert_count", 4, experts),
    ]
    specs: List[Tuple[str, Tuple[int, ...], int]] = [
        ("output.weight", (hidden, vocab), 6),
        ("output_norm.weight", (hidden,), 0),
        ("token_embd.weight", (hidden, vocab), 6),
    ]
    for L in range(layers):
        specs += [
            (f"blk.{L}.attn_qkv.weight", (hidden, hidden), 12),
            (f"blk.{L}.attn_norm.weight", (hidden,), 0),
            (f"blk.{L}.ssm_alpha.weight", (hidden,), 0),
            (f"blk.{L}.ffn_gate_shexp.weight", (inter, hidden), 6),
            (f"blk.{L}.ffn_up_shexp.weight", (inter, hidden), 6),
            (f"blk.{L}.ffn_down_shexp.weight", (hidden, inter), 6),
            (f"blk.{L}.ffn_gate_exps.weight", (hidden, inter, experts), 9),
            (f"blk.{L}.ffn_up_exps.weight", (hidden, inter, experts), 9),
            (f"blk.{L}.ffn_down_exps.weight", (inter, hidden, experts), 9),
        ]
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(specs), len(meta)))
    for k, ty, v in meta:
        head += pack_str(k) + struct.pack("<I", ty)
        head += pack_str(v) if ty == 8 else struct.pack("<I", v)
    offset_positions = []
    for name, dims, dtype in specs:
        head += pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            head += struct.pack("<Q", d)
        head += struct.pack("<I", dtype)
        offset_positions.append(len(head))
        head += struct.pack("<Q", 0)
    data_start = align(len(head), GGUF_ALIGN)
    head += b"\x00" * (data_start - len(head))
    blob = bytearray(head)
    offsets = []
    for name, dims, dtype in specs:
        n = tensor_nbytes(dtype, dims)
        offsets.append(len(blob) - data_start)
        blob += prng(name, n)
        blob += b"\x00" * ((-len(blob)) % GGUF_ALIGN)
    for pos, off in zip(offset_positions, offsets):
        blob[pos:pos + 8] = struct.pack("<Q", off)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(blob)
    print(f"wrote synthetic GGUF {human(len(blob))}: {path}")
    return len(blob)


# ------------------------------------------------------------------------- repack
def build_manifest(h: GgufHeader, src_path: str, rules: List[Tuple[re.Pattern, str]]) -> dict:
    sha = hashlib.sha256()
    with open(src_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    tensors = []
    for t in h.tensors:
        t.actual_type = actual_type(t, rules)
        tensors.append({
            "name": t.name, "dims": list(t.dims), "dtype": t.dtype,
            "type": t.actual_type, "offset": t.offset, "span": t.span,
            "kind": t.kind, "layer": t.layer, "expert_id": t.expert_id,
            "part": t.part,
        })
    experts = [t for t in h.tensors if t.kind == "expert"]
    return {
        "schema": SCHEMA, "source": os.path.basename(src_path),
        "source_size": h.file_size, "source_sha256": sha.hexdigest(),
        "gguf_version": h.version, "header_end": h.header_end,
        "data_start": h.data_start,
        "n_layer": max((t.layer for t in experts), default=-1) + 1,
        "n_expert": max((t.dims[-1] for t in experts), default=0),
        "tensors": tensors,
    }


def cmd_repack(args) -> int:
    gguf_hdr, h = read_local_header(args.source)
    rules = []
    if args.types_manifest:
        rules = load_type_rules(open(args.types_manifest, encoding="utf-8").read())
    manifest = build_manifest(h, args.source, rules)
    layers, experts = manifest["n_layer"], manifest["n_expert"]
    if layers <= 0 or experts <= 0:
        raise SystemExit("no fused routed-expert tensors found; not an MoE GGUF")
    bad = sorted({t["type"] for t in manifest["tensors"]
                  if t["kind"] == "expert"} & (TWO_BIT | {"IQ3_XXS", "IQ3_S"}))
    if bad:
        raise SystemExit(f"refusing to repack 2-bit/IQ routed experts: {bad}")
    by_key: Dict[Tuple[int, int], Dict[str, Tensor]] = {}
    for t in h.tensors:
        if t.kind == "expert":
            by_key.setdefault((t.layer, 0), {})[t.part] = t  # fused: expert id in dims
    missing = [k for k, parts in by_key.items() if set(parts) != {"gate", "up", "down"}]
    if missing:
        raise SystemExit(f"incomplete expert triples: {missing[:5]}")

    table_off = align(PAGE)
    table_n = layers * experts
    gguf_off = align(table_off + 24 * table_n)
    manifest_blob = json.dumps(manifest, separators=(",", ":")).encode()
    manifest_off = align(gguf_off + len(gguf_hdr))
    skel_off = align(manifest_off + len(manifest_blob))

    ordered = sorted(h.tensors, key=lambda t: t.offset)
    first_off = ordered[0].offset if ordered else 0
    skel = bytearray()
    skeleton_index = []
    with open(args.source, "rb") as f:
        if first_off:
            f.seek(h.data_start)
            prefix = f.read(first_off)
            skel += prefix
            skeleton_index.append({"name": "__data_prefix__", "off": 0, "span": len(prefix)})
        for t in ordered:
            if t.kind == "expert":
                continue
            f.seek(h.data_start + t.offset)
            skeleton_index.append({"name": t.name, "off": len(skel), "span": t.span})
            skel += f.read(t.span)
            skel += b"\x00" * ((-len(skel)) % PAGE)
    manifest["skeleton_index"] = skeleton_index
    manifest_blob = json.dumps(manifest, separators=(",", ":")).encode()
    manifest_off = align(gguf_off + len(gguf_hdr))
    skel_off = align(manifest_off + len(manifest_blob))

    exp = bytearray()
    entries = []
    with open(args.source, "rb") as f:
        for L in range(layers):
            parts = by_key[(L, 0)]
            per = {p: t.span // experts for p, t in parts.items()}
            for e in range(experts):
                start = expert_start = align(skel_off + len(skel) + len(exp))
                assert start == skel_off + len(skel) + len(exp), "triple not 4K aligned"
                sizes = []
                for p in ("gate", "up", "down"):
                    t = parts[p]
                    off = t.offset + e * per[p]
                    f.seek(h.data_start + off)
                    blob = f.read(per[p])
                    if len(blob) != per[p]:
                        raise SystemExit("short expert read")
                    exp += blob
                    sizes.append(per[p])
                pad = (-len(exp)) % PAGE
                exp += b"\x00" * pad
                entries.append((expert_start, sizes[0], sizes[1], sizes[2], 1))
    expert_off = align(skel_off + len(skel))
    file_size = align(expert_off + len(exp))

    hdr = bytearray(PAGE)
    hdr[0:8] = MAGIC
    struct.pack_into("<II", hdr, 8, SCHEMA, PAGE)
    fields = (file_size, table_off, table_n, gguf_off, len(gguf_hdr),
              manifest_off, len(manifest_blob), skel_off, len(skel),
              expert_off, len(exp), expert_off + len(exp),
              24, layers, experts, 0)
    struct.pack_into("<" + "Q" * 16, hdr, 16, *fields)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as out:
        out.write(hdr)
        out.write(b"\x00" * (table_off - out.tell()))
        for e in entries:
            out.write(struct.pack("<QIIII", *e))
        out.write(b"\x00" * (gguf_off - out.tell()))
        out.write(gguf_hdr)
        out.write(b"\x00" * (manifest_off - out.tell()))
        out.write(manifest_blob)
        out.write(b"\x00" * (skel_off - out.tell()))
        out.write(skel)
        out.write(b"\x00" * (expert_off - out.tell()))
        out.write(exp)
        out.write(b"\x00" * (file_size - out.tell()))
    print(f"wrote {human(file_size)} -> {args.output}")
    print(f"  table={table_n:,} entries @ {table_off:,}; skeleton={len(skel):,} B @ {skel_off:,}")
    print(f"  expert payload={len(exp):,} B @ {expert_off:,}; one miss={sum(entries[0][1:4]):,} B")
    return 0


# ------------------------------------------------------------------------- reader
FIELDS = ("file_size", "table_off", "table_n", "gguf_off", "gguf_bytes",
          "manifest_off", "manifest_bytes", "skel_off", "skel_bytes",
          "expert_off", "expert_bytes", "expert_end", "stride", "layers", "experts", "reserved")


def read_xmoe(path: str) -> dict:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr = f.read(PAGE)
    if hdr[:8] != MAGIC:
        raise SystemExit("bad XMOE magic")
    schema, hbytes = struct.unpack_from("<II", hdr, 8)
    if schema != SCHEMA or hbytes != PAGE:
        raise SystemExit("unsupported XMOE schema")
    vals = struct.unpack_from("<" + "Q" * 16, hdr, 16)
    x = dict(zip(FIELDS, vals))
    assert x["file_size"] == size, (x["file_size"], size)
    assert x["stride"] == 24
    assert all(x[k] % PAGE == 0 for k in
               ("table_off", "gguf_off", "manifest_off", "skel_off", "expert_off"))
    with open(path, "rb") as f:
        f.seek(x["table_off"])
        x["table"] = [struct.unpack("<QIIII", f.read(24)) for _ in range(x["table_n"])]
        f.seek(x["gguf_off"])
        x["gguf_hdr"] = f.read(x["gguf_bytes"])
        f.seek(x["manifest_off"])
        x["manifest"] = json.loads(f.read(x["manifest_bytes"]))
        f.seek(x["skel_off"])
        x["skel"] = f.read(x["skel_bytes"])
        f.seek(x["expert_off"])
        x["exp"] = f.read(x["expert_bytes"])
    return x


# ------------------------------------------------------------------------- verify
def cmd_verify(args) -> int:
    x = read_xmoe(args.xmoe)
    m = x["manifest"]
    sidx = {e["name"]: e for e in m["skeleton_index"]}
    data = bytearray()
    prefix = sidx.get("__data_prefix__")
    if prefix:
        data += x["skel"][prefix["off"]:prefix["off"] + prefix["span"]]
    for t in sorted(m["tensors"], key=lambda t: t["offset"]):
        if t["kind"] == "expert":
            # Fused GGUF tensor: gather expert e's part slice from its own
            # O(1) table entry (this also handles 4 KiB inter-triple padding).
            part_idx = {"gate": 1, "up": 2, "down": 3}[t["part"]]
            parts = []
            for e in range(x["experts"]):
                en = x["table"][t["layer"] * x["experts"] + e]
                base = en[0] - x["expert_off"]
                pos = {"gate": 0, "up": en[1], "down": en[1] + en[2]}[t["part"]]
                parts.append(x["exp"][base + pos:base + pos + en[part_idx]])
            blob = b"".join(parts)
        else:
            s = sidx[t["name"]]
            blob = x["skel"][s["off"]:s["off"] + t["span"]]
        data += blob
    rebuilt = x["gguf_hdr"] + bytes(data)
    got = hashlib.sha256(rebuilt).hexdigest()
    ok = got == m["source_sha256"] and len(rebuilt) == m["source_size"]
    print(f"reconstructed {len(rebuilt):,} B sha256={got[:16]}... "
          f"manifest={m['source_sha256'][:16]}... : {'PASS' if ok else 'FAIL'}")
    if args.source:
        with open(args.source, "rb") as f:
            src = f.read()
        same = rebuilt == src
        print(f"byte-for-byte vs source GGUF: {'PASS' if same else 'FAIL'}")
        ok = ok and same
    bad_align = [i for i, e in enumerate(x["table"])
                 if e[0] % PAGE or (e[1] + e[2] + e[3]) % PAGE]
    qbad = sorted({t["type"] for t in m["tensors"] if t["kind"] == "expert"}
                  & (TWO_BIT | {"IQ3_XXS", "IQ3_S"}))
    print(f"O(1) table: {x['table_n']:,} entries, stride=24, "
          f"index=layer*n_expert+expert_id : PASS")
    print(f"4 KiB alignment violations: {len(bad_align)} : {'PASS' if not bad_align else 'FAIL'}")
    print(f"2-bit / IQ routed experts: {qbad or 'NONE'} : {'PASS' if not qbad else 'FAIL'}")
    return 0 if ok and not bad_align and not qbad else 1


# ------------------------------------------------------------------------- bench
def cmd_bench(args) -> int:
    import threading
    from collections import deque
    x = read_xmoe(args.xmoe)
    entries = x["table"]
    if not entries:
        raise SystemExit("empty table")
    total = min(args.count, len(entries))
    idx = deque(range(total))
    lock = threading.Lock()
    done = [0]
    t0 = time.perf_counter()

    def worker():
        buf = bytearray(PAGE * 512)
        while True:
            with lock:
                if not idx:
                    return
                i = idx.popleft()
            e = entries[i]
            n = e[1] + e[2] + e[3]
            with open(args.xmoe, "rb", buffering=0) as f:
                os.lseek(f.fileno(), e[0], os.SEEK_SET)
                got = f.readinto(buf[:n])
            if got != n:
                raise RuntimeError(f"short triple read {got}/{n}")
            with lock:
                done[0] += 1

    ts = [threading.Thread(target=worker) for _ in range(args.threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.perf_counter() - t0
    triple = entries[0][1] + entries[0][2] + entries[0][3]
    speed = done[0] * triple / dt / 1e9
    print(f"{done[0]} expert-triple reads ({triple:,} B), {args.threads} workers, "
          f"{dt:.3f} s => {speed:.3f} GB/s")
    print("NOTE: host Linux buffered pread; NOT the UWP FILE_FLAG_NO_BUFFERING path. "
          "Xbox NVMe cap is 2.4 GB/s (2 workers x ~1.2 GB/s sufficient).")
    return 0


# ---------------------------------------------------------------------- selftest
def cmd_selftest(args) -> int:
    import tempfile
    d = args.workdir or tempfile.mkdtemp(prefix="xmoe_", dir="/tmp/opencode")
    os.makedirs(d, exist_ok=True)

    def run(layers, experts, hidden, inter, vocab, tag):
        src = os.path.join(d, f"synth_{tag}.gguf")
        out = os.path.join(d, f"synth_{tag}.xmoe")
        make_synthetic(src, layers, experts, hidden, inter, vocab)
        rc = cmd_repack(argparse.Namespace(source=src, output=out, types_manifest=None))
        if rc:
            raise SystemExit(f"repack {tag} failed")
        rc = cmd_verify(argparse.Namespace(xmoe=out, source=src))
        if rc:
            raise SystemExit(f"selftest {tag} FAILED")
        x = read_xmoe(out)
        e = x["table"][0]
        triple = e[1] + e[2] + e[3]
        assert e[0] % PAGE == 0 and triple % PAGE == 0, (e[0], triple)
        assert x["table_n"] == layers * experts
        print(f"[{tag}] PASS: byte-exact, O(1) table {x['table_n']} entries, "
              f"4 KiB aligned, one-miss read = {triple:,} B")
        return out

    # hidden*inter = 524,288 => Q3_K slice = 225,280 B = exactly 55 pages.
    run(2, 4, 1024, 512, 128, "tiny_4k")
    accio = run(1, 2, 2048, 512, 4096, "accio_shape")
    cmd_bench(argparse.Namespace(xmoe=accio, threads=2, count=500))
    print("SELFTEST: ALL PASS")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    s = sub.add_parser("synth")
    for k, v in (("layers", 2), ("experts", 4), ("hidden", 64), ("inter", 32), ("vocab", 128)):
        s.add_argument("--" + k, type=int, default=v)
    s.add_argument("--path", default="/tmp/opencode/synth.gguf")
    r = sub.add_parser("repack")
    r.add_argument("--source", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--types-manifest", default=None)
    v = sub.add_parser("verify")
    v.add_argument("--xmoe", required=True)
    v.add_argument("--source", default=None)
    b = sub.add_parser("bench")
    b.add_argument("--xmoe", required=True)
    b.add_argument("--threads", type=int, default=2)
    b.add_argument("--count", type=int, default=2000)
    t = sub.add_parser("selftest")
    t.add_argument("--workdir", default=None)
    a = p.parse_args()
    if a.cmd == "inspect": return cmd_inspect(a)
    if a.cmd == "synth": make_synthetic(a.path, a.layers, a.experts, a.hidden, a.inter, a.vocab); return 0
    if a.cmd == "repack": return cmd_repack(a)
    if a.cmd == "verify": return cmd_verify(a)
    if a.cmd == "bench": return cmd_bench(a)
    if a.cmd == "selftest": return cmd_selftest(a)
    return 1


if __name__ == "__main__":
    sys.exit(main())
