#!/usr/bin/env python3
"""
pack_xmoe.py -- Streaming Phase 2A .xmoe repacker & verifier (< 64 MB RSS).

Produces the exact XMOEv1 binary format consumed by src/model/xmoe.{h,cpp}:
  page 0        header (MAGIC="XMOEv1\\0\\0", schema=1, page=4096, 16 uint64 fields)
  page 1..      O(1) table: layers * experts entries of <QIIII> (24 bytes each)
  ...           original GGUF header bytes [0, data_start)
  ...           JSON manifest (tensor layout, skeleton_index, source_sha256)
  ...           pinned skeleton payload (4096-B aligned per tensor)
  ...           expert payload: contiguous [gate|up|down] per (layer, expert_id),
                each triple starting and padded on a 4096-byte boundary.

Streams in <= 4 MiB chunks from either a local GGUF (--source) or HuggingFace
HTTP Range (--source-url), keeping peak RSS well under 256 MB.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import struct
import sys
import urllib.request
from typing import Dict, List, Optional, Tuple

PAGE = 4096
GGUF_ALIGN = 32
SCHEMA = 1
MAGIC = b"XMOEv1\x00\x00"
CHUNK_SIZE = 4 << 20  # 4 MiB streaming buffer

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
VERIFIED_TYPES = {"F32", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
FIELDS = (
    "file_size", "table_off", "table_n", "gguf_off", "gguf_bytes",
    "manifest_off", "manifest_bytes", "skel_off", "skel_bytes",
    "expert_off", "expert_bytes", "expert_end", "stride", "layers", "experts", "reserved",
)


def align(x: int, a: int = PAGE) -> int:
    return (x + a - 1) // a * a


def tensor_nbytes(dtype: int, dims: Tuple[int, ...]) -> int:
    bb, epb = GGUF_BLOCKS.get(dtype, (0, 1))
    if not bb:
        return 0
    ne = 1
    for d in dims:
        ne *= d
    return ((ne + epb - 1) // epb) * bb


class _Cursor:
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
    def string(self) -> str: return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, etype: int):
        simple = {
            0: self.u8, 1: self.i8, 2: self.u16, 3: self.i16, 4: self.u32,
            5: self.i32, 6: self.f32, 7: self.u8, 8: self.string,
            10: self.u64, 11: self.i64, 12: self.f64,
        }
        if etype in simple:
            return bool(simple[etype]()) if etype == 7 else simple[etype]()
        if etype == 9:
            sub, n = self.u32(), self.u64()
            if n > (1 << 26):
                raise ValueError("insane GGUF array")
            return [self.value(sub) for _ in range(n)]
        raise ValueError(f"bad GGUF value type {etype}")


def parse_gguf_header(buf: bytes, file_size: int) -> dict:
    c = _Cursor(buf)
    if buf[:4] != b"GGUF":
        raise ValueError("bad GGUF magic")
    c.o = 4
    version = c.u32()
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    n_tensors, n_kv = c.u64(), c.u64()
    meta = {}
    for _ in range(n_kv):
        k, et = c.string(), c.u32()
        meta[k] = c.value(et)
    tensors = []
    for _ in range(n_tensors):
        name, nd = c.string(), c.u32()
        dims = tuple(c.u64() for _ in range(nd))
        dtype, offset = c.u32(), c.u64()
        m = EXPERT_RE.match(name)
        kind = "expert" if m else "skeleton"
        layer = int(m.group(1)) if m else -1
        part = m.group(2) if m else ""
        tensors.append({
            "name": name, "dims": dims, "dtype": dtype, "offset": offset,
            "kind": kind, "layer": layer, "part": part,
        })
    header_end = c.o
    data_start = align(header_end, GGUF_ALIGN)
    ordered = sorted(tensors, key=lambda t: t["offset"])
    for i, t in enumerate(ordered):
        end = ordered[i + 1]["offset"] if i + 1 < len(ordered) else file_size - data_start
        t["span"] = max(0, end - t["offset"])
        t["nbytes"] = tensor_nbytes(t["dtype"], t["dims"])
        if t["kind"] == "expert":
            n_exp = t["dims"][-1] if t["dims"] else 0
            per = t["span"] // n_exp if n_exp else 0
            if not per or per * n_exp != t["span"]:
                raise ValueError(f"fused expert not evenly divisible: {t['name']}")
    return {
        "version": version, "meta": meta, "tensors": tensors,
        "header_end": header_end, "data_start": data_start, "file_size": file_size,
    }


def load_type_rules(text: str) -> List[Tuple[re.Pattern, str]]:
    rules = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        pat, tname = ln.split("=", 1)
        rules.append((re.compile(pat.strip()), tname.strip().upper()))
    return rules


def resolve_actual_type(t: dict, rules: List[Tuple[re.Pattern, str]]) -> str:
    for pat, tname in rules:
        if pat.match(t["name"]):
            return tname
    return GGUF_NAMES.get(t["dtype"], f"TYPE_{t['dtype']}")


class LocalSource:
    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)
        self.size = os.path.getsize(path)
        self.f = open(path, "rb")

    def read_at(self, offset: int, length: int) -> bytes:
        self.f.seek(offset)
        out = self.f.read(length)
        if len(out) != length:
            raise IOError(f"short read at {offset}: got {len(out)}/{length}")
        return out

    def close(self) -> None:
        self.f.close()


class BoundedRangeHTTP:
    """Bounded-memory HTTP Range reader (<= 16 MiB cache)."""

    def __init__(self, url: str, chunk: int = CHUNK_SIZE, max_cached: int = 4):
        self.url = url
        self.name = os.path.basename(url.split("?", 1)[0])
        self.chunk = chunk
        self.max_cached = max_cached
        self.cache: Dict[int, bytes] = {}
        self.order: List[int] = []
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "xmoe-packer/1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise RuntimeError("HTTP server does not advertise Accept-Ranges: bytes")

    def _fetch_chunk(self, ci: int) -> bytes:
        if ci in self.cache:
            return self.cache[ci]
        a = ci * self.chunk
        b = min((ci + 1) * self.chunk, self.size) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "xmoe-packer/1"}
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    if r.status != 206:
                        raise RuntimeError(f"expected 206 Partial Content, got {r.status}")
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError(f"short range {len(data)} != {b - a + 1}")
                self.cache[ci] = data
                self.order.append(ci)
                while len(self.order) > self.max_cached:
                    evict = self.order.pop(0)
                    self.cache.pop(evict, None)
                return data
            except Exception:
                if attempt == 4:
                    raise
        raise RuntimeError("unreachable")

    def read_at(self, offset: int, length: int) -> bytes:
        if offset + length > self.size:
            raise ValueError(f"range {offset}+{length} > {self.size}")
        out = bytearray()
        pos = offset
        end = offset + length
        while pos < end:
            ci = pos // self.chunk
            c = self._fetch_chunk(ci)
            in_off = pos - ci * self.chunk
            take = min(end - pos, len(c) - in_off)
            out += c[in_off:in_off + take]
            pos += take
        return bytes(out)

    def close(self) -> None:
        self.cache.clear()
        self.order.clear()


def read_header_from_source(src) -> Tuple[bytes, dict]:
    want = min(src.size, 16 << 20)
    buf = src.read_at(0, want)
    while True:
        try:
            h = parse_gguf_header(buf, src.size)
            return buf[:h["data_start"]], h
        except ValueError as exc:
            if "truncated" not in str(exc) or want >= src.size:
                raise
            want = min(src.size, want * 2)
            buf = src.read_at(0, want)


def stream_copy(src, src_off: int, dst_f, total: int, hasher=None) -> None:
    rem = total
    pos = src_off
    while rem > 0:
        n = min(rem, CHUNK_SIZE)
        blk = src.read_at(pos, n)
        if hasher is not None:
            hasher.update(blk)
        dst_f.write(blk)
        pos += n
        rem -= n


def hash_source_range(src, src_off: int, total: int) -> str:
    h = hashlib.sha256()
    rem = total
    pos = src_off
    while rem > 0:
        n = min(rem, CHUNK_SIZE)
        h.update(src.read_at(pos, n))
        pos += n
        rem -= n
    return h.hexdigest()


def pack_streaming(
    src,
    output_path: str,
    rules: List[Tuple[re.Pattern, str]],
    source_sha256: str = "",
    allow_unverified: bool = False,
) -> dict:
    gguf_hdr, h = read_header_from_source(src)
    tensors_meta = []
    for t in h["tensors"]:
        atype = resolve_actual_type(t, rules)
        tensors_meta.append({
            "name": t["name"],
            "dims": list(t["dims"]),
            "dtype": t["dtype"],
            "type": atype,
            "offset": t["offset"],
            "span": t["span"],
            "kind": t["kind"],
            "layer": t["layer"],
            "expert_id": -1,
            "part": t["part"],
        })

    experts_list = [t for t in h["tensors"] if t["kind"] == "expert"]
    layers = max((t["layer"] for t in experts_list), default=-1) + 1
    experts = max((t["dims"][-1] for t in experts_list), default=0)
    if layers <= 0 or experts <= 0:
        raise ValueError("no fused routed-expert tensors found; not an MoE GGUF")

    if not allow_unverified:
        bad = sorted({t["type"] for t in tensors_meta} - VERIFIED_TYPES)
        if bad:
            raise ValueError(f"unsupported quant types present: {bad}")

    by_layer: Dict[int, Dict[str, dict]] = {}
    for t in h["tensors"]:
        if t["kind"] == "expert":
            by_layer.setdefault(t["layer"], {})[t["part"]] = t
    missing = [L for L in range(layers) if set(by_layer.get(L, {})) != {"gate", "up", "down"}]
    if missing:
        raise ValueError(f"incomplete expert triples for layers: {missing[:5]}")

    ordered = sorted(h["tensors"], key=lambda t: t["offset"])
    first_off = ordered[0]["offset"] if ordered else 0

    skeleton_index = []
    skel_cursor = 0
    if first_off:
        skeleton_index.append({"name": "__data_prefix__", "off": 0, "span": first_off})
        skel_cursor += first_off
    for t in ordered:
        if t["kind"] == "expert":
            continue
        skeleton_index.append({"name": t["name"], "off": skel_cursor, "span": t["span"]})
        skel_cursor += t["span"]
        skel_cursor += (-skel_cursor) % PAGE
    skel_bytes = align(skel_cursor)

    if not source_sha256 and isinstance(src, LocalSource):
        sha = hashlib.sha256()
        pos = 0
        while pos < src.size:
            n = min(CHUNK_SIZE, src.size - pos)
            sha.update(src.read_at(pos, n))
            pos += n
        source_sha256 = sha.hexdigest()

    manifest = {
        "schema": SCHEMA,
        "source": src.name,
        "source_size": h["file_size"],
        "source_sha256": source_sha256,
        "gguf_version": h["version"],
        "header_end": h["header_end"],
        "data_start": h["data_start"],
        "n_layer": layers,
        "n_expert": experts,
        "tensors": tensors_meta,
        "skeleton_index": skeleton_index,
    }
    manifest_blob = json.dumps(manifest, separators=(",", ":")).encode("utf-8")

    table_off = align(PAGE)
    table_n = layers * experts
    gguf_off = align(table_off + 24 * table_n)
    manifest_off = align(gguf_off + len(gguf_hdr))
    skel_off = align(manifest_off + len(manifest_blob))
    expert_off = align(skel_off + skel_bytes)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    entries = []
    with open(output_path, "wb") as out:
        # Reserve header + table + gguf_hdr + manifest region up front.
        out.write(b"\x00" * skel_off)

        # Stream skeleton tensors directly from source.
        if first_off:
            stream_copy(src, h["data_start"], out, first_off)
        for t in ordered:
            if t["kind"] == "expert":
                continue
            stream_copy(src, h["data_start"] + t["offset"], out, t["span"])
            pad = (-out.tell()) % PAGE
            if pad:
                out.write(b"\x00" * pad)
        if out.tell() < expert_off:
            out.write(b"\x00" * (expert_off - out.tell()))
        assert out.tell() == expert_off, f"{out.tell()} != {expert_off}"

        # Stream each (layer, expert_id) [gate|up|down] triple directly.
        for L in range(layers):
            parts = by_layer[L]
            per = {p: parts[p]["span"] // experts for p in ("gate", "up", "down")}
            for e in range(experts):
                start = out.tell()
                assert start % PAGE == 0
                sizes = []
                for p in ("gate", "up", "down"):
                    t = parts[p]
                    stream_copy(src, h["data_start"] + t["offset"] + e * per[p], out, per[p])
                    sizes.append(per[p])
                pad = (-out.tell()) % PAGE
                if pad:
                    out.write(b"\x00" * pad)
                entries.append((start, sizes[0], sizes[1], sizes[2], 1))
                if (e + 1) % 64 == 0 and L % 10 == 0:
                    pass

        expert_end = out.tell()
        expert_bytes = expert_end - expert_off
        file_size = align(expert_end)
        if file_size > expert_end:
            out.write(b"\x00" * (file_size - expert_end))

        # Write header, O(1) table, GGUF header, and JSON manifest.
        hdr = bytearray(PAGE)
        hdr[0:8] = MAGIC
        struct.pack_into("<II", hdr, 8, SCHEMA, PAGE)
        fields = (
            file_size, table_off, table_n, gguf_off, len(gguf_hdr),
            manifest_off, len(manifest_blob), skel_off, skel_bytes,
            expert_off, expert_bytes, expert_end,
            24, layers, experts, 0,
        )
        struct.pack_into("<" + "Q" * 16, hdr, 16, *fields)
        out.seek(0)
        out.write(hdr)

        out.seek(table_off)
        for en in entries:
            out.write(struct.pack("<QIIII", *en))

        out.seek(gguf_off)
        out.write(gguf_hdr)

        out.seek(manifest_off)
        out.write(manifest_blob)

    return {
        "file_size": file_size,
        "layers": layers,
        "experts": experts,
        "table_entries": table_n,
        "skel_bytes": skel_bytes,
        "expert_bytes": expert_bytes,
        "one_triple_bytes": sum(entries[0][1:4]),
        "source_sha256": source_sha256,
    }


def read_xmoe_meta(path: str) -> dict:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr = f.read(PAGE)
        if hdr[:8] != MAGIC:
            raise ValueError("bad XMOE magic")
        schema, hbytes = struct.unpack_from("<II", hdr, 8)
        if schema != SCHEMA or hbytes != PAGE:
            raise ValueError("unsupported XMOE schema")
        vals = struct.unpack_from("<" + "Q" * 16, hdr, 16)
        x = dict(zip(FIELDS, vals))
        if x["file_size"] != size or x["stride"] != 24:
            raise ValueError("header size/stride mismatch")
        for k in ("table_off", "gguf_off", "manifest_off", "skel_off", "expert_off"):
            if x[k] % PAGE != 0:
                raise ValueError(f"unaligned {k}: {x[k]}")
        f.seek(x["table_off"])
        raw_tbl = f.read(x["table_n"] * 24)
        x["table"] = [struct.unpack_from("<QIIII", raw_tbl, i * 24) for i in range(x["table_n"])]
        f.seek(x["manifest_off"])
        x["manifest"] = json.loads(f.read(x["manifest_bytes"]).decode("utf-8"))
    return x


def cmd_sample_hashes(args) -> int:
    src = LocalSource(args.source)
    try:
        _, h = read_header_from_source(src)
        sha = hashlib.sha256()
        pos = 0
        while pos < src.size:
            n = min(CHUNK_SIZE, src.size - pos)
            sha.update(src.read_at(pos, n))
            pos += n

        ordered = sorted(h["tensors"], key=lambda t: t["offset"])
        skel_hashes = {}
        for t in ordered:
            if t["kind"] == "expert":
                continue
            skel_hashes[t["name"]] = hash_source_range(src, h["data_start"] + t["offset"], t["span"])

        experts_list = [t for t in h["tensors"] if t["kind"] == "expert"]
        layers = max((t["layer"] for t in experts_list), default=-1) + 1
        experts = max((t["dims"][-1] for t in experts_list), default=0)
        by_layer: Dict[int, Dict[str, dict]] = {}
        for t in experts_list:
            by_layer.setdefault(t["layer"], {})[t["part"]] = t

        rng = random.Random(args.seed)
        if args.all:
            coords = [(L, e) for L in range(layers) for e in range(experts)]
        else:
            coords = sorted({(rng.randrange(layers), rng.randrange(experts)) for _ in range(args.samples)})
            if (0, 0) not in coords:
                coords.insert(0, (0, 0))
            if (layers - 1, experts - 1) not in coords:
                coords.append((layers - 1, experts - 1))

        exp_hashes = []
        for L, e in coords:
            parts = by_layer[L]
            item = {"layer": L, "expert": e}
            for p in ("gate", "up", "down"):
                t = parts[p]
                per = t["span"] // experts
                item[p] = hash_source_range(src, h["data_start"] + t["offset"] + e * per, per)
            exp_hashes.append(item)

        out = {
            "source": src.name,
            "source_size": src.size,
            "source_sha256": sha.hexdigest(),
            "skeleton_hashes": skel_hashes,
            "expert_hashes": exp_hashes,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {len(skel_hashes)} skeleton + {len(exp_hashes)} expert hashes -> {args.output}")
        return 0
    finally:
        src.close()


def cmd_verify(args) -> int:
    x = read_xmoe_meta(args.xmoe)
    m = x["manifest"]
    bad_align = [i for i, e in enumerate(x["table"]) if e[0] % PAGE != 0]
    if bad_align:
        raise SystemExit(f"4 KiB alignment violations: {len(bad_align)}")
    bad_q = sorted({t["type"] for t in m["tensors"]} - VERIFIED_TYPES)
    if bad_q:
        raise SystemExit(f"unverified quant types in manifest: {bad_q}")

    sidx = {e["name"]: e for e in m["skeleton_index"]}
    x_src = LocalSource(args.xmoe)
    try:
        if args.source:
            src = LocalSource(args.source)
            try:
                _, h = read_header_from_source(src)
                for t in h["tensors"]:
                    if t["kind"] == "expert":
                        continue
                    s = sidx[t["name"]]
                    hx = hash_source_range(x_src, x["skel_off"] + s["off"], t["span"])
                    hs = hash_source_range(src, h["data_start"] + t["offset"], t["span"])
                    if hx != hs:
                        raise SystemExit(f"skeleton mismatch: {t['name']}")

                by_layer: Dict[int, Dict[str, dict]] = {}
                for t in h["tensors"]:
                    if t["kind"] == "expert":
                        by_layer.setdefault(t["layer"], {})[t["part"]] = t
                rng = random.Random(args.seed)
                coords = (
                    [(L, e) for L in range(x["layers"]) for e in range(x["experts"])]
                    if args.all
                    else sorted({(rng.randrange(x["layers"]), rng.randrange(x["experts"])) for _ in range(args.samples)})
                )
                for L, e in coords:
                    en = x["table"][L * x["experts"] + e]
                    parts = by_layer[L]
                    off_in_triple = 0
                    for p_idx, p in enumerate(("gate", "up", "down"), start=1):
                        t = parts[p]
                        per = t["span"] // x["experts"]
                        assert en[p_idx] == per
                        hx = hash_source_range(x_src, en[0] + off_in_triple, per)
                        hs = hash_source_range(src, h["data_start"] + t["offset"] + e * per, per)
                        if hx != hs:
                            raise SystemExit(f"expert mismatch L={L} e={e} part={p}")
                        off_in_triple += per
                print(f"VERIFY PASS (source): {len(sidx)} skeleton + {len(coords)} expert triples bit-exact")
            finally:
                src.close()
        elif args.sample_hashes:
            with open(args.sample_hashes, encoding="utf-8") as hf:
                ref = json.load(hf)
            if ref["source_size"] != m["source_size"]:
                raise SystemExit("source_size mismatch")
            if m["source_sha256"] and ref["source_sha256"] != m["source_sha256"]:
                raise SystemExit("source_sha256 mismatch")
            for name, want_h in ref["skeleton_hashes"].items():
                s = sidx[name]
                got_h = hash_source_range(x_src, x["skel_off"] + s["off"], s["span"])
                if got_h != want_h:
                    raise SystemExit(f"skeleton hash mismatch: {name}")
            for item in ref["expert_hashes"]:
                L, e = item["layer"], item["expert"]
                en = x["table"][L * x["experts"] + e]
                off_in_triple = 0
                for p_idx, p in enumerate(("gate", "up", "down"), start=1):
                    got_h = hash_source_range(x_src, en[0] + off_in_triple, en[p_idx])
                    if got_h != item[p]:
                        raise SystemExit(f"expert hash mismatch L={L} e={e} part={p}")
                    off_in_triple += en[p_idx]
            print(f"VERIFY PASS (sample-hashes): {len(ref['skeleton_hashes'])} skeleton + {len(ref['expert_hashes'])} expert triples bit-exact")
        else:
            print(f"VERIFY PASS (structural): {x['table_n']} entries, 4 KiB aligned, quants ok")
    finally:
        x_src.close()
    return 0


def cmd_pack(args) -> int:
    rules = []
    if args.types_manifest:
        with open(args.types_manifest, encoding="utf-8") as f:
            rules = load_type_rules(f.read())
    src = LocalSource(args.source) if args.source else BoundedRangeHTTP(args.source_url)
    try:
        info = pack_streaming(
            src, args.output, rules,
            source_sha256=args.source_sha256 or "",
            allow_unverified=args.allow_unverified,
        )
        print(json.dumps(info, indent=2))
        return 0
    finally:
        src.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--source")
    grp.add_argument("--source-url")
    p.add_argument("--output", required=True)
    p.add_argument("--types-manifest", default=None)
    p.add_argument("--source-sha256", default="")
    p.add_argument("--allow-unverified", action="store_true")

    sh = sub.add_parser("sample-hashes")
    sh.add_argument("--source", required=True)
    sh.add_argument("--output", required=True)
    sh.add_argument("--samples", type=int, default=24)
    sh.add_argument("--seed", type=int, default=42)
    sh.add_argument("--all", action="store_true")

    v = sub.add_parser("verify")
    v.add_argument("--xmoe", required=True)
    v.add_argument("--source", default=None)
    v.add_argument("--sample-hashes", default=None)
    v.add_argument("--samples", type=int, default=24)
    v.add_argument("--seed", type=int, default=42)
    v.add_argument("--all", action="store_true")

    args = ap.parse_args()
    if args.cmd == "pack":
        return cmd_pack(args)
    if args.cmd == "sample-hashes":
        return cmd_sample_hashes(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
