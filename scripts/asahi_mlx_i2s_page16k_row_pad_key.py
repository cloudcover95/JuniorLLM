#!/usr/bin/env python3
"""JTR1 -> 16 KiB page-aligned row I2_S key (Asahi MLX probe). Stdlib only. Rate 0.05.

Roadmap anchor: JuniorHome docs/ROADMAP.md item 4, "Asahi MLX -- probe only
from automations" (also JuniorLLM docs/INJECT_HW.md class asahi). Asahi Linux
on Apple Silicon uses 16 KiB pages, so a weight row mapped for the GPU should
start on a 16 KiB boundary. New capability: lay each matrix row of a JTR1
trit payload into I2_S bytes, pad every row to a page multiple, and key the
layout plus its offset table. Pure bytes: no hardware call, no driver, no
download, no GGUF read.

Codes: -1 -> 0b00, 0 -> 0b01, +1 -> 0b10 (0b11 reserved, rejected), 4 trits
per byte, first trit in the top 2 bits. Row pad byte 0x55 (four zero trits).
JTR1 frame (not GGUF): magic JTR1 + gamma f32 LE + n u32 LE + 2-bit payload.

Flags: bind 127.0.0.1 only (named, never opened). mint/socket/layer_one/
fetch/ue5_launch false.
Close rule: sha256(prev || pack || text)[:16]; pack = page-aligned bytes.
Ports touched: Home, OSai, FieldCore, Flagstaff, JuniorLLM.
Compatible engines: BitNet-mlx, JuniorLLM, bitnet.cpp (I2_S row layout).
Buddy: Winsor & Quant Error owns the quant-error bound; this file is the
pack/key side only and imports or wraps no other file.

Usage: python3 asahi_mlx_i2s_page16k_row_pad_key.py --selftest
       python3 asahi_mlx_i2s_page16k_row_pad_key.py --rows 3 --cols 70000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys

RATE = 0.05
BIND = "127.0.0.1"
MINT = SOCKET = LAYER_ONE = FETCH = UE5_LAUNCH = False
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
ENGINES = ("BitNet-mlx", "JuniorLLM", "bitnet.cpp (I2_S row layout)")
MAGIC = b"JTR1"
HDR = struct.Struct("<4sfI")
PAGE = 16384
PAD = 0x55
ENC = {-1: 0, 0: 1, 1: 2}
DEC = {0: -1, 1: 0, 2: 1}


def pack_jtr1(trits, gamma):
    codes = [{0: 0, 1: 1, -1: 2}[t] for t in trits]
    codes += [0] * ((-len(codes)) % 4)
    body = bytearray()
    for i in range(0, len(codes), 4):
        a, b, c, d = codes[i:i + 4]
        body.append((a << 6) | (b << 4) | (c << 2) | d)
    return HDR.pack(MAGIC, gamma, len(trits)) + bytes(body)


def parse_jtr1(blob):
    if len(blob) < HDR.size:
        raise ValueError("short")
    magic, gamma, n = HDR.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError("magic")
    body = blob[HDR.size:]
    if len(body) != (n + 3) // 4:
        raise ValueError("length")
    dec = {0: 0, 1: 1, 2: -1}
    out = []
    for b in body:
        for s in (6, 4, 2, 0):
            c = (b >> s) & 3
            if c == 3:
                raise ValueError("reserved_code")
            out.append(dec[c])
    return gamma, out[:n]


def row_bytes(row):
    t = list(row) + [0] * ((-len(row)) % 4)
    return bytes((ENC[t[i]] << 6) | (ENC[t[i + 1]] << 4) | (ENC[t[i + 2]] << 2)
                 | ENC[t[i + 3]] for i in range(0, len(t), 4))


def layout(cols, page=PAGE):
    """Return (raw row bytes, padded row stride)."""
    raw = (cols + 3) // 4
    return raw, ((raw + page - 1) // page) * page


def to_pages(trits, rows, cols, page=PAGE):
    if rows * cols != len(trits):
        raise ValueError("shape")
    if page <= 0 or page % 4:
        raise ValueError("page")
    raw, stride = layout(cols, page)
    out = bytearray()
    for r in range(rows):
        rb = row_bytes(trits[r * cols:(r + 1) * cols])
        out += rb + bytes([PAD]) * (stride - len(rb))
    return bytes(out)


def from_pages(data, rows, cols, page=PAGE):
    raw, stride = layout(cols, page)
    if len(data) != rows * stride:
        raise ValueError("length")
    out = []
    for r in range(rows):
        row = data[r * stride:r * stride + raw]
        if any(b != PAD for b in data[r * stride + raw:(r + 1) * stride]):
            raise ValueError("pad")
        vals = []
        for b in row:
            for s in (6, 4, 2, 0):
                c = (b >> s) & 3
                if c == 3:
                    raise ValueError("reserved_code")
                vals.append(DEC[c])
        out.extend(vals[:cols])
    return out


def close_rule(prev, pack, text):
    return hashlib.sha256(prev.encode() + pack + text.encode()).hexdigest()[:16]


def build_key(blob, rows, cols, page=PAGE, prev="0" * 16, text="jtr1|asahi16k|0.05"):
    if BIND != "127.0.0.1" or MINT or SOCKET or LAYER_ONE or FETCH or UE5_LAUNCH:
        return {"ok": False, "why": "flags"}
    try:
        gamma, trits = parse_jtr1(blob)
        packed = to_pages(trits, rows, cols, page)
        back = from_pages(packed, rows, cols, page)
    except ValueError as e:
        return {"ok": False, "why": str(e)}
    raw, stride = layout(cols, page)
    return {"ok": back == trits, "rows": rows, "cols": cols, "page": page,
            "row_raw_bytes": raw, "row_stride": stride,
            "offsets": [r * stride for r in range(rows)],
            "aligned": all(r * stride % page == 0 for r in range(rows)),
            "gamma": gamma, "pack": packed.hex(), "prev": prev,
            "tip": close_rule(prev, packed, text), "rate": RATE, "held": True,
            "bind": BIND, "ports": list(PORTS), "engines": list(ENGINES), "text": text}


def selftest():
    rng = random.Random(11)
    ok = True
    for rows, cols, page in ((1, 1, 16), (2, 5, 16), (3, 64, 16), (2, 70, 32), (2, 70, 16384)):
        t = [rng.choice((-1, 0, 1)) for _ in range(rows * cols)]
        k = build_key(pack_jtr1(t, 0.25), rows, cols, page)
        ok &= k["ok"] and k["aligned"]
        ok &= len(k["pack"]) // 2 == rows * k["row_stride"]
        ok &= k["row_stride"] % page == 0 and k["row_stride"] >= k["row_raw_bytes"]
    t = [1, -1, 0, 1, 0, 0, 0, 0]
    p = to_pages(t, 2, 4, 16)
    ok &= len(p) == 32 and p[0] == 0b10000110 and p[1:16] == bytes([PAD]) * 15
    ok &= p[16] == 0b01010101
    blob = pack_jtr1([1, -1, 0, 1], 0.5)
    a = build_key(blob, 1, 4, 16)
    b = build_key(blob, 1, 4, 16, a["tip"], "next")
    ok &= a["tip"] != b["tip"] and len(a["tip"]) == 16
    ok &= a["tip"] == close_rule("0" * 16, bytes.fromhex(a["pack"]), a["text"])
    ok &= not build_key(blob, 2, 4, 16)["ok"]
    ok &= not build_key(b"JTR2" + blob[4:], 1, 4, 16)["ok"]
    ok &= not build_key(blob + b"\x00", 1, 4, 16)["ok"]
    bad = bytearray(to_pages(t, 2, 4, 16))
    bad[5] = 0
    try:
        from_pages(bytes(bad), 2, 4, 16)
        ok = False
    except ValueError:
        pass
    ok &= RATE == 0.05 and BIND == "127.0.0.1" and PAGE == 16384
    return bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=70000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    if a.selftest:
        ok = selftest()
        print("selftest", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    rng = random.Random(a.seed)
    t = [rng.choice((-1, 0, 1)) for _ in range(a.rows * a.cols)]
    k = build_key(pack_jtr1(t, 0.25), a.rows, a.cols)
    k["pack"] = k["pack"][:32] + "..."
    print(json.dumps(k, sort_keys=True))
    return 0 if k["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
