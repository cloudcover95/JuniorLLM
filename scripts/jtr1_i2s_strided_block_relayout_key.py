#!/usr/bin/env python3
"""JTR1 -> strided-block I2_S relayout key. Stdlib only. Rate 0.05.

Roadmap anchor: JuniorLLM docs/BETA_TO_OS.md (JuniorOS overlay: validate and
relayout the on-disk pack before any engine load; offline, bytes only) and
docs/TRITPACK.md ("Do not treat .jtr1 as I2_S"). Prior files here keep the
JTR1 payload in its sequential order (4 trits per byte, MSB first). New
capability: re-lay that payload into a declared strided-block I2_S layout and
key both the layout and its inverse.

Declared layout (a model, not a claim about any vendor file): trits are cut
into blocks of 128 (zero-padded). Inside a block, byte j (0..31) holds the
trits at block offsets j, j+32, j+64, j+96, first one in the top 2 bits.
Codes: -1 -> 0b00, 0 -> 0b01, +1 -> 0b10 (0b11 reserved, rejected).
JTR1 frame (not GGUF): magic JTR1 + gamma f32 LE + n u32 LE + 2-bit payload.

Offline: no hardware calls, no network, no model pull, no GGUF read or
download. Bind 127.0.0.1 only (named, never opened). mint/socket/layer_one/
fetch/ue5_launch false.
Close rule: sha256(prev || pack || text)[:16]; pack = strided bytes.
Ports touched: Home, OSai, FieldCore, Flagstaff, JuniorLLM.
Compatible engines: BitNet-mlx, JuniorLLM, bitnet.cpp (I2_S relayout).
Buddy: Winsor & Quant Error owns the quant-error bound; this file is the
pack/key side only and imports or wraps no other file.

Usage: python3 jtr1_i2s_strided_block_relayout_key.py --selftest
       python3 jtr1_i2s_strided_block_relayout_key.py --n 300 --seed 7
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
ENGINES = ("BitNet-mlx", "JuniorLLM", "bitnet.cpp (I2_S relayout)")
MAGIC = b"JTR1"
HDR = struct.Struct("<4sfI")
BLK, STRIDE = 128, 32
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


def to_strided(trits):
    """Sequential trits -> strided-block I2_S bytes."""
    t = list(trits) + [0] * ((-len(trits)) % BLK)
    out = bytearray()
    for base in range(0, len(t), BLK):
        for j in range(STRIDE):
            v = 0
            for k in range(4):
                v = (v << 2) | ENC[t[base + j + k * STRIDE]]
            out.append(v)
    return bytes(out)


def from_strided(data, n):
    if len(data) % STRIDE:
        raise ValueError("length")
    out = []
    for base in range(0, len(data), STRIDE):
        blk = [0] * BLK
        for j in range(STRIDE):
            b = data[base + j]
            for k in range(4):
                c = (b >> (6 - 2 * k)) & 3
                if c == 3:
                    raise ValueError("reserved_code")
                blk[j + k * STRIDE] = DEC[c]
        out.extend(blk)
    return out[:n]


def close_rule(prev, pack, text):
    return hashlib.sha256(prev.encode() + pack + text.encode()).hexdigest()[:16]


def build_key(blob, prev="0" * 16, text="jtr1|strided128|0.05"):
    if BIND != "127.0.0.1" or MINT or SOCKET or LAYER_ONE or FETCH or UE5_LAUNCH:
        return {"ok": False, "why": "flags"}
    try:
        gamma, trits = parse_jtr1(blob)
    except ValueError as e:
        return {"ok": False, "why": str(e)}
    packed = to_strided(trits)
    back = from_strided(packed, len(trits))
    return {"ok": back == trits, "n": len(trits), "blocks": len(packed) // STRIDE,
            "gamma": gamma, "pack": packed.hex(), "prev": prev,
            "tip": close_rule(prev, packed, text), "rate": RATE, "held": True,
            "bind": BIND, "ports": list(PORTS), "engines": list(ENGINES), "text": text}


def selftest():
    rng = random.Random(5)
    ok = True
    for n in (1, 5, 127, 128, 129, 300):
        t = [rng.choice((-1, 0, 1)) for _ in range(n)]
        blob = pack_jtr1(t, 0.25)
        k = build_key(blob)
        ok &= k["ok"] and from_strided(bytes.fromhex(k["pack"]), n) == t
        ok &= len(k["pack"]) // 2 == 32 * ((n + BLK - 1) // BLK)
    t = [1] + [0] * 31 + [-1] + [0] * 95
    p = to_strided(t)
    ok &= p[0] == (ENC[1] << 6) | (ENC[-1] << 4) | (ENC[0] << 2) | ENC[0]
    blob = pack_jtr1([1, -1, 0, 1], 0.5)
    a = build_key(blob)
    b = build_key(blob, a["tip"], "next")
    ok &= a["tip"] != b["tip"] and len(a["tip"]) == 16
    ok &= a["tip"] == close_rule("0" * 16, bytes.fromhex(a["pack"]), a["text"])
    ok &= not build_key(b"JTR2" + blob[4:])["ok"]
    ok &= not build_key(blob + b"\x00")["ok"]
    ok &= not build_key(blob[:HDR.size] + b"\xff")["ok"]
    ok &= RATE == 0.05 and BIND == "127.0.0.1"
    return bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    if a.selftest:
        ok = selftest()
        print("selftest", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    rng = random.Random(a.seed)
    t = [rng.choice((-1, 0, 1)) for _ in range(a.n)]
    k = build_key(pack_jtr1(t, 0.25))
    k["pack"] = k["pack"][:32] + "..."
    print(json.dumps(k, sort_keys=True))
    return 0 if k["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
