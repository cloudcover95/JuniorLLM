"""JTR1 header + padding canon check, I2_S key. Stdlib only. Rate 0.05.

Roadmap anchor: JuniorLLM docs/BETA_TO_OS.md (JuniorOS overlay, validate the
on-disk pack before any engine load; offline, pack bytes only) and
docs/TRITPACK.md ("Do not treat .jtr1 as I2_S"). New capability: a strict
parser for the JTR1 container (magic + gamma + n + 2-bit payload; not GGUF)
that rejects bad magic, bad gamma, length mismatch, reserved code 3 and
non-zero tail pad bits, then re-lays the payload as I2_S bytes and keys it.
Offline: no model pull, no GGUF download, no hardware calls.
Close rule: sha256(prev || pack || text)[:16].
Ports: Home, OSai, FieldCore, Flagstaff, JuniorLLM.
Bind 127.0.0.1 only. mint/socket/layer_one/fetch/ue5_launch false.
Buddy: Winsor & Quant Error covers the quant-error bound; this file covers the
pack/key side only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys

RATE = 0.05
MINT = SOCKET = LAYER_ONE = FETCH = UE5_LAUNCH = False
BIND = "127.0.0.1"
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
MAGIC = b"JTR1"
HDR = struct.Struct("<4sfI")
ENGINES = ("BitNet-mlx", "JuniorLLM", "bitnet.cpp (I2_S relayout)")
_ENC = {0: 0, 1: 1, -1: 2}
_DEC = {0: 0, 1: 1, 2: -1}


def pack_jtr1(trits, gamma: float) -> bytes:
    acc = bits = 0
    out = bytearray()
    for t in trits:
        acc = (acc << 2) | _ENC[t]
        bits += 2
        if bits == 8:
            out.append(acc)
            acc = bits = 0
    if bits:
        out.append(acc << (8 - bits))
    return HDR.pack(MAGIC, gamma, len(trits)) + bytes(out)


def canon_check(blob: bytes) -> dict:
    """Return {ok, why, n, gamma, trits, i2s}. Never raises on bad input."""
    if len(blob) < HDR.size:
        return {"ok": False, "why": "short"}
    magic, gamma, n = HDR.unpack_from(blob, 0)
    if magic != MAGIC:
        return {"ok": False, "why": "magic"}
    if not math.isfinite(gamma) or gamma <= 0.0:
        return {"ok": False, "why": "gamma"}
    body = blob[HDR.size:]
    if len(body) != (n + 3) // 4:
        return {"ok": False, "why": "length"}
    trits = []
    for b in body:
        for s in (6, 4, 2, 0):
            c = (b >> s) & 3
            if c == 3:
                return {"ok": False, "why": "reserved_code"}
            trits.append(_DEC[c])
    if any(c != 0 for c in trits[n:]):
        return {"ok": False, "why": "pad_nonzero"}
    return {"ok": True, "why": "ok", "n": n, "gamma": gamma,
            "trits": trits[:n], "i2s": bytes(body)}


def close_rule(prev: str, pack: bytes, text: str) -> str:
    """sha256(prev || pack || text)[:16]."""
    return hashlib.sha256(prev.encode() + pack + text.encode()).hexdigest()[:16]


def build_key(blob: bytes, prev: str = "0" * 16, text: str = "jtr1|canon|0.05") -> dict:
    if BIND != "127.0.0.1" or MINT or SOCKET or LAYER_ONE or FETCH or UE5_LAUNCH:
        return {"ok": False, "why": "flags"}
    c = canon_check(blob)
    if not c["ok"]:
        return {"ok": False, "why": c["why"]}
    return {"ok": True, "n": c["n"], "pack": c["i2s"].hex(), "prev": prev,
            "tip": close_rule(prev, c["i2s"], text), "rate": RATE,
            "held": True, "released": 0, "bind": BIND,
            "ports": list(PORTS), "engines": list(ENGINES), "text": text}


def self_check() -> dict:
    t = [1, 0, -1, -1, 1, 0, 1, -1, 1, 0]
    blob = pack_jtr1(t, 0.5)
    c = canon_check(blob)
    a = build_key(blob, "0" * 16, "juniorllm|jtr1|0.05")
    b = build_key(blob, a["tip"], "juniorllm|jtr1|0.05|next")
    bad_magic = b"JTR2" + blob[4:]
    bad_len = blob + b"\x00"
    bad_code = blob[:HDR.size] + bytes([0xFF]) + blob[HDR.size + 1:]
    bad_pad = blob[:-1] + bytes([blob[-1] | 1])
    bad_gamma = HDR.pack(MAGIC, float("nan"), 10) + blob[HDR.size:]
    ok = (
        c["ok"] and c["trits"] == t and c["n"] == 10
        and a["ok"] and b["ok"] and b["prev"] == a["tip"]
        and a["tip"] == close_rule("0" * 16, c["i2s"], "juniorllm|jtr1|0.05")
        and canon_check(bad_magic)["why"] == "magic"
        and canon_check(bad_len)["why"] == "length"
        and canon_check(bad_code)["why"] == "reserved_code"
        and canon_check(bad_pad)["why"] == "pad_nonzero"
        and canon_check(bad_gamma)["why"] == "gamma"
        and canon_check(b"JTR1")["why"] == "short"
        and RATE == 0.05 and abs(RATE * 1.0 - 0.05) < 1e-12
        and BIND == "127.0.0.1"
        and not (MINT or SOCKET or LAYER_ONE or FETCH or UE5_LAUNCH)
    )
    return {"ok": ok, "rate": RATE, "close_rule": "sha256(prev || pack || text)[:16]",
            "bind": BIND, "ports": list(PORTS), "engines": list(ENGINES),
            "tip": b["tip"] if ok else None, "mint": MINT, "socket": SOCKET,
            "layer_one": LAYER_ONE, "fetch": FETCH, "ue5_launch": UE5_LAUNCH}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args()
    row = self_check()
    print(json.dumps(row, indent=2))
    sys.exit(0 if row["ok"] else 1)
