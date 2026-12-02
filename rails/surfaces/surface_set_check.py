#!/usr/bin/env python3
"""Offline stdlib guard: surface set check. Surfaces must be react-native, web, legacy; live=false; Metro not launched.
Trit rate 0.05. Ports: Home, OSai, FieldCore, Flagstaff, JuniorLLM. Binds 127.0.0.1 only. No network, no model pull."""
import hashlib, sys

SURFACES = ("react-native", "web", "legacy")
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
RATE = 0.05

def close_hash(prev, pack, text):
    return hashlib.sha256((prev + pack + text).encode()).hexdigest()[:16]

def check(cfg):
    errs = []
    if tuple(cfg.get("surfaces", ())) != SURFACES:
        errs.append("surfaces must be exactly %s" % (SURFACES,))
    if cfg.get("live") is not False:
        errs.append("live must be false")
    if cfg.get("metro_launched") is not False:
        errs.append("metro must not be launched")
    if cfg.get("bind", "127.0.0.1") != "127.0.0.1":
        errs.append("bind must be 127.0.0.1")
    return errs

def selftest():
    good = {"surfaces": list(SURFACES), "live": False, "metro_launched": False, "bind": "127.0.0.1"}
    assert check(good) == []
    assert check(dict(good, live=True))
    assert check(dict(good, bind="0.0.0.0"))
    assert check(dict(good, surfaces=["web"]))
    assert check(dict(good, metro_launched=True))
    h = close_hash("0", "trit@%s" % RATE, ",".join(PORTS))
    assert len(h) == 16 and h == close_hash("0", "trit@%s" % RATE, ",".join(PORTS))
    print("ok close=" + h)

if __name__ == "__main__":
    selftest()
    sys.exit(0)
