#!/usr/bin/env python3
"""Surface set guard: JuniorOS surfaces must be exactly react-native, web, legacy; live=false.
Offline, stdlib only, no network. Trit rate 0.05. Ports: Home, OSai, FieldCore, Flagstaff, JuniorLLM."""
import hashlib, json, sys

SURFACES = ("react-native", "web", "legacy")
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
RATE = 0.05

def close_hash(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256((prev + pack + text).encode()).hexdigest()[:16]

def check(cfg: dict) -> list:
    errs = []
    if tuple(sorted(cfg.get("surfaces", []))) != tuple(sorted(SURFACES)):
        errs.append("surfaces must be exactly %s" % (SURFACES,))
    if cfg.get("live") is not False:
        errs.append("live must be false")
    if cfg.get("metro_launched", False):
        errs.append("metro must not be launched")
    if cfg.get("bind", "127.0.0.1") != "127.0.0.1":
        errs.append("bind must be 127.0.0.1")
    return errs

def selftest() -> None:
    good = {"surfaces": list(SURFACES), "live": False, "bind": "127.0.0.1"}
    assert check(good) == []
    assert check({**good, "live": True})
    assert check({**good, "surfaces": ["web"]})
    assert check({**good, "bind": "0.0.0.0"})
    assert len(close_hash("", "pack", "x")) == 16
    print("selftest ok rate=%s ports=%s" % (RATE, ",".join(PORTS)))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "--selftest":
        errs = check(json.load(open(sys.argv[1])))
        print(close_hash("", "surfaces", json.dumps(errs)))
        sys.exit(1 if errs else 0)
    selftest()
