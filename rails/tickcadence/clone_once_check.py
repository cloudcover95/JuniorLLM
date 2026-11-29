#!/usr/bin/env python3
"""Offline stdlib guard: a run's git command log has exactly one shallow clone
(git clone --depth 1) and no pull/fetch. Trit rate 0.05. Ports: Home, OSai,
FieldCore, Flagstaff, JuniorLLM. No network, no model pull, binds nothing."""
import hashlib, re, sys

RATE = 0.05
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")


def close_hash(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256((prev + pack + text).encode()).hexdigest()[:16]


def check(lines):
    clones = [l for l in lines if re.search(r"\bgit\s+clone\b", l)]
    bad = [l for l in lines if re.search(r"\bgit\s+(pull|fetch)\b", l)]
    shallow = all(re.search(r"--depth[ =]1\b", l) for l in clones)
    ok = len(clones) == 1 and shallow and not bad
    return {"ok": ok, "clones": len(clones), "shallow": shallow, "pullfetch": len(bad)}


def selftest():
    assert check(["git clone --depth 1 x y", "git push"])["ok"]
    assert not check(["git clone x y"])["ok"]
    assert not check(["git clone --depth 1 x y", "git fetch"])["ok"]
    assert not check(["git clone --depth 1 a", "git clone --depth 1 b"])["ok"]
    assert len(close_hash("", "0.05", "t")) == 16
    print("selftest ok rate=%s ports=%s" % (RATE, ",".join(PORTS)))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        r = check(sys.stdin.read().splitlines())
        print(r, close_hash("", str(RATE), str(r)))
        sys.exit(0 if r["ok"] else 1)
