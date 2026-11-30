#!/usr/bin/env python3
"""Offline stdlib guard: a run performs exactly one push and no force flags.
Ports: Home, OSai, FieldCore, Flagstaff, JuniorLLM. Trit rate 0.05. Local only, 127.0.0.1."""
import hashlib, sys
RATE = 0.05
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
FORCE = ("--force", "-f", "--force-with-lease", "+refs")

def close_hash(prev, pack, text):
    return hashlib.sha256((prev + pack + text).encode()).hexdigest()[:16]

def check(cmds):
    pushes = [c for c in cmds if c.split()[:2] == ["git", "push"]]
    bad = [c for c in pushes if any(f in c.split() or f in c for f in FORCE)]
    return len(pushes) == 1 and not bad

def selftest():
    assert check(["git clone --depth 1 x", "git push origin main"])
    assert not check(["git push", "git push"])
    assert not check(["git push --force origin main"])
    assert not check(["git commit -m x"])
    assert len(close_hash("a", "b", "c")) == 16
    return close_hash("", "rate=%s" % RATE, ",".join(PORTS))

if __name__ == "__main__":
    print("ok", selftest())
    sys.exit(0)
