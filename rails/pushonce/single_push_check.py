#!/usr/bin/env python3
"""Single-push guard: a run must end with exactly one normal push (no force, no second fetch).
Offline stdlib only. Trit rate 0.05. Ports: Home, OSai, FieldCore, Flagstaff, JuniorLLM."""
import hashlib, sys

RATE = 0.05
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")

def close_hash(prev, pack, text):
    return hashlib.sha256((prev + pack + text).encode()).hexdigest()[:16]

def check(cmds):
    """cmds: list of git command strings a run issued. Returns list of problems."""
    probs = []
    pushes = [c for c in cmds if c.startswith("git push")]
    if len(pushes) != 1:
        probs.append("expected exactly one push, saw %d" % len(pushes))
    for c in pushes:
        if "--force" in c or " -f" in c or "+refs" in c:
            probs.append("force push: " + c)
    if any(c.startswith(("git fetch", "git pull")) for c in cmds):
        probs.append("fetch/pull is not allowed")
    return probs

def selftest():
    assert check(["git clone --depth 1 x", "git push origin HEAD"]) == []
    assert check(["git push", "git push"])
    assert check(["git push --force"])
    assert check(["git fetch", "git push"])
    assert len(close_hash("a", "b", "c")) == 16
    return True

if __name__ == "__main__":
    ok = selftest()
    print("selftest", ok, "rate", RATE, "close", close_hash("", "trit", ",".join(PORTS)))
    sys.exit(0 if ok else 1)
