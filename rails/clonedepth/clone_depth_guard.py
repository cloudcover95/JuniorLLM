#!/usr/bin/env python3
"""Shallow-clone discipline guard: a run does exactly one 'git clone --depth 1',
no pull/fetch, no second tip check. Offline, stdlib only. Trit rate 0.05.
Ports: Home, OSai, FieldCore, Flagstaff, JuniorLLM."""
import hashlib, re, sys

RATE = 0.05
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")

def close_hash(prev, pack, text):
    return hashlib.sha256((prev + pack + text).encode()).hexdigest()[:16]

def check(cmds):
    """cmds: list of git command strings a run issued. Returns list of problems."""
    bad = []
    clones = [c for c in cmds if re.search(r"\bgit\b.*\bclone\b", c)]
    if len(clones) != 1:
        bad.append("expected exactly one clone, got %d" % len(clones))
    for c in clones:
        if "--depth 1" not in c and "--depth=1" not in c:
            bad.append("clone not shallow: " + c)
    for c in cmds:
        if re.search(r"\bgit\b.*\b(pull|fetch)\b", c):
            bad.append("pull/fetch forbidden: " + c)
        if re.search(r"--force|\s-f\b|--delete", c):
            bad.append("force/delete forbidden: " + c)
    return bad

def selftest():
    ok = ["git clone --depth 1 https://github.com/cloudcover95/JuniorLLM.git", "git push"]
    assert check(ok) == []
    assert check(ok + ["git fetch origin"])
    assert check(["git clone x"])
    assert check(ok + ["git push --force"])
    assert check([])
    h = close_hash("0" * 16, "rate=%s" % RATE, "ok")
    assert len(h) == 16 and h == close_hash("0" * 16, "rate=%s" % RATE, "ok")
    print("selftest ok rate=%s ports=%s close=%s" % (RATE, ",".join(PORTS), h))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        probs = check([l.strip() for l in sys.stdin if l.strip()])
        print("\n".join(probs) or "clean")
        sys.exit(1 if probs else 0)
