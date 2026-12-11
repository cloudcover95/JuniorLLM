"""Live beta juniorctl ask-lane port map (in-process, no sockets).

Advances JuniorLLM docs/BETA_TO_OS.md, item "Live beta", step 2, the
`juniorctl ask` lane ONLY (not health, not night, not security).

Maps what ask does from source and which ports it may advertise between
Home, OSai, FieldCore, Flagstaff and JuniorLLM. Reads plain text + ast only;
never imports or executes juniorctl, never opens a socket, never spawns a
process, and never wraps, tests or indexes another bot's file.

Reads:
  rails/linux/ctl_cli.py      (dispatch: cmd == "ask", default question)
  rails/linux/juniorctl.py    (ask(q): build_framework, seed, covenant memory)
  junior_aie/framework.py     (build_framework, Framework.ask)
  junior_aie/corpus.py        (seed)

Ports (loopback only, live-beta contract):
  bitnetd 127.0.0.1:8765
  i2sd    127.0.0.1:8767
The ask lane is in-process (junior_aie framework); it must not itself bind or
dial either port.

Flags: mint/socket/layer_one/fetch/ue5_launch false. Rate 0.05. Bind 127.0.0.1.
Close rule: sha256(prev || pack || text)[:16], trits packed 2-bit i2s
(0->0, 1->1, -1->2), MSB first, zero-padded. Stdlib only.

Run: python ports/live_beta_ask_lane_port_map.py --selftest
Exit 0 when no row fails, 1 otherwise.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ROADMAP_ITEM = "BETA_TO_OS Live beta (juniorctl ask lane)"
LOOPBACK = "127.0.0.1"
BITNETD = f"{LOOPBACK}:8765"
I2SD = f"{LOOPBACK}:8767"
RATE = 0.05
PACK_NAME = "live-beta-ask-lane"
GENESIS = "0" * 16
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
ASK_PORTS = (BITNETD, I2SD)
DEFAULT_Q = "public field conditions brief"
COVENANT = "do not publish private-land boulders without owner consent"

SRC = {
    "cli": ROOT / "rails" / "linux" / "ctl_cli.py",
    "ctl": ROOT / "rails" / "linux" / "juniorctl.py",
    "fw": ROOT / "junior_aie" / "framework.py",
    "corpus": ROOT / "junior_aie" / "corpus.py",
}
BANNED = {"socket", "subprocess", "urllib", "requests", "http.client"}


def trit_pack(trits: list[int]) -> bytes:
    code = {0: 0, 1: 1, -1: 2}
    bits = "".join(format(code[t], "02b") for t in trits)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))


def close(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode() + pack + text.encode()).hexdigest()[:16]


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _func(mod: ast.AST, name: str):
    for n in ast.walk(mod):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return n
    return None


def _imports(mod: ast.AST) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(mod):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module.split(".")[0])
    return out


def _calls(fn) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                out.add(f.id)
            elif isinstance(f, ast.Attribute):
                out.add(f.attr)
    return out


def _strings(fn) -> set[str]:
    return {c.value for c in ast.walk(fn) if isinstance(c, ast.Constant) and isinstance(c.value, str)}


def checks() -> list[tuple[str, int, str]]:
    rows: list[tuple[str, int, str]] = []
    trees: dict[str, ast.Module] = {}
    texts: dict[str, str] = {}
    for key, path in SRC.items():
        if not path.is_file():
            rows.append((f"src:{key}", -1, f"missing {path.relative_to(ROOT)}"))
            continue
        texts[key] = _read(path)
        trees[key] = ast.parse(texts[key], filename=str(path))
        rows.append((f"src:{key}", 1, f"parsed {path.relative_to(ROOT)}"))
    if "cli" in trees:
        txt = texts["cli"]
        ok = 'cmd == "ask"' in txt and 'ns["ask"]' in txt
        rows.append(("cli:dispatch-ask", 1 if ok else -1, 'cmd == "ask" -> ns["ask"](q)'))
        rows.append(("cli:default-question", 1 if DEFAULT_Q in txt else -1, f"default q {DEFAULT_Q!r}"))
    if "ctl" in trees:
        fn = _func(trees["ctl"], "ask")
        if fn is None:
            rows.append(("ctl:ask-def", -1, "ask() not found"))
        else:
            c = _calls(fn)
            rows.append(("ctl:ask-def", 1, "ask(q) defined"))
            need = {"build_framework", "seed", "ask"}
            rows.append(("ctl:ask-calls", 1 if need <= c else -1, "calls " + ",".join(sorted(need & c))))
            rows.append(("ctl:ask-covenant", 1 if COVENANT in _strings(fn) else -1, "covenant memory pinned"))
            socky = c & {"socket", "connect", "urlopen", "Popen", "run", "system"}
            rows.append(("ctl:ask-in-process", 1 if not socky else -1, "no socket/subprocess calls" if not socky else "calls " + ",".join(sorted(socky))))
            lit = {s for s in _strings(fn) if "8765" in s or "8767" in s or "0.0.0.0" in s}
            rows.append(("ctl:ask-no-port-literal", 1 if not lit else 0, "ask() embeds no port or 0.0.0.0" if not lit else f"literals {sorted(lit)}"))
    if "fw" in trees:
        rows.append(("fw:build_framework", 1 if _func(trees["fw"], "build_framework") else -1, "build_framework present"))
        rows.append(("fw:Framework.ask", 1 if _func(trees["fw"], "ask") else -1, "Framework.ask present"))
        bad = _imports(trees["fw"]) & BANNED
        rows.append(("fw:no-net-imports", 1 if not bad else -1, "framework imports none of " + ",".join(sorted(BANNED)) if not bad else "imports " + ",".join(sorted(bad))))
    if "corpus" in trees:
        rows.append(("corpus:seed", 1 if _func(trees["corpus"], "seed") else -1, "seed(retrieval) present"))
    for key, txt in texts.items():
        rows.append((f"bind:{key}", -1 if "0.0.0.0" in txt else 1, "no 0.0.0.0" if "0.0.0.0" not in txt else "0.0.0.0 found"))
    rows.append(("ports:loopback", 1 if all(p.startswith(LOOPBACK + ":") for p in ASK_PORTS) else -1, ",".join(ASK_PORTS)))
    rows.append(("flags:all-false", 1 if not any(FLAGS.values()) else -1, "mint/socket/layer_one/fetch/ue5_launch false"))
    return rows


def run_map() -> dict:
    prev = GENESIS
    out = []
    for name, trit, detail in checks():
        prev = close(prev, trit_pack([trit]), f"{name}|{trit}|{detail}")
        out.append({"check": name, "trit": trit, "status": {1: "pass", 0: "advisory", -1: "fail"}[trit], "text": detail, "close": prev})
    return {
        "item": ROADMAP_ITEM, "pack": PACK_NAME, "bitnetd": BITNETD, "i2sd": I2SD,
        "ports": list(PORTS), "rate": RATE, "flags": FLAGS, "rows": len(out),
        "pass": sum(r["trit"] == 1 for r in out),
        "advisory": sum(r["trit"] == 0 for r in out),
        "fail": sum(r["trit"] == -1 for r in out),
        "tip": prev, "checks": out,
    }


def selftest() -> int:
    rep = run_map()
    for r in rep["checks"]:
        print(f"{r['status']:8} {r['check']:26} {r['text']}")
    print(f"selftest: {rep['pass']} pass, {rep['advisory']} advisory, {rep['fail']} fail, tip {rep['tip']}")
    return 0 if rep["fail"] == 0 else 1


def main(argv: list[str]) -> int:
    if "--selftest" in argv or not argv:
        return selftest()
    rep = run_map()
    print(json.dumps(rep, indent=2))
    return 0 if rep["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
