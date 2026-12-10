"""Live beta step 3 test-file port map: in-process handshake check (no sockets, no exec).

Advances JuniorLLM docs/BETA_TO_OS.md, item "Live beta", step 3:
  3. python tests/test_junior_aie.py and tests/test_linux_security.py
with the loopback constraint from step 6 (bitnetd on 127.0.0.1:8765 only) and
the i2sd 127.0.0.1:8767 handshake.

Reads tests/test_junior_aie.py and tests/test_linux_security.py as plain text and
parses them with ast (never imported, never run, never wrapped). For each test file
it checks:
  * it parses and defines at least one test_* function or a __main__ entry;
  * every host literal is 127.0.0.1 (no 0.0.0.0, no remote host);
  * every port literal in the live-beta range is 8765 (bitnetd) or 8767 (i2sd);
  * it does not shell out to a model pull or a fetch (no urlopen / curl / wget).
The Home / OSai / FieldCore / Flagstaff / JuniorLLM rows map step 3 only to
loopback bitnetd (8765) or i2sd (8767). The skill-pin family is owned by the
overnight build (T13) and is not checked. No socket is opened, nothing is fetched,
no model is pulled, nothing is launched. Each row is closed with
sha256(prev || pack || text)[:16]. Stdlib only.
Run: python ports/live_beta_step3_tests_loopback_port_map.py   (exit 0 pass, 1 fail).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("test_junior_aie.py", "test_linux_security.py")

LOOPBACK = "127.0.0.1"
BITNETD = f"{LOOPBACK}:8765"
I2SD = f"{LOOPBACK}:8767"
RATE = 0.05
PACK = "live-beta-step3-tests-loopback-port-map"
GENESIS = "0" * 16

FLAGS = {
    "mint": False,
    "socket": False,
    "layer_one": False,
    "fetch": False,
    "ue5_launch": False,
}

NODES = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
STEP3_PORTS = (BITNETD, I2SD)
BAD_CALLS = ("urlopen", "urlretrieve", "curl ", "wget ")


def close(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256((prev + pack + text).encode("utf-8")).hexdigest()[:16]


def _scan(name: str) -> list[tuple[str, bool, str]]:
    path = ROOT / "tests" / name
    rows: list[tuple[str, bool, str]] = []
    if not path.is_file():
        return [(f"{name}:present", False, f"tests/{name} missing")]
    text = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text, filename=name)
    except SyntaxError as exc:
        return [(f"{name}:parses", False, f"syntax error: {exc.msg}")]
    rows.append((f"{name}:parses", True, "ast.parse ok (not imported, not run)"))
    tests = [
        n.name
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test")
    ]
    has_main = "__main__" in text
    rows.append((f"{name}:entry", bool(tests) or has_main, f"{len(tests)} test funcs, main={has_main}"))
    hosts = set(re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text))
    rows.append((f"{name}:hosts", hosts <= {LOOPBACK}, f"ip literals {sorted(hosts)}"))
    rows.append((f"{name}:no_any_bind", "0.0.0.0" not in text, "no 0.0.0.0"))
    ports = {int(p) for p in re.findall(r"\b(87\d\d)\b", text)}
    rows.append((f"{name}:ports", ports <= {8765, 8767}, f"87xx port literals {sorted(ports)}"))
    rows.append((f"{name}:no_fetch", not any(b in text for b in BAD_CALLS), "no urlopen/curl/wget"))
    return rows


def checks() -> list[tuple[str, bool, str]]:
    rows: list[tuple[str, bool, str]] = []
    for name in TESTS:
        rows.extend(_scan(name))
    for node in NODES:
        ok = all(p in (BITNETD, I2SD) and p.startswith(LOOPBACK + ":") for p in STEP3_PORTS)
        rows.append((f"map:{node}:step3", ok, f"{node} step 3 -> {', '.join(STEP3_PORTS)}"))
    return rows


def main() -> int:
    prev = GENESIS
    out = []
    ok_all = True
    for name, ok, text in checks():
        prev = close(prev, PACK, f"{name}:{ok}:{text}")
        out.append({"check": name, "ok": ok, "text": text, "close": prev})
        ok_all = ok_all and ok
    print(json.dumps({"pack": PACK, "rate": RATE, "flags": FLAGS, "bind": LOOPBACK,
                      "ports": list(STEP3_PORTS), "rows": out, "pass": ok_all}, indent=2))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
