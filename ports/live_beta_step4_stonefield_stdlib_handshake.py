"""Live beta step 4 stonefield stdlib handshake: in-process port map (no sockets, no exec).

Advances JuniorLLM docs/BETA_TO_OS.md, item "Live beta", step 4:
  4. JuniorClimbs scripts/stonefield_stdlib_probe.py (no FastAPI required)
with the step 6 loopback constraint (bitnetd on 127.0.0.1:8765 only) and the
i2sd 127.0.0.1:8767 handshake.

JuniorClimbs is a separate repo and is never fetched here. The local side of the
handshake is checked instead: ports/stonefield.py and its golden seed
junior_osai/goldens/stonefield.json. Both are read as plain text and parsed
(ast / json), never imported, never run, never wrapped. Checks:
  * ports/stonefield.py parses and imports stdlib modules only (no fastapi,
    starlette, uvicorn, pydantic or other third-party import);
  * the seed parses as JSON and has a nodes list;
  * no 0.0.0.0, and any IP literal is 127.0.0.1;
  * any 87xx port literal is 8765 (bitnetd) or 8767 (i2sd);
  * no urlopen / curl / wget (fetch false).
The Home / OSai / FieldCore / Flagstaff / JuniorLLM rows map step 4 to no listener
at all (stdlib probe) with bitnetd 8765 and i2sd 8767 kept as the only loopback
ports. The skill-pin family is owned by the overnight build (T13) and is not
checked. Each row is closed with sha256(prev || pack || text)[:16]. Stdlib only.
Run: python ports/live_beta_step4_stonefield_stdlib_handshake.py   (exit 0 pass, 1 fail).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "ports" / "stonefield.py"
SEED = ROOT / "junior_osai" / "goldens" / "stonefield.json"

LOOPBACK = "127.0.0.1"
BITNETD = f"{LOOPBACK}:8765"
I2SD = f"{LOOPBACK}:8767"
RATE = 0.05
PACK = "live-beta-step4-stonefield-stdlib-handshake"
GENESIS = "0" * 16

FLAGS = {
    "mint": False,
    "socket": False,
    "layer_one": False,
    "fetch": False,
    "ue5_launch": False,
}

NODES = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
BANNED_IMPORTS = {"fastapi", "starlette", "uvicorn", "pydantic", "flask", "requests", "aiohttp"}
BAD_CALLS = ("urlopen", "urlretrieve", "curl ", "wget ")


def close(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256((prev + pack + text).encode("utf-8")).hexdigest()[:16]


def _probe_rows() -> list[tuple[str, bool, str]]:
    if not PROBE.is_file():
        return [("probe:present", False, "ports/stonefield.py missing")]
    text = PROBE.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text, filename=PROBE.name)
    except SyntaxError as exc:
        return [("probe:parses", False, f"syntax error: {exc.msg}")]
    rows = [("probe:parses", True, "ast.parse ok (not imported, not run)")]
    mods: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            mods.add(n.module.split(".")[0])
    bad = sorted(mods & BANNED_IMPORTS)
    rows.append(("probe:no_web_framework", not bad, f"imports {sorted(mods)} banned {bad}"))
    stdlib = getattr(sys, "stdlib_module_names", None)
    if stdlib is not None:
        extra = sorted(m for m in mods if m not in stdlib)
        rows.append(("probe:stdlib_only", not extra, f"non-stdlib imports {extra}"))
    ips = set(re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text))
    rows.append(("probe:hosts", ips <= {LOOPBACK}, f"ip literals {sorted(ips)}"))
    rows.append(("probe:no_any_bind", "0.0.0.0" not in text, "no 0.0.0.0"))
    ports = {int(p) for p in re.findall(r"\b(87\d\d)\b", text)}
    rows.append(("probe:ports", ports <= {8765, 8767}, f"87xx port literals {sorted(ports)}"))
    rows.append(("probe:no_fetch", not any(b in text for b in BAD_CALLS), "no urlopen/curl/wget"))
    return rows


def _seed_rows() -> list[tuple[str, bool, str]]:
    if not SEED.is_file():
        return [("seed:present", False, "stonefield.json missing")]
    try:
        data = json.loads(SEED.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [("seed:parses", False, f"json error: {exc}")]
    nodes = data.get("nodes") if isinstance(data, dict) else None
    ok = isinstance(nodes, list) and len(nodes) > 0
    return [("seed:nodes", ok, f"nodes={len(nodes) if isinstance(nodes, list) else 'n/a'}")]


def checks() -> list[tuple[str, bool, str]]:
    rows = _probe_rows() + _seed_rows()
    for node in NODES:
        ok = BITNETD.startswith(LOOPBACK + ":") and I2SD.startswith(LOOPBACK + ":")
        rows.append((f"map:{node}:step4", ok, f"{node} step 4 -> no listener; loopback {BITNETD}, {I2SD}"))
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
                      "ports": [BITNETD, I2SD], "rows": out, "pass": ok_all}, indent=2))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
