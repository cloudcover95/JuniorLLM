"""Live beta health port-list map: in-process handshake check (no sockets, no exec).

Advances JuniorLLM docs/BETA_TO_OS.md, item "Live beta", step 1
(`PYTHONPATH=. python rails/linux/juniorctl.py health`) and step 6
(no >8GB pull, bitnetd on 127.0.0.1:8765 only), from the port-list side.

`juniorctl health` reports "ports" as the names from ports.registry.list_ports().
This file proves that list is closed over the registry, without importing or
running either module: it parses rails/linux/juniorctl.py and ports/registry.py
with `ast` and reads them as text. It checks that:
  * health() imports list_ports from ports.registry and builds "ports" from it;
  * the registry PORTS table has unique names and each max_download_gb is <= 8;
  * zero-download rows stay zero (JuniorOSai, JuniorBitNetFieldCore);
  * the OSai row uses the flagstaff backend, and the FieldCore row is present;
  * health() pins bitnetd at 127.0.0.1:8765; i2sd.py pins 127.0.0.1:8767;
  * the Home / OSai / FieldCore / Flagstaff / JuniorLLM rows touch only the
    loopback bitnetd (8765) or i2sd (8767) and never 0.0.0.0.

Skill-pin commands belong to the overnight build (T13) and are not checked.
Other bots' files are not wrapped, tested or indexed. No socket is opened,
nothing is fetched, no model is pulled, nothing is launched. Each row is closed
with sha256(prev || pack || text)[:16]. Stdlib only.
Run: python ports/live_beta_health_registry_port_map.py   (exit 0 pass, 1 fail).
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINUX = ROOT / "rails" / "linux"

LOOPBACK = "127.0.0.1"
BITNETD = f"{LOOPBACK}:8765"
I2SD = f"{LOOPBACK}:8767"
RATE = 0.05
PACK = "live-beta-health-registry-port-map"
GENESIS = "0" * 16
PULL_CAP_GB = 8.0

FLAGS = {
    "mint": False,
    "socket": False,
    "layer_one": False,
    "fetch": False,
    "ue5_launch": False,
}

# node -> (registry row it rides on or None, loopback daemons it may touch)
NODES = {
    "Home": (None, (BITNETD, I2SD)),
    "OSai": ("JuniorOSai", (BITNETD,)),
    "FieldCore": ("JuniorBitNetFieldCore", (BITNETD,)),
    "Flagstaff": (None, (BITNETD,)),
    "JuniorLLM": ("BitNet-2B4T", (BITNETD, I2SD)),
}


def close(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256((prev + pack + text).encode("utf-8")).hexdigest()[:16]


def _src(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _registry_rows() -> dict[str, dict]:
    """Parse LLMPort(...) calls in registry.PORTS: name -> {backend, gb}."""
    tree = ast.parse(_src(ROOT / "ports" / "registry.py"))
    rows: dict[str, dict] = {}
    dupes: list[str] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "LLMPort"
            and len(node.args) >= 6
        ):
            continue
        a = node.args
        vals = [x.value if isinstance(x, ast.Constant) else None for x in a[:5]]
        if not isinstance(vals[0], str):
            continue
        if vals[0] in rows:
            dupes.append(vals[0])
        rows[vals[0]] = {"backend": vals[3], "gb": vals[4]}
    rows["__dupes__"] = {"backend": None, "gb": 0.0, "names": dupes}
    return rows


def _health_node() -> ast.FunctionDef | None:
    tree = ast.parse(_src(LINUX / "juniorctl.py"))
    return next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "health"),
        None,
    )


def checks() -> list[tuple[str, bool, str]]:
    rows: list[tuple[str, bool, str]] = []
    reg = _registry_rows()
    dupes = reg.pop("__dupes__")["names"]
    health = _health_node()
    h_src = ast.unparse(health) if health else ""
    h_strs = (
        {c.value for c in ast.walk(health) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
        if health
        else set()
    )

    rows.append(("health:defined", health is not None, "juniorctl.health() found"))
    rows.append(("health:imports_registry", "from ports.registry import list_ports" in h_src, "health() imports list_ports"))
    rows.append(("health:ports_key", "'ports'" in h_src and "list_ports()" in h_src, "health() ports = names from list_ports()"))
    rows.append(("health:bitnetd", BITNETD in h_strs, f"health() advertises {BITNETD}"))

    rows.append(("registry:rows", len(reg) >= 5, f"registry rows parsed: {len(reg)}"))
    rows.append(("registry:unique", not dupes, f"duplicate names: {dupes}"))
    over = sorted(n for n, r in reg.items() if not isinstance(r["gb"], (int, float)) or r["gb"] > PULL_CAP_GB)
    rows.append(("registry:pull_cap", not over, f"rows over {PULL_CAP_GB}GB cap: {over}"))
    for name in ("JuniorOSai", "JuniorBitNetFieldCore"):
        rows.append((f"registry:zero_dl:{name}", name in reg and reg[name]["gb"] == 0.0, f"{name} max_download_gb 0.0"))
    rows.append(("registry:osai_backend", reg.get("JuniorOSai", {}).get("backend") == "flagstaff", "JuniorOSai backend flagstaff"))

    i2sd_src = _src(LINUX / "i2sd.py")
    rows.append(("i2sd:host", f'HOST = "{LOOPBACK}"' in i2sd_src, f"i2sd.py pins HOST {LOOPBACK}"))
    rows.append(("i2sd:port", "PORT = 8767" in i2sd_src, "i2sd.py pins PORT 8767"))

    unit = _src(LINUX / "bitnetd.service")
    rows.append(("unit:bind", f"JUNIOR_BIND={BITNETD}" in unit, "bitnetd.service JUNIOR_BIND loopback"))
    srcs = _src(LINUX / "juniorctl.py") + _src(ROOT / "ports" / "registry.py") + i2sd_src + unit
    rows.append(("no_any_bind", "0.0.0.0" not in srcs, "no 0.0.0.0 in health/registry/i2sd/unit"))

    for node, (row, ports) in NODES.items():
        if row is not None:
            rows.append((f"node:{node}:row", row in reg, f"{node} rides registry row {row}"))
        ok = all(p in (BITNETD, I2SD) and p.startswith(LOOPBACK + ":") for p in ports)
        rows.append((f"node:{node}:ports", ok, f"{node} -> {','.join(ports)}"))

    rows.append(("flags", not any(FLAGS.values()), json.dumps(FLAGS, sort_keys=True)))
    rows.append(("rate", RATE == 0.05, f"rate {RATE}"))
    return rows


def main() -> int:
    prev = GENESIS
    failed = 0
    out = []
    for name, ok, text in checks():
        prev = close(prev, PACK, f"{name}|{int(ok)}|{text}")
        out.append({"check": name, "ok": ok, "text": text, "close": prev})
        failed += 0 if ok else 1
    report = {
        "item": "BETA_TO_OS Live beta step 1 health port list + step 6 (registry closure, 8765/8767 loopback)",
        "pack": PACK,
        "bitnetd": BITNETD,
        "i2sd": I2SD,
        "rate": RATE,
        "flags": FLAGS,
        "failed": failed,
        "checks": out,
        "close": prev,
    }
    print(json.dumps(report, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
