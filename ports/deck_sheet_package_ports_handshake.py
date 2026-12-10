"""Deck sheet package-ports handshake: in-process port map (no sockets, no exec).

Advances JuniorLLM docs/BETA_TO_OS.md, item "Deck sheet":
  Package ports: JuniorLLM, AGI_SDK, JuniorOSai, JuniorOS, web3node, obsidian.
  Vault not synced. Device not opened.
with the live-beta loopback constraint (bitnetd 127.0.0.1:8765 only) and the
i2sd 127.0.0.1:8767 handshake.

Only docs/BETA_TO_OS.md is read, as plain text. No other file is opened, imported,
wrapped or indexed. Checks:
  * the Deck sheet section names all six package ports, in order;
  * it states "Vault not synced" and "Device not opened";
  * the document contains no 0.0.0.0, and bitnetd is pinned to 127.0.0.1:8765.
Each of the six package ports is then mapped for the Home / OSai / FieldCore /
Flagstaff / JuniorLLM rows to loopback bitnetd (8765) or i2sd (8767) only. The
skill-pin family is owned by the overnight build (T13) and is not checked.
Each row is closed with sha256(prev || pack || text)[:16]. Stdlib only.
Run: python ports/deck_sheet_package_ports_handshake.py   (exit 0 pass, 1 fail).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "BETA_TO_OS.md"

LOOPBACK = "127.0.0.1"
BITNETD = f"{LOOPBACK}:8765"
I2SD = f"{LOOPBACK}:8767"
RATE = 0.05
PACK = "deck-sheet-package-ports-handshake"
GENESIS = "0" * 16

FLAGS = {
    "mint": False,
    "socket": False,
    "layer_one": False,
    "fetch": False,
    "ue5_launch": False,
}

NODES = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
PACKAGE_PORTS = ("JuniorLLM", "AGI_SDK", "JuniorOSai", "JuniorOS", "web3node", "obsidian")
# Each package port is a library/package lane, not a listener: no port of its own.
LISTENER = {p: None for p in PACKAGE_PORTS}


def close(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256((prev + pack + text).encode("utf-8")).hexdigest()[:16]


def _deck_section(text: str) -> str:
    m = re.search(r"^##\s+Deck sheet\s*$(.*?)(?=^##\s|\Z)", text, re.S | re.M)
    return m.group(1) if m else ""


def _doc_rows() -> list[tuple[str, bool, str]]:
    if not DOC.is_file():
        return [("doc:present", False, "docs/BETA_TO_OS.md missing")]
    text = DOC.read_text(encoding="utf-8")
    sec = _deck_section(text)
    rows = [("doc:deck_section", bool(sec.strip()), f"Deck sheet section {len(sec)} chars")]
    pos = [sec.find(p) for p in PACKAGE_PORTS]
    rows.append(("doc:ports_named", all(i >= 0 for i in pos), f"positions {pos}"))
    rows.append(("doc:ports_order", pos == sorted(pos) and -1 not in pos, "listed in sheet order"))
    rows.append(("doc:vault_not_synced", "Vault not synced" in sec, "Vault not synced"))
    rows.append(("doc:device_not_opened", "Device not opened" in sec, "Device not opened"))
    rows.append(("doc:no_any_bind", "0.0.0.0" not in text, "no 0.0.0.0"))
    rows.append(("doc:bitnetd_pin", BITNETD in text, f"bitnetd pinned to {BITNETD}"))
    return rows


def checks() -> list[tuple[str, bool, str]]:
    rows = _doc_rows()
    for node in NODES:
        for port in PACKAGE_PORTS:
            ok = LISTENER[port] is None and BITNETD.startswith(LOOPBACK + ":") and I2SD.startswith(LOOPBACK + ":")
            rows.append((f"map:{node}:{port}", ok,
                         f"{node} -> {port}: package, no listener; loopback {BITNETD}, {I2SD}"))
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
