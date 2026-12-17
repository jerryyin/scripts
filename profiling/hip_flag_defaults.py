#!/usr/bin/env python3
"""Read the compiled-in defaults of HIP runtime flags (environment variables) from a libamdhip64 shared library.

    hip_flag_defaults.py LIB FLAG [FLAG...] [--json]

ROCm's CLR runtime (rocclr/utils/flags.hpp, flags.cpp) defines each environment flag as a global variable
initialized to its default and lists it in a table of {name, &variable, type, isDefault} entries. In a
position-independent x86-64 library built with hidden visibility (as CLR is) both pointers of an entry are
R_X86_64_RELATIVE relocations: this reads the ELF's section headers and .rela.dyn (no execution, no GPU), finds
the table entry whose name pointer is the FLAG string, follows its value pointer and prints the variable's initial bytes (a .bss variable is zero), the entry's
type code (1 = bool in the table of ROCm 7.x) and the default as a bool and as a 32-bit integer. The library's
SHA-256 is printed beside it. A flag the table does not hold is reported "absent". The default is what the
runtime starts from when the variable is unset; device settings may still act on it (the runtime's own log at
AMD_LOG_LEVEL=3 shows what it chose). Standard library only; little-endian ELF64 x86-64.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys

R_X86_64_RELATIVE = 8


def _sections(data: bytes) -> dict:
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a little-endian ELF64 file")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    raw = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    names_off = raw[shstrndx][4]
    out = {}
    for name, stype, _flags, addr, off, size, _link, _info, _align, entsize in raw:
        end = data.index(b"\0", names_off + name)
        out[data[names_off + name:end].decode()] = {"type": stype, "addr": addr, "offset": off, "size": size,
                                                     "entsize": entsize}
    return out


def _vaddr_to_offset(sections: dict, vaddr: int):
    for name, s in sections.items():
        if s["addr"] and s["addr"] <= vaddr < s["addr"] + s["size"]:
            return name, (None if s["type"] == 8 else s["offset"] + vaddr - s["addr"])  # 8 = SHT_NOBITS
    return None, None


def _offset_to_vaddr(sections: dict, offset: int):
    for s in sections.values():
        if s["addr"] and s["type"] != 8 and s["offset"] <= offset < s["offset"] + s["size"]:
            return s["addr"] + offset - s["offset"]
    return None


def relative_relocations(data: bytes, sections: dict) -> dict:
    """{relocated address: addend} of every R_X86_64_RELATIVE entry in .rela.dyn."""
    rela = sections.get(".rela.dyn")
    if rela is None:
        return {}
    out = {}
    for pos in range(rela["offset"], rela["offset"] + rela["size"], 24):
        r_offset, r_info, r_addend = struct.unpack_from("<QQq", data, pos)
        if r_info & 0xFFFFFFFF == R_X86_64_RELATIVE:
            out[r_offset] = r_addend
    return out


def flag_defaults(path: str, flags: list) -> dict:
    data = open(path, "rb").read()
    sections = _sections(data)
    relocs = relative_relocations(data, sections)
    by_addend = {}
    for where, addend in relocs.items():
        by_addend.setdefault(addend, []).append(where)
    result = {"library": path, "sha256": hashlib.sha256(data).hexdigest(), "flags": {}}
    for flag in flags:
        needle = flag.encode() + b"\0"
        entry = None
        start = 0
        while entry is None:
            pos = data.find(needle, start)
            if pos < 0:
                break
            start = pos + 1
            if pos and data[pos - 1] != 0:
                continue  # the tail of a longer string
            vaddr = _offset_to_vaddr(sections, pos)
            for where in by_addend.get(vaddr, []):
                if where + 8 in relocs:
                    entry = (where, relocs[where + 8])
                    break
        if entry is None:
            result["flags"][flag] = {"status": "absent"}
            continue
        where, value_addr = entry
        section, value_off = _vaddr_to_offset(sections, value_addr)
        value = bytes(8) if value_off is None else data[value_off:value_off + 8]
        _, entry_off = _vaddr_to_offset(sections, where)
        type_code, is_default = struct.unpack_from("<ii", data, entry_off + 16)
        result["flags"][flag] = {"status": "found", "table_entry": hex(where), "variable": hex(value_addr),
                                 "section": section, "initial_bytes": value.hex(), "type_code": type_code,
                                 "is_default": is_default, "as_bool": bool(value[0]),
                                 "as_int32": struct.unpack_from("<i", value)[0]}
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("library")
    ap.add_argument("flags", nargs="+")
    ap.add_argument("--json", action="store_true", help="print one JSON object")
    a = ap.parse_args(argv)
    r = flag_defaults(a.library, a.flags)
    if a.json:
        print(json.dumps(r, indent=1, sort_keys=True))
    else:
        print(f"{r['library']} sha256 {r['sha256']}")
        for flag, f in r["flags"].items():
            if f["status"] != "found":
                print(f"  {flag}: absent")
                continue
            print(f"  {flag}: type {f['type_code']} default bytes {f['initial_bytes']} ({f['section']}) "
                  f"bool {f['as_bool']} int {f['as_int32']}")
    return 0 if all(f["status"] == "found" for f in r["flags"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
