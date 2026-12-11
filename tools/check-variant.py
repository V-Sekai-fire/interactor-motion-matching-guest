#!/usr/bin/env python3
"""Assert a guest ELF's .sandbox_variant Variant size.

    check-variant.py <elf> <expected-variant-bytes>

Expected is 40 for the double-precision engine and 24 for the single.
The control for the planted refusal: pass a wrong size on a 40-byte guest
and it must exit non-zero.
"""
import struct
import sys

def main(elf_path, expected):
    with open(elf_path, "rb") as f:
        d = f.read()
    i = d.find(b"SBXV")
    if i < 0 or i + 8 > len(d):
        raise SystemExit(f"no .sandbox_variant SBXV marker at ${elf_path}")
    size = struct.unpack("<I", d[i + 4: i + 8])[0]
    if size != expected:
        raise SystemExit(f"refused: {elf_path} is a {size}-byte Variant, want {expected}")
    print(f"${elf_path}: {len(d)} bytes, {size}-byte Variant (ok)")

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
