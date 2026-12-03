#!/usr/bin/env python3
"""Two compiled programs (cs_*.tar.gz): would the same bytes be loaded into the PEs?

    python3 framework/tools/compare_artifacts.py A.tar.gz B.tar.gz

Compares, for every PE program, the sections that are loaded (address, size, contents). Names and debug text, which contain paths of the source tree, are left out: the same
program compiled from another directory compares equal. Exit status 0 if all programs are equal.
"""
import hashlib
import struct
import sys
import tarfile


def loaded(b: bytes) -> str:
    """Digest of an ELF file's loaded sections."""
    assert b[:4] == b"\x7fELF", "not an ELF file"
    e = "<" if b[5] == 1 else ">"
    if b[4] == 1:                                                  # 32-bit
        shoff, size, num, entry = *struct.unpack_from(e + "I", b, 32), *struct.unpack_from(e + "HH", b, 46), e + "IIIIIIIIII"
    else:
        shoff, size, num, entry = *struct.unpack_from(e + "Q", b, 40), *struct.unpack_from(e + "HH", b, 58), e + "IIQQQQIIQQ"
    h = hashlib.sha256()
    for i in range(num):
        _, kind, flags, address, offset, length, *_ = struct.unpack_from(entry, b, shoff + i * size)
        if flags & 2:                                              # SHF_ALLOC
            h.update(struct.pack("<IQQ", kind, address, length))
            if kind != 8:                                          # SHT_NOBITS: no contents in the file
                h.update(b[offset:offset + length])
    return h.hexdigest()


def programs(path) -> dict:
    out = {}
    with tarfile.open(path) as t:
        for m in t:
            if m.isfile() and m.name.endswith(".elf"):
                out[m.name.split("/", 1)[1]] = loaded(t.extractfile(m).read())
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = programs(sys.argv[1]), programs(sys.argv[2])
    same = sum(a.get(k) == v for k, v in b.items())
    print(f"{len(a)} and {len(b)} PE programs, {same} equal in what is loaded")
    sys.exit(not (a.keys() == b.keys() and same == len(b)))


if __name__ == "__main__":
    main()
