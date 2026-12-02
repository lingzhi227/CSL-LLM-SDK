"""The embedding holders' route tables (csl/lib/embed_holder.csl NRT > 0, docs/embedding.md §10.7): one u16 entry
per route, two per tab word. No numpy, so the generators (gen/embed_cells.rt_spec) can use it on any Python.

    entry = color | rx << 5 | tx << 8     rx: 1 RAMP, 2 EAST, 3 WEST, 4 NORTH, 5 SOUTH; tx: a bit per direction
"""
from typing import List, Sequence

RX_CODE = {"RAMP": 1, "EAST": 2, "WEST": 3, "NORTH": 4, "SOUTH": 5}
TX_BIT = {"RAMP": 1, "EAST": 2, "WEST": 4, "NORTH": 8, "SOUTH": 16}


def route_entry(c: int, rx: str, tx: str) -> int:
    """One route of a holder's route table: color, rx, tx directions (comma-separated)."""
    assert 0 <= c < 32 and "," not in rx, (c, rx)
    return c | (RX_CODE[rx] << 5) | (sum(TX_BIT[d] for d in tx.split(",")) << 8)


def entry_words(entries: Sequence[int], nrt: int) -> List[int]:
    """Route entries as the nrt route-table words: two per word, the first in the low half, 0 after the last."""
    e = list(entries)
    if len(e) > 2 * nrt:
        raise ValueError(f"{len(e)} routes do not fit {nrt} route-table words")
    e += [0] * (2 * nrt - len(e))
    return [e[2 * i] | (e[2 * i + 1] << 16) for i in range(nrt)]
