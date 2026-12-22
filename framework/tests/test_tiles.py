#!/usr/bin/env python3
"""framework/gen/tiles.py: the loops it writes give every PE its tile exactly once:  python3 framework/tests/test_tiles.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from framework.gen.tiles import Tile, check_cover, emit, expand, progressions          # noqa: E402

rng = random.Random(1)
for _ in range(300):                                                                   # sets of integers as few progressions
    v = set(rng.sample(range(60), rng.randrange(1, 40)))
    got = [a + s * i for a, s, n in progressions(v) for i in range(n)]
    assert sorted(got) == sorted(v), v
assert progressions(range(3, 90, 4)) == [(3, 4, 22)]

kinds = [Tile(f'@set_tile_code({{x}}, {{y}}, "p{k}.csl", .{{ .n = {k} }});', tuple(f"@set_color_config({{x}}, {{y}}, c{j}, r);" for j in range(k % 3))) for k in range(5)]
blocks = {"a block with regular patterns": {(x, y): kinds[(x % 4 == y % 4) + 2 * (x // 10 == 1)] for x in range(40) for y in range(24)},
          "random": {(x, y): rng.choice(kinds) for x in range(25) for y in range(12)},
          "with holes": {(x, y): kinds[0] for x in range(20) for y in range(20) if rng.random() < 0.6},
          "one PE": {(7, 3): kinds[2]}}
for name, cells in blocks.items():
    lines = emit(cells)
    check_cover(cells, lines)
    assert expand(cells) == dict(tiles=len(cells), classes=len(set(cells.values())))
lines = emit(blocks["a block with regular patterns"])
assert len(lines) < 100, "960 PEs of 4 kinds in regular patterns need few loops"
try:                                                                                   # and the check sees a wrong text
    check_cover(blocks["random"], emit(blocks["random"])[:-3])
    raise SystemExit("check_cover missed a missing loop")
except AssertionError:
    pass
assert emit({(0, 0): kinds[1]}, ex=lambda e: f"10 + {e}", ey=lambda e: f"20 - {e}")[1].count("10 + x, 20 - y") == 2      # wafer coordinates from block coordinates
print("tiles: all as expected")
