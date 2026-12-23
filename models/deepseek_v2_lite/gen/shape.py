"""Index maps of multi-head latent attention on the region and its pool (docs/design.md sections 5 and 6). No other module computes them.

Production: 37 latent slices and 5 rotary slices of 14 dims. Tests use fewer (the latent is then 14 `nl` dims, the rotary key 14 `nr`): the programs
only know that a page has nl + nr cache PEs and that group g of 8 mid PEs belongs to slice g.
"""
from dataclasses import dataclass

D = 14                     # dims per slice: 7 pairs
NH = 16                    # heads
GU = 8                     # mid / band PEs per group: 7 with queries, 1 with the latent / the key
QU = 7
A_OUT, B_IN = 32, 32       # sums and B inputs of a mid PE in an attention block
A_CODES, B_CODES = 20, 10  # u16 words of codes of an MLP slice in a cell: A (gate, up: 5 hidden x 4 channels x 2 bytes), B (down)
A_SLICE, B_SLICE = 24, 12  # with the words of the factors 2^-k (one byte per channel), csl/cell.csl
PKT = QU * 16 + 7 + 2      # words of a group's packet: 7 x 32 f16, 14 f16, the sum of their squares, back


@dataclass(frozen=True)
class Shape:
    nl: int = 37           # latent slices
    nr: int = 5            # rotary slices

    @property
    def slices(self): return self.nl + self.nr
    @property
    def ctl(self): return self.slices                  # the group that serves the softmax row
    @property
    def groups(self): return self.slices + 1           # groups in use; a region with more columns has spare ones
    @property
    def PR(self): return self.slices + 1               # PE rows of a page
    @property
    def S_ROW(self): return self.PR // 2

    def row(self, g):
        """Row within a page of group g's slice (the control group: the softmax row)."""
        return self.S_ROW if g == self.ctl else g + (g >= self.S_ROW)

    def slice_at(self, r):
        return self.ctl if r == self.S_ROW else r - (r > self.S_ROW)

    def kind(self, g):
        return "lat" if g < self.nl else "rot" if g < self.slices else "ctl" if g == self.ctl else "none"

    def lat_dims(self, g, lat):
        """Latent dims of slice g, -1 where there are none (the last slice of 512 = 36 x 14 + 8)."""
        return [d if d < lat else -1 for d in range(D * g, D * g + D)]

    def rot_dims(self, s, rope):
        """Checkpoint dims of rotary slice s in the PE's order: [first of its 7 pairs | second], pair i = (2 i, 2 i + 1); -1: none."""
        d = [2 * p + q for q in (0, 1) for p in range(7 * s, 7 * s + 7)]
        return [x if x < rope else -1 for x in d]

    def pair(self, g, u):
        """Rotary pair of query PE u of group g."""
        return 7 * (g - self.nl) + u


PROD = Shape()
