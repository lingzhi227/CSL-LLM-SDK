"""An image encoder (a vision transformer with rotary positions) as a region of PEs: its measures and who holds what (docs/encoder.md). Nothing here belongs to one model but INKLING.

Region, columns 0 .. W (W cells and the stream column), rows from the top:
    H rows of cells        2 hidden values per row, a third of a head per column: every weight matrix lies here
    R[0] rows "mix"        end of the attention: sums of a head's three columns, softmax's division
    R[1] rows "turn"       keys, queries (rotary positions), activation function
    R[2] rows "pixels"     the tiles from the host
"""
from dataclasses import dataclass, replace

N = 3                                 # columns of a head


@dataclass(frozen=True)
class Shape:
    H: int                            # rows of cells; hidden size 2 H
    HEADS: int
    HD: int                           # dims of a head
    LAYERS: int
    FF: int                           # channels of the MLP
    PIX: int                          # values of a patch
    OUT: int                          # hidden size of the language model
    GRID: int                         # learned places per side
    B: int                            # patches of a batch
    R: tuple                          # rows of mix, turn, pixels
    CAP: int                          # batches a pixel PE holds
    SLOTS: int                        # patches whose keys and values a cell holds, at most
    XB: int                           # batches of patches the stream column holds, at most
    EPS: float = 1e-5
    THETA: float = 10000.0

    def __post_init__(s):
        assert s.H % s.B == 0 and s.B % 2 == 0 and s.H % 2 == 0 and s.HD % 4 == 0 and all(r > 0 for r in s.R)

    @property
    def D(s): return 2 * s.H
    @property
    def W(s): return s.HEADS * N
    @property
    def hd(s): return 2 * -(-s.HD // (2 * N))              # dims of a head in a column, with padding
    @property
    def ff(s): return 2 * -(-s.FF // (2 * s.W))            # channels in a column
    @property
    def pix(s): return 2 * -(-s.PIX // (2 * s.W))
    @property
    def out(s): return -(-s.OUT // s.H)                    # values of a result in a row
    @property
    def rows(s): return s.H + sum(s.R)
    @property
    def wide(s): return 2 * (3 * s.hd + s.ff)              # words (f16) of a layer in a cell: products with 2 inputs, k and v, q, up
    @property
    def narrow(s): return 2 * (s.hd + s.ff)                # with 2 outputs: o, down
    @property
    def tiles(s): return min(s.CAP * s.R[2] * s.B // 4, (s.XB * s.B - 1) // 4, (s.SLOTS * s.H * N - 1) // 4)

    def counts(s, tiles):
        """batches of patches with the class token, of patches alone, of tiles"""
        up = lambda n: -(-n // s.B)
        return up(4 * tiles + 1), up(4 * tiles), up(tiles)

    def home(s, p):
        """patch -> (cell row, third of the head, slot): where its keys and values lie"""
        return p % s.H, p // s.H % N, p // (s.H * N)


INKLING = Shape(H=512, HEADS=16, HD=64, LAYERS=23, FF=4096, PIX=1200, OUT=2304, GRID=32, B=16, R=(2, 16, 4), CAP=64, SLOTS=3, XB=241)          # XB: what leaves the stream PEs 2 KB for their stack beside a language model
SMALL = Shape(H=8, HEADS=2, HD=8, LAYERS=2, FF=20, PIX=12, OUT=20, GRID=4, B=4, R=(1, 2, 2), CAP=4, SLOTS=2, XB=9)
TIMING = Shape(H=16, HEADS=1, HD=64, LAYERS=1, FF=258, PIX=75, OUT=72, GRID=32, B=16, R=(2, 16, 4), CAP=64, SLOTS=4, XB=12)            # one layer, one head, few rows, but every PE with INKLING's work for a batch: where the time goes, in the simulator


def named(name):
    """"TIMING" or, with other measures, "TIMING:LAYERS=3,R=2/16/4" -> Shape"""
    base, _, other = name.partition(":")
    return replace(globals()[base], **{k: tuple(map(int, v.split("/"))) if "/" in v else int(v) for k, v in (q.split("=") for q in other.split(",") if q)})


CTL = 11                              # words of a stream PE's ctl: number of the image, batches of Shape.counts, ..
