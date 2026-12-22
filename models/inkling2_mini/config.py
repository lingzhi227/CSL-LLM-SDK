"""Shapes of Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, config.json of revision fcd43a42). Names are used everywhere instead of numbers; tests pass smaller ones."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    D: int = 2304                    # hidden size
    LAYERS: int = 24
    QH: int = 24                     # query heads
    KVH: int = 8                     # key / value heads
    HD: int = 128                    # dims of a head
    DR: int = 16                     # dims of a head's relative-position state
    EXT: int = 1024                  # distances with a relative-position bias; the window of the sliding layers is as long
    KCONV: int = 4                   # taps of the short convolutions
    EXPERTS: int = 128
    TOPK: int = 8
    FF: int = 1152                   # channels of an expert
    ROUTE: float = 8.0               # factor of the normalised expert weights
    VOCAB: int = 201024              # rows of the tables
    TOKENS: int = 200058             # rows of the head that are tokens
    EPS: float = 1e-6
    CLIP: float = 22.627416997969522     # longest q and k of a head
    RCLIP: float = 8.0                   # longest relative-position state
    LOG_FLOOR: int = 8192                # full-attention layers: q and the relative states grow with log(position) from here
    LOG_ALPHA: float = 0.1
    GCAP: float = 4.0                    # soft caps inside an expert
    UCAP: float = 25.0
    LCAP: float = 30.0                   # and of the logits
    BLOCK: int = 6                       # layers of a residual block
    LOOP0: int = 6                       # looped layers: LOOP0 .. LOOP1 - 1, PASSES times
    LOOP1: int = 18
    PASSES: int = 3
    RANK: int = 64                       # of the message gates
    EOS: int = 200006

    @property
    def GLOBAL(s): return tuple(l for l in range(s.LAYERS) if (l + 1) % s.BLOCK == 0)       # full-attention layers: 5, 11, 17, 23

    @property
    def APPS(s):
        """The layer applications of one position, in order: (layer, pass)."""
        loop = range(s.LOOP0, s.LOOP1)
        return tuple([(l, 0) for l in range(s.LOOP0)] + [(l, p) for p in range(s.PASSES) for l in loop] + [(l, 0) for l in range(s.LOOP1, s.LAYERS)])

    def looped(s, l): return s.LOOP0 <= l < s.LOOP1


MINI = Config()
