"""Pictures of any bytes for tests, on the device and in the twin."""
import numpy as np

from models.inkling2_mini.vit import pack


class Picture:
    def __init__(self, s, rows, columns, rng):
        """filling: any numbers, from the last patch row and the last but one column on"""
        n = rows * columns
        self.s, self.at = s, (n, rows, columns)
        x = rng.integers(0, 256, (4 * n, s.PIX)).astype(np.uint8)
        np_ = s.counts(n)[1]
        self.px = pack.pixels_of(s, x, np_)
        self.x = np.pad(x, ((0, s.B * np_ - len(x)), (0, s.W * s.pix - s.PIX))).reshape(-1, s.W, s.pix)
        self.fill, self.filled = rng.normal(0, .1, (3, 3, s.D)).astype(np.float32), (2 * rows - 1, 2 * columns - 2)

    def start(self, region): region._start(self.px, *self.at, self.fill, self.filled)
    def twin(self, twin): return twin.run(self.x, *self.at, fill=self.fill, filled=self.filled).reshape(self.at[0], -1)[:, :self.s.OUT]
