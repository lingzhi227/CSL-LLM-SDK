import unittest

import numpy as np

from vdd.merge import crossing_bytes, merge, scan


class Merge(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.q, self.K, self.V = r.normal(size=(24, 256)) * 3, r.normal(size=(24, 900, 256)), r.normal(size=(24, 900, 256))
        self.want = merge([scan(self.q, self.K, self.V, 1 / 16)])
        s = np.einsum("hd,hpd->hp", self.q, self.K) / 16
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        np.testing.assert_allclose(self.want, np.einsum("hp,hpd->hd", p, self.V), rtol=1e-11, atol=1e-13)

    def parts(self, cuts):
        e = [0, *cuts, 900]
        return [scan(self.q, self.K[:, a:b], self.V[:, a:b], 1 / 16) for a, b in zip(e, e[1:])]

    def test_any_cut_gives_the_whole(self):
        for cuts in ([1], [450], [899], [0], [900], [100, 101, 700]):
            np.testing.assert_allclose(merge(self.parts(cuts)), self.want, rtol=1e-10, atol=1e-12)

    def test_scores_far_apart(self):
        K = self.K.copy(); K[:, :450] *= 400                                  # one place's scores dominate by far more than exp can represent
        whole = merge([scan(self.q, K, self.V, 1 / 16)])
        two = merge([scan(self.q, K[:, :450], self.V[:, :450], 1 / 16), scan(self.q, K[:, 450:], self.V[:, 450:], 1 / 16)])
        self.assertTrue(np.isfinite(two).all())
        np.testing.assert_allclose(two, whole, rtol=1e-10, atol=1e-12)

    def test_bytes(self):
        self.assertEqual(crossing_bytes(24, 256, 4, True), (16384, 12288 + 192))             # Qwen3.8; 16,384 is the message of split (e) in docs/design.md
        self.assertEqual(crossing_bytes(24, 256, 4, False), (12288, 12480))


if __name__ == "__main__":
    unittest.main()
