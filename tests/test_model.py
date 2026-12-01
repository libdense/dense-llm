# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""Tests for the model in tools/train.py and tools/arch.py."""
import os
import sys
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import arch  # noqa: E402
import bpe  # noqa: E402
import train  # noqa: E402


def cfg(**k):
    c = dict(vocab=50, d=32, f=64, layers=2, loops=2, heads=4, ctx=16, levels=7, alpha=0.54,
             dropout=0.0, mixer="ra", global_heads=1, rank=8)
    c.update(k)
    return c


def sequential(a, b):
    s, out = torch.zeros_like(a[:, 0]), []
    for t in range(a.shape[1]):
        s = a[:, t] * s + b[:, t]
        out.append(s)
    return torch.stack(out, 1)


class ModelTest(unittest.TestCase):
    def test_scan_matches_sequential(self):
        torch.manual_seed(0)
        a = torch.rand(2, 41, 3, dtype=torch.float64, requires_grad=True)
        b = torch.randn(2, 41, 3, dtype=torch.float64, requires_grad=True)
        w = torch.randn(2, 41, 3, dtype=torch.float64)
        s1, s2 = train.scan(a, b), sequential(a, b)
        self.assertLess(float((s1 - s2).detach().abs().max()), 1e-12)
        g1 = torch.autograd.grad((s1 * w).sum(), (a, b))
        g2 = torch.autograd.grad((s2 * w).sum(), (a, b))
        for x, y in zip(g1, g2):
            self.assertLess(float((x - y).abs().max()), 1e-12)

    def test_tensor_order_matches_arch(self):
        for mixer in ("aa", "ra", "rr"):
            m = train.Model(cfg(mixer=mixer))
            got = [tuple(t.shape) for t in m.tensors()]
            want = [(r, c) for _, r, c in arch.tensor_shapes(m.cfg)]
            self.assertEqual(got, want)
            self.assertEqual(sum(t.numel() for t in m.tensors()), arch.n_params(m.cfg))

    def test_causal(self):
        torch.manual_seed(1)
        for mixer in ("aa", "ra", "rr"):
            m = train.Model(cfg(mixer=mixer)).eval()
            x = torch.randint(0, 50, (1, 16))
            y = x.clone()
            y[0, 10] = (y[0, 10] + 1) % 50
            with torch.no_grad():
                a, b = m(x), m(y)
            self.assertLess(float((a[0, :10] - b[0, :10]).abs().max()), 1e-6)
            self.assertGreater(float((a[0, 10:] - b[0, 10:]).abs().max()), 1e-6)

    def test_global_heads_have_zero_slope(self):
        self.assertEqual(arch.slopes(8, 2)[-2:], [0.0, 0.0])
        self.assertGreater(min(arch.slopes(8, 2)[:-2]), 0.0)
        self.assertEqual(arch.slopes(4, 0), [0.25, 0.0625, 0.015625, 0.00390625])

    def test_decay_bias_spans_halflives(self):
        b = arch.decay_bias(32)
        sig = lambda z: 1 / (1 + 2.718281828459045 ** -z)
        self.assertAlmostEqual(sig(b[0]), 0.5, places=4)
        self.assertGreater(sig(b[-1]), 0.9998)

    def test_memo_targets_are_masked(self):
        tok = bpe.Tokenizer("\n\x1dab")
        ids = torch.tensor(tok.encode("ab\n\x1dab\x1d\nba"))
        keep = train.target_keep(ids, tok, {"mark": "\x1d"})
        self.assertEqual(keep.tolist(), [True, True, True, False, False, False, False, False, True, True])

    def test_check_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            arch.check(cfg(mixer="ax"))
        with self.assertRaises(ValueError):
            arch.check(cfg(d=36))
        with self.assertRaises(ValueError):
            arch.check(cfg(ctx=24))


if __name__ == "__main__":
    unittest.main()
