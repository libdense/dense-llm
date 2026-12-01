# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""dense-lm architecture definitions shared by the trainer, the builder,
the verifier and the session. No torch here: every number the engine reads
is computed once, in plain Python, and rounded to float32 the same way for
everyone.

A model is a stack of `layers` distinct blocks run `loops` times, so the
depth is layers * loops while only `layers` blocks are stored. Each block is
attention ('a') or recurrent ('r'), set per block by the `mixer` string.

  attention  ALiBi causal attention over a ring of `ctx` positions. The
             last `global_heads` heads have slope 0: no distance penalty.
  recurrent  selective diagonal recurrence: input-dependent decay through a
             low-rank gate, a convex state update, a 4-tap causal depthwise
             convolution in front, and a gated, normalized output. Fixed
             size state, no window.

Both block types end in the same ReLU MLP. No biases, no gains: every
stored tensor is a quantized matrix.
"""
import math
import struct

EPS = 1e-5
CONV_TAPS = 4
DECAY_HALFLIFE_MIN = 1.0
DECAY_HALFLIFE_MAX = 4096.0

# Shape presets. vocab is the tokenizer size each was sized for; the model
# takes its real vocabulary from the tokenizer. Sizes assume about 3.3 bits
# per stored weight, which is what deflate gets on trained 4-bit weights.
PRESETS = {
    "tiny":    dict(d=64,  heads=4, layers=1, loops=6, ctx=256, rank=16, batch=64, vocab=512),
    "default": dict(d=128, heads=4, layers=2, loops=4, ctx=256, rank=32, batch=32, vocab=1024),
    "large":   dict(d=288, heads=8, layers=2, loops=4, ctx=512, rank=32, batch=16, vocab=1024),
}

# What a v0.0.2 command line meant when no preset is given.
LEGACY = dict(d=96, heads=4, layers=4, loops=1, ctx=128, rank=16, batch=64)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def slopes(heads, global_heads=0):
    """ALiBi slopes, 2^(-8(h+1)/H) for head h; the last global_heads are 0."""
    ratio = 2.0 ** (-8.0 / heads)
    return [0.0 if h >= heads - global_heads else f32(ratio ** (h + 1)) for h in range(heads)]


def decay_bias(width):
    """Fixed per-channel bias of the recurrent decay gate: halflives spread
    geometrically from DECAY_HALFLIFE_MIN to DECAY_HALFLIFE_MAX tokens, so
    slow channels exist from the first step. sigmoid(bias) = 0.5^(1/h)."""
    out = []
    lo, hi = math.log(DECAY_HALFLIFE_MIN), math.log(DECAY_HALFLIFE_MAX)
    for i in range(width):
        h = math.exp(lo + (hi - lo) * i / max(1, width - 1))
        a = min(max(math.exp(math.log(0.5) / h), 1e-6), 1 - 1e-6)
        out.append(f32(math.log(a) - math.log1p(-a)))
    return out


def normalize(meta):
    """Fills in the keys a v0.0.2 model.json does not have."""
    m = dict(meta)
    m.setdefault("loops", 1)
    m.setdefault("mixer", "a" * m["layers"])
    m.setdefault("global_heads", 0)
    m.setdefault("rank", 16)
    m.setdefault("tokenizer", None)
    m.setdefault("memo", None)
    m.setdefault("line_start", None)
    return m


def check(cfg):
    """Raises ValueError on a shape the engine cannot run."""
    d, H, f = cfg["d"], cfg["heads"], cfg["f"]
    if len(cfg["mixer"]) != cfg["layers"] or set(cfg["mixer"]) - {"a", "r"}:
        raise ValueError("mixer must have one 'a' or 'r' per layer")
    if d % (4 * H):
        raise ValueError("d / heads must be a multiple of 4")
    if f % 4 or cfg["rank"] % 4:
        raise ValueError("f and rank must be multiples of 4")
    if cfg["ctx"] & (cfg["ctx"] - 1):
        raise ValueError("ctx must be a power of two")
    if not 0 <= cfg["global_heads"] <= H:
        raise ValueError("global_heads must be between 0 and heads")
    if not 1 <= cfg["levels"] <= 7:
        raise ValueError("levels must fit a signed nibble (1 to 7)")


def block_shapes(cfg, kind):
    """Stored tensors of one block, in engine order: (name, rows, cols)."""
    d, f, r = cfg["d"], cfg["f"], cfg["rank"]
    if kind == "a":
        mix = [("qkv", 3 * d, d), ("proj", d, d)]
    else:
        mix = [("win", 2 * d, d), ("conv", CONV_TAPS, d), ("gdown", r, d), ("gup", d, r), ("wout", d, d)]
    return mix + [("fc1", f, d), ("fc2", d, f)]


def tensor_shapes(cfg):
    out = []
    for i, kind in enumerate(cfg["mixer"]):
        out += [(f"blocks.{i}.{n}", rows, cols) for n, rows, cols in block_shapes(cfg, kind)]
    out.append(("emb", cfg["vocab"], cfg["d"]))
    return out


def n_params(cfg):
    return sum(rows * cols for _, rows, cols in tensor_shapes(cfg))
