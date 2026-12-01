#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""dense-lm verifier.

Checks a built module against the PyTorch model it was exported from:
  1. per-position probabilities on one context block (parity)
  2. validation loss over non-overlapping blocks, engine vs PyTorch
  3. streaming parity: the engine runs without resets, so its attention
     rings wrap and its recurrent state carries on. The reference is
     PyTorch over the whole stretch with attention limited to a band of
     ctx positions, which is what a wrapped ring computes. Then the
     streaming loss over the validation text.
  4. a fixed-seed sample and its SHA-256, for cross-runtime comparison

Losses are in bits per character, counting only targets the model is
trained on (memo lines excluded).

Usage:
  python3 tools/verify.py --model models/shakespeare --wasm dist/shakespeare.wasm --corpus data/input.txt
"""
import argparse
import hashlib
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import train  # noqa: E402
from session import Engine  # noqa: E402

TOL = 1e-3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--wasm", required=True)
    ap.add_argument("--corpus", required=True, help="the corpus the model was trained on")
    ap.add_argument("--limit", type=int, default=0, help="validation tokens to use, 0 for all")
    args = ap.parse_args()

    model, meta, tok = train.model_from_dir(args.model)
    consts, _, _, _, _ = build.layout(meta)
    T, V, LG = meta["ctx"], meta["vocab"], consts["LG"]

    data = train.Corpus(args.corpus, tok, meta["vocab_chars"])
    val, keep = data.val.numpy(), data.val_keep.numpy()
    if args.limit:
        val, keep = val[: args.limit], keep[: args.limit]
    if len(val) < T + 1:
        sys.exit(f"validation text is {len(val)} tokens, shorter than ctx + 1")
    lengths = data.lengths.numpy()

    eng = Engine(args.wasm)
    ok = True

    # 1. Parity on one block.
    blk = val[:T]
    with torch.no_grad():
        ref = torch.softmax(model(torch.tensor(blk[None])), -1)[0].numpy()
    eng.reset()
    got = np.stack([(eng.step(t), eng.probs(LG, V).copy())[1] for t in blk])
    diff = float(np.abs(got - ref).max())
    print(f"1. parity, max |p_engine - p_torch| over {T} positions: {diff:.2e}")
    ok &= diff < TOL

    # 2. Block validation loss, engine vs PyTorch.
    nb = (len(val) - 1) // T
    _, torch_bpc = train.evaluate(model, torch.tensor(val), torch.tensor(keep), data.lengths, T)
    nll = chars = 0.0
    for b in range(nb):
        eng.reset()
        for i in range(b * T, (b + 1) * T):
            eng.step(val[i])
            if keep[i + 1]:
                nll -= math.log(max(float(eng.probs(LG, V)[val[i + 1]]), 1e-30))
                chars += lengths[val[i + 1]]
    eng_bpc = nll / chars / math.log(2)
    print(f"2. block validation loss: torch {torch_bpc:.4f}  engine {eng_bpc:.4f} bits/char")
    ok &= abs(torch_bpc - eng_bpc) < 3e-3

    # 3. Streaming. The first 4T positions cover the first fill of each ring
    # and three full wraps.
    n = min(len(val) - 1, 4 * T)
    with torch.no_grad():
        ref = torch.softmax(model(torch.tensor(val[None, :n]), window=T), -1)[0].numpy()
    eng.reset()
    nll = chars = worst = 0.0
    for i in range(len(val) - 1):
        eng.step(val[i])
        p = eng.probs(LG, V)
        if i < n:
            worst = max(worst, float(np.abs(p - ref[i]).max()))
        if keep[i + 1]:
            nll -= math.log(max(float(p[val[i + 1]]), 1e-30))
            chars += lengths[val[i + 1]]
    stream = nll / chars / math.log(2)
    print(f"3. streaming parity over the first {n} positions ({max(0, n - T) // T} ring wraps): {worst:.2e}")
    print(f"   streaming validation loss over {len(val) - 1} tokens: {stream:.4f} bits/char")
    ok &= worst < TOL

    # 4. Fixed-seed sample, raw sampler (no page masks).
    eng.reset()
    eng.seed(12345)
    toks, t = [], train.start_token(tok)
    for _ in range(400):
        t = eng.step(t, 0.8)
        toks.append(t)
    digest = hashlib.sha256(np.array(toks, dtype="<u2").tobytes()).hexdigest()
    print(f"4. sample, seed 12345, 400 tokens at temperature 0.8, sha256 {digest}")
    print(tok.decode(toks))

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
