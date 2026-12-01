# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""dense-lm session: the page's generation logic in Python.

src/page.html and this file implement the same steps, and tools/open_url.py
checks that they produce the same text for the same seed:

  clean      characters the model does not know become the fallback character
  memos      the document's first lines are restated on a marked line after
             every memo_every characters, at a line end (tools/prepare.py)
  healing    the prompt's last chunk is not fed as tokens; the first tokens
             generated must spell it, so a half-typed word is completed
             the way the model would have tokenized it
  masks      memo marks are never sampled; right after a newline only
             tokens that start a line in the training text are allowed

Engine is the wasm module itself, run with wasmtime.
"""
import json
import os
import sys

import numpy as np
import wasmtime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch  # noqa: E402
import bpe  # noqa: E402
import prepare  # noqa: E402


class Engine:
    def __init__(self, wasm_path):
        self.store = wasmtime.Store(wasmtime.Engine())
        with open(wasm_path, "rb") as fh:
            module = wasmtime.Module(self.store.engine, fh.read())
        ex = wasmtime.Instance(self.store, module, []).exports(self.store)
        self.s_fn, self.f_fn, self.mem = ex["s"], ex["f"], ex["m"]
        self.p, self.z = ex["p"], ex["z"]
        g = lambda name: ex[name].value(self.store)
        self.km, self.kt, self.kn, self.kl = g("km"), g("kt"), g("kn"), g("kl")

    def reset(self):
        self.p.set_value(self.store, wasmtime.Val.i32(0))

    def seed(self, value):
        self.z.set_value(self.store, wasmtime.Val.i32(value))

    def feed(self, tok):
        self.f_fn(self.store, int(tok))

    def step(self, tok, temp=1.0):
        return self.s_fn(self.store, int(tok), float(temp))

    def read(self, addr, n):
        return self.mem.read(self.store, addr, addr + n)

    def probs(self, lg, vocab):
        return np.frombuffer(self.read(lg, 4 * vocab), dtype="<f4")

    def set_mask(self, mask):
        self.mem.write(self.store, np.asarray(mask, dtype="<f4").tobytes(), self.km)


class Session:
    def __init__(self, model_dir, wasm_path):
        with open(os.path.join(model_dir, "model.json")) as fh:
            self.meta = arch.normalize(json.load(fh))
        self.tok = bpe.Tokenizer.from_meta(self.meta)
        self.eng = Engine(wasm_path)
        chars = self.tok.chars
        self.unk = self.meta.get("unk") or (" " if " " in chars else chars[0])
        memo = self.meta["memo"] or {}
        self.every, self.limit = memo.get("every", 0), memo.get("chars", 0)
        self.mark = prepare.MEMO_MARK
        self.nl = self.tok.char_id.get("\n", -1)
        self.mk = self.tok.char_id.get(self.mark, -1)
        self.merged = bool(self.tok.merges)
        V = len(self.tok)
        self.line_start = np.zeros(V, dtype=bool)
        if self.eng.kl:
            bits = self.eng.read(self.eng.kl, (V + 7) // 8)
            for k in range(V):
                self.line_start[k] = bits[k >> 3] >> (k & 7) & 1
        self.not_mark = np.ones(V, dtype="<f4")
        if self.mk >= 0:
            self.not_mark[self.mk] = 0

    def clean(self, text):
        return "".join(c if c != self.mark and c in self.tok.char_id else self.unk for c in text)

    def header(self, text):
        return prepare.memo_header(text, self.limit)

    def memoize(self, text):
        return prepare.memoize(text, self.every, self.limit)

    def mask(self):
        m = self.not_mark.copy()
        if self.cur == self.nl and self.eng.kl:
            m *= self.line_start
        if self.prefix:
            p = self.prefix
            m *= np.array([s.startswith(p) or p.startswith(s) for s in self.tok.strings], dtype="<f4")
        return m

    def start(self, text):
        self.eng.reset()
        self.text = text = self.clean(text)
        self.prefix, self.count, self.memos = "", 0, 0
        self.cur = self.nl if self.nl >= 0 else 0
        if not text:
            return
        s, self.count = self.memoize(text)
        ch = bpe.chunks(s)
        if self.merged and ch and ch[-1] != "\n":
            self.prefix = ch.pop()
        ids = [i for c in ch for i in self.tok.encode_chunk(c)]
        if not ids:
            return
        self.cur = ids.pop()
        for k in ids:
            self.eng.feed(k)

    def step(self, temp):
        self.eng.set_mask(self.mask())
        k = self.eng.step(self.cur, temp)
        w = self.tok.strings[k]
        out = w
        if self.prefix:
            if self.prefix.startswith(w):
                self.prefix, out = self.prefix[len(w):], ""
            else:
                out, self.prefix = w[len(self.prefix):], ""
        self.text += out
        self.count += len(out)
        self.cur = k
        if self.every and out.endswith("\n") and self.count >= self.every:
            m = self.tok.encode(self.mark + self.header(self.text) + self.mark + "\n")
            self.eng.feed(self.cur)
            for j in m[:-1]:
                self.eng.feed(j)
            self.cur = m[-1]
            self.count = 0
            self.memos += 1
        return out

    def generate(self, prompt, n, temp, seed):
        """n sampled tokens after prompt; returns the text they add."""
        self.eng.seed(seed)
        self.start(prompt)
        return "".join(self.step(temp) for _ in range(n))

    def until(self, prompt, stop, max_chars, temp, seed):
        """Generates until the text added ends with stop or reaches max_chars."""
        self.eng.seed(seed)
        self.start(prompt)
        out = ""
        while len(out) < max_chars and not out.endswith(stop):
            out += self.step(temp)
        return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Generate text the way the page does.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--wasm", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    s = Session(args.model, args.wasm)
    print(args.prompt + s.generate(args.prompt, args.tokens, args.temp, args.seed))


if __name__ == "__main__":
    main()
