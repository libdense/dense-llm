#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""dense-lm subword tokenizer (byte-pair encoding over characters).

Text is first cut into chunks by one regular expression, the same one the
page uses (src/page.html). Merges never cross a chunk boundary, so a word
with its leading space ("  Krabby" -> " Krabby") can become one token while
punctuation, digits, newlines and memo markers stay separate.

Token ids: the corpus characters first, in sorted order, then one id per
merge in the order the merges were learned. A token's text is the text of
its two parts joined, so the merge list alone rebuilds every token.

tokenizer.json:
  {"type": "bpe", "chars": "<sorted characters>", "merges": [[a, b], ...]}

Usage:
  python3 tools/bpe.py train --corpus corpora/mine --vocab 1024
  python3 tools/bpe.py stats --corpus corpora/mine
"""
import argparse
import json
import os
import re
import sys

# Kept in step with the page: a memo marker alone, a word with an optional
# leading space, digits with an optional leading space, other symbols with
# an optional leading space, a newline, a lone space.
PATTERN = r"[\x1c-\x1f]|[ ]?[A-Za-z]+|[ ]?[0-9]+|[ ]?[^A-Za-z0-9 \n\x1c-\x1f]+|\n|[ ]"
CHUNK = re.compile(PATTERN)


class TokenizerError(Exception):
    pass


def chunks(text):
    return CHUNK.findall(text)


class Tokenizer:
    """Character tokens plus learned merges. With no merges it is a plain
    character tokenizer, which is what models without a tokenizer.json use."""

    def __init__(self, chars, merges=()):
        self.chars = chars
        self.merges = [tuple(m) for m in merges]
        self.char_id = {c: i for i, c in enumerate(chars)}
        self.rank = {m: r for r, m in enumerate(self.merges)}
        self.strings = list(chars)
        for a, b in self.merges:
            self.strings.append(self.strings[a] + self.strings[b])
        self.cache = {}

    @classmethod
    def from_meta(cls, meta):
        """From a model.json (or a tokenizer.json) dictionary."""
        tok = meta.get("tokenizer")
        if tok:
            return cls(tok["chars"], tok["merges"])
        if "chars" in meta and "merges" in meta:
            return cls(meta["chars"], meta["merges"])
        return cls(meta["vocab_chars"])

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        if d.get("type") != "bpe":
            raise TokenizerError(f"{path}: not a dense-lm tokenizer")
        return cls(d["chars"], d["merges"])

    def save(self, path):
        with open(path, "w") as fh:
            json.dump({"type": "bpe", "chars": self.chars, "merges": [list(m) for m in self.merges]}, fh)

    def __len__(self):
        return len(self.strings)

    def encode_chunk(self, chunk):
        hit = self.cache.get(chunk)
        if hit is not None:
            return hit
        try:
            ids = [self.char_id[c] for c in chunk]
        except KeyError as e:
            raise TokenizerError(f"character {e.args[0]!r} is not in the tokenizer")
        if self.merges:
            while len(ids) > 1:
                best, at = None, -1
                for i in range(len(ids) - 1):
                    r = self.rank.get((ids[i], ids[i + 1]))
                    if r is not None and (best is None or r < best):
                        best, at = r, i
                if best is None:
                    break
                a, b = self.merges[best]
                new = len(self.chars) + best
                out, i = [], 0
                while i < len(ids):
                    if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                        out.append(new)
                        i += 2
                    else:
                        out.append(ids[i])
                        i += 1
                ids = out
        self.cache[chunk] = ids
        return ids

    def encode(self, text):
        out = []
        for c in chunks(text):
            out.extend(self.encode_chunk(c))
        return out

    def decode(self, ids):
        return "".join(self.strings[i] for i in ids)


def train(text, chars, vocab_size, min_count=2, protect="\x1c\x1d\x1e\x1f\n"):
    """Learns merges until vocab_size tokens or no pair occurs min_count
    times. Ties break toward the smaller (left, right) id pair, so the same
    text always gives the same merges."""
    if vocab_size < len(chars):
        raise TokenizerError(f"vocab {vocab_size} is smaller than the {len(chars)} base characters")
    char_id = {c: i for i, c in enumerate(chars)}
    counts = {}
    for c in chunks(text):
        counts[c] = counts.get(c, 0) + 1
    words, freq = [], []
    for w, n in counts.items():
        if len(w) > 1 and not any(ch in protect for ch in w):
            words.append([char_id[ch] for ch in w])
            freq.append(n)
    pairs, where = {}, {}

    def add(wi, sign):
        w = words[wi]
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pairs[p] = pairs.get(p, 0) + sign * freq[wi]
            if sign > 0:
                where.setdefault(p, set()).add(wi)

    for wi in range(len(words)):
        add(wi, 1)
    merges = []
    while len(chars) + len(merges) < vocab_size:
        best = None
        for p, n in pairs.items():
            if n >= min_count and (best is None or n > best[0] or (n == best[0] and p < best[1])):
                best = (n, p)
        if best is None:
            break
        p = best[1]
        new = len(chars) + len(merges)
        merges.append(p)
        for wi in list(where.get(p, ())):
            w = words[wi]
            if len(w) < 2:
                continue
            add(wi, -1)
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == p[0] and w[i + 1] == p[1]:
                    out.append(new)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            words[wi] = out
            add(wi, 1)
        pairs = {q: n for q, n in pairs.items() if n > 0}
        where.pop(p, None)
    return Tokenizer(chars, merges)


def read_corpus(corpus):
    def read(name):
        with open(os.path.join(corpus, name), encoding="utf-8", newline="") as fh:
            return fh.read()
    with open(os.path.join(corpus, "vocab.json")) as fh:
        vocab = json.load(fh)
    return read("train.txt"), read("val.txt"), vocab["chars"]


def stats(tok, text):
    ids = tok.encode(text)
    return dict(tokens=len(ids), chars=len(text), chars_per_token=round(len(text) / max(1, len(ids)), 3),
                vocab=len(tok))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="learn merges from a prepared corpus")
    t.add_argument("--corpus", required=True, help="prepared corpus directory (tools/prepare.py)")
    t.add_argument("--vocab", type=int, default=1024, help="total tokens, characters included")
    t.add_argument("--out", default="", help="default: <corpus>/tokenizer.json")
    s = sub.add_parser("stats", help="characters per token on train and val")
    s.add_argument("--corpus", required=True)
    s.add_argument("--tokenizer", default="", help="default: <corpus>/tokenizer.json")
    args = ap.parse_args()

    train_text, val_text, chars = read_corpus(args.corpus)
    if args.cmd == "train":
        tok = train(train_text, chars, args.vocab)
        out = args.out or os.path.join(args.corpus, "tokenizer.json")
        tok.save(out)
        print(f"wrote {out}: {len(tok.chars)} characters + {len(tok.merges)} merges = {len(tok)} tokens")
    else:
        tok = Tokenizer.load(args.tokenizer or os.path.join(args.corpus, "tokenizer.json"))
    for name, text in (("train", train_text), ("val", val_text)):
        print(f"{name:5s} " + "  ".join(f"{k} {v}" for k, v in stats(tok, text).items()))
    longest = sorted(tok.strings[len(tok.chars):], key=len, reverse=True)[:12]
    if longest:
        print("longest tokens:", ", ".join(repr(x) for x in longest))


if __name__ == "__main__":
    try:
        main()
    except TokenizerError as e:
        sys.exit(f"error: {e}")
