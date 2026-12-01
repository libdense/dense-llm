# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""Tests for tools/bpe.py. Run: python3 -m unittest discover -s tests"""
import glob
import json
import os
import shutil
import subprocess
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import bpe  # noqa: E402

def _read(path):
    with open(path) as fh:
        return fh.read()


TEXT = "".join(_read(p) for p in sorted(glob.glob(os.path.join(ROOT, "examples", "corpus", "*", "*"))))
MIXED = "TITLE: A Krabby Patty\n\n[Scene. 10 a.m.]\n  two  spaces, tab\there; x=1+2 (ok)!\n\x1dmemo | line\x1d\n"
CHARS = "".join(sorted(set(TEXT + MIXED)))


class BpeTest(unittest.TestCase):
    def test_round_trip(self):
        tok = bpe.train(TEXT, CHARS, 400)
        for text in (TEXT, MIXED, ""):
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_deterministic(self):
        a, b = bpe.train(TEXT, CHARS, 300), bpe.train(TEXT, CHARS, 300)
        self.assertEqual(a.merges, b.merges)

    def test_compresses(self):
        tok = bpe.train(TEXT, CHARS, 400)
        self.assertLess(len(tok.encode(TEXT)), len(TEXT) / 1.8)

    def test_marks_and_newlines_stay_single(self):
        tok = bpe.train(TEXT + MIXED * 50, CHARS, 400)
        for s in tok.strings[len(tok.chars):]:
            self.assertFalse(any(c in s for c in "\x1c\x1d\x1e\x1f\n"), repr(s))

    def test_chunks_cover_text(self):
        for text in (TEXT, MIXED):
            self.assertEqual("".join(bpe.chunks(text)), text)

    def test_vocab_cap(self):
        tok = bpe.train(TEXT, CHARS, len(CHARS) + 7)
        self.assertEqual(len(tok), len(CHARS) + 7)

    def test_unknown_character_fails(self):
        tok = bpe.Tokenizer("ab")
        with self.assertRaises(bpe.TokenizerError):
            tok.encode("abc")

    def test_save_load(self):
        import tempfile
        tok = bpe.train(TEXT, CHARS, 300)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokenizer.json")
            tok.save(path)
            back = bpe.Tokenizer.load(path)
        self.assertEqual(back.strings, tok.strings)

    def test_page_uses_the_same_pattern(self):
        with open(os.path.join(ROOT, "src", "page.html")) as fh:
            page = fh.read()
        self.assertIn("X=/" + bpe.PATTERN + "/g", page)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_javascript_chunks_match(self):
        js = ("const fs=require('fs');const t=fs.readFileSync(0,'utf8');"
              "process.stdout.write(JSON.stringify(t.match(/" + bpe.PATTERN + "/g)))")
        for text in (TEXT, MIXED):
            out = subprocess.run(["node", "-e", js], input=text, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(out.stdout), bpe.chunks(text))


if __name__ == "__main__":
    unittest.main()
