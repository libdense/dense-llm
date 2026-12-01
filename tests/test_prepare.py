# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""Tests for tools/prepare.py. Run: python3 -m unittest discover -s tests"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import prepare  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LINE = "The quick brown fox jumps over the lazy dog.\n"


class Corpus:
    """A throwaway corpus folder with a spec."""

    def __init__(self, files, spec_extra="", sources=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        for rel, data in files.items():
            path = os.path.join(self.dir, "src", rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        sources = sources or '[[source]]\nname = "s"\npath = "src"\n'
        self.spec = os.path.join(self.dir, "spec.toml")
        with open(self.spec, "w") as fh:
            fh.write('name = "t"\nchunk_chars = 256\nval_fraction = 0.2\n' + spec_extra + "\n" + sources)

    def build(self):
        return prepare.build(self.spec)

    def close(self):
        self.tmp.cleanup()


class PrepareTest(unittest.TestCase):
    def corpus(self, *a, **k):
        c = Corpus(*a, **k)
        self.addCleanup(c.close)
        return c

    def test_example_spec_builds(self):
        train, val, vocab, report = prepare.build(os.path.join(ROOT, "examples", "corpus", "spec.toml"))
        self.assertTrue(train and val)
        self.assertTrue(set(train) | set(val) <= set(vocab["chars"]))
        self.assertEqual([s["name"] for s in report["sources"]], ["notes", "code", "chat"])

    def test_deterministic(self):
        c = self.corpus({"a.txt": LINE * 40, "b.txt": LINE.upper() * 40})
        self.assertEqual(c.build()[3]["train_sha256"], c.build()[3]["train_sha256"])

    def test_split_holds_out_about_val_fraction(self):
        c = self.corpus({f"f{i}.txt": f"{i}: " + LINE * 20 for i in range(10)})
        _, _, _, r = c.build()
        share = r["val_chars"] / (r["val_chars"] + r["train_chars"])
        self.assertGreater(share, 0.1)
        self.assertLess(share, 0.35)

    def test_unknown_character_fails_with_location(self):
        c = self.corpus({"a.txt": LINE * 10 + "caf\u00e9\n"})
        with self.assertRaises(prepare.CorpusError) as e:
            c.build()
        self.assertIn("U+00E9", str(e.exception))
        self.assertIn("s/a.txt:11:4", str(e.exception))

    def test_extra_chars_allows_character(self):
        c = self.corpus({"a.txt": (LINE + "caf\u00e9\n") * 10}, 'extra_chars = "\\u00e9"')
        _, _, vocab, _ = c.build()
        self.assertIn("\u00e9", vocab["chars"])

    def test_drop_is_counted(self):
        c = self.corpus({"a.txt": (LINE + "caf\u00e9\n") * 10}, 'on_unknown = "drop"')
        train, val, _, r = c.build()
        self.assertEqual(r["dropped"], {"U+00E9": 10})
        self.assertNotIn("\u00e9", train + val)

    def test_typographic_map_is_counted(self):
        c = self.corpus({"a.txt": ("\u201cHi\u201d \u2014 it\u2019s fine\u2026\n" + LINE) * 10},
                        'maps = ["newlines", "typographic"]')
        train, val, _, r = c.build()
        self.assertIn('"Hi" -- it\'s fine...', train + val)
        self.assertEqual(sum(r["mapped"].values()), 50)

    def test_newlines_map(self):
        c = self.corpus({"a.txt": (LINE.rstrip("\n") + "\r\n") * 20})
        train, val, _, _ = c.build()
        self.assertNotIn("\r", train + val)

    def test_binary_file_fails(self):
        c = self.corpus({"a.txt": LINE * 20, "b.bin": b"\x00\x01\x02"})
        with self.assertRaises(prepare.CorpusError) as e:
            c.build()
        self.assertIn("binary", str(e.exception))

    def test_binary_file_skipped_when_asked(self):
        c = self.corpus({"a.txt": LINE * 20, "b.bin": b"\x00\x01\x02"},
                        sources='[[source]]\nname = "s"\npath = "src"\nskip_binary = true\n')
        _, _, _, r = c.build()
        self.assertEqual(r["binary_skipped"], ["s/b.bin"])

    def test_bad_utf8_fails(self):
        c = self.corpus({"a.txt": LINE.encode() * 20 + b"\xff\n"})
        with self.assertRaises(prepare.CorpusError) as e:
            c.build()
        self.assertIn("UTF-8", str(e.exception))

    def test_no_match_fails(self):
        c = self.corpus({"a.txt": LINE * 20},
                        sources='[[source]]\nname = "s"\npath = "src"\ninclude = ["*.md"]\n')
        with self.assertRaises(prepare.CorpusError) as e:
            c.build()
        self.assertIn("no files matched", str(e.exception))

    def test_missing_path_fails(self):
        c = self.corpus({"a.txt": LINE}, sources='[[source]]\nname = "s"\npath = "nope"\n')
        with self.assertRaises(prepare.CorpusError):
            c.build()

    def test_unknown_key_fails(self):
        c = self.corpus({"a.txt": LINE * 20}, "chunk_size = 10")
        with self.assertRaises(prepare.CorpusError) as e:
            c.build()
        self.assertIn("chunk_size", str(e.exception))

    def test_duplicates_reported(self):
        c = self.corpus({"a.txt": LINE * 20, "b.txt": LINE * 20, "c.txt": LINE.upper() * 20})
        _, _, _, r = c.build()
        self.assertEqual(len(r["duplicates"]), 1)

    def test_hidden_files_skipped(self):
        c = self.corpus({"a.txt": LINE * 20, ".git/config": "x", ".notes.txt": LINE.upper() * 20,
                         "b.txt": LINE.lower() * 20})
        _, _, _, r = c.build()
        self.assertEqual(r["sources"][0]["files"], 2)
        self.assertEqual(r["hidden_skipped"], 2)

    def test_repeat_weights_training_only(self):
        files = {f"f{i}.txt": f"{i}: " + LINE * 20 for i in range(6)}
        base = self.corpus(files).build()[3]
        rep = self.corpus(files, sources='[[source]]\nname = "s"\npath = "src"\nrepeat = 3\n').build()[3]
        self.assertEqual(rep["val_chars"], base["val_chars"])
        self.assertGreater(rep["train_chars"], 2.9 * base["train_chars"])

    def test_vocab_charset_covers_ascii(self):
        c = self.corpus({"a.txt": LINE * 20})
        _, _, vocab, _ = c.build()
        self.assertEqual(len(vocab["chars"]), 97)
        self.assertEqual(vocab["unk"], " ")

    def test_vocab_corpus_only_used(self):
        c = self.corpus({"a.txt": LINE * 20}, 'vocab = "corpus"')
        _, _, vocab, _ = c.build()
        self.assertEqual(set(vocab["chars"]), set(LINE))


if __name__ == "__main__":
    unittest.main()


class MemoTest(unittest.TestCase):
    def corpus(self, *a, **k):
        c = Corpus(*a, **k)
        self.addCleanup(c.close)
        return c

    def test_header_and_cadence(self):
        doc = "TITLE: X\n\n[Scene one.]\n" + "".join(f"line {i:03d} of the story.\n" for i in range(60))
        out, _ = prepare.memoize(doc, 200, 60)
        lines = [l for l in out.split("\n") if l.startswith(prepare.MEMO_MARK)]
        self.assertTrue(lines)
        self.assertEqual(lines[0], prepare.MEMO_MARK + "TITLE: X | [Scene one.] | line 000 of the story."
                         + prepare.MEMO_MARK)
        self.assertEqual(len(set(lines)), 1)
        self.assertGreaterEqual(len(lines), len(doc) // 200 - 1)
        self.assertEqual(out.replace(lines[0] + "\n", ""), doc)

    def test_first_line_cut_to_limit(self):
        self.assertEqual(prepare.memo_header("x" * 50 + "\nnext", 20), "x" * 20)

    def test_memo_build(self):
        files = {f"f{i}.txt": "TITLE: Doc %d\n" % i + LINE * 30 for i in range(6)}
        c = self.corpus(files, "memo_every = 300\nmemo_chars = 100")
        train, val, vocab, r = c.build()
        self.assertIn(prepare.MEMO_MARK, vocab["chars"])
        self.assertGreater(r["memo"]["count"], 6)
        for line in (train + val).split("\n"):
            self.assertIn(line.count(prepare.MEMO_MARK), (0, 2))

    def test_memo_every_must_cover_header(self):
        c = self.corpus({"a.txt": LINE * 20}, "memo_every = 100\nmemo_chars = 80")
        with self.assertRaises(prepare.CorpusError):
            c.build()
