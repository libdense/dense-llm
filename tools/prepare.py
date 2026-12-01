#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""dense-lm corpus builder.

Reads a corpus spec (TOML) that lists sources, and writes a prepared corpus
directory that tools/train.py and tools/verify.py read:

  train.txt    training text
  val.txt      held-out validation text
  vocab.json   the character set and the fallback character
  report.json  what was read, mapped, skipped and split, with checksums

Nothing is changed or dropped silently. Every character replacement comes
from a map the spec names, and is counted. A character outside the allowed
set stops the build and is listed with its first location, unless the spec
says on_unknown = "drop", in which case each dropped character is counted.

Memo lines (memo_every > 0): the start of each document (its first lines,
up to memo_chars) is restated on a marked line after every memo_every
characters, at a line end. The page inserts the same lines at run time,
by the same rule, so the model always has the document's setup in view.
The model is never trained to write memo lines, only to read them.

Usage:
  python3 tools/prepare.py examples/corpus/spec.toml --out corpora/example
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
import tomllib

# Characters every charset allows: newline, tab, printable ASCII.
ASCII = "\n\t" + "".join(chr(c) for c in range(0x20, 0x7F))

# Named character maps. A spec lists the ones it wants, in order.
MAPS = {
    "newlines": [("\r\n", "\n"), ("\r", "\n")],
    "bom": [("\ufeff", "")],
    "typographic": [
        ("\u2018", "'"), ("\u2019", "'"), ("\u201a", "'"), ("\u201b", "'"),
        ("\u201c", '"'), ("\u201d", '"'), ("\u201e", '"'), ("\u201f", '"'),
        ("\u2014", "--"), ("\u2013", "-"), ("\u2212", "-"), ("\u2010", "-"), ("\u2011", "-"),
        ("\u2026", "..."), ("\u2022", "*"), ("\u00d7", "x"),
        ("\u2192", "->"), ("\u2190", "<-"),
        ("\u00a0", " "), ("\u2009", " "), ("\u200a", " "), ("\u202f", " "),
        ("\u200b", ""),
    ],
    "tabs4": [("\t", "    ")],
}

SPEC_KEYS = {
    "name": str, "chunk_chars": int, "val_fraction": float, "separator": str,
    "charset": str, "extra_chars": str, "maps": list, "on_unknown": str,
    "dedupe": bool, "vocab": str, "memo_every": int, "memo_chars": int, "source": list,
}
SOURCE_KEYS = {
    "name": str, "path": str, "include": list, "exclude": list, "repeat": int,
    "hidden": bool, "skip_binary": bool,
}
DEFAULTS = dict(
    chunk_chars=4096, val_fraction=0.05, separator="\n\n", charset="ascii", extra_chars="",
    maps=["newlines", "bom"], on_unknown="error", dedupe=True, vocab="charset",
    memo_every=0, memo_chars=160,
)

# Marks a memo line: MEMO_MARK + header + MEMO_MARK + newline. Outside every
# charset, so it can never occur in a document.
MEMO_MARK = "\x1d"
MEMO_JOIN = " | "


def memo_header(text, limit):
    """The document's first non-blank lines joined by MEMO_JOIN, as many as
    fit in limit characters; the first line alone is cut to limit. The page
    computes the same string from the text typed and written so far."""
    lines = [l for l in text.split("\n") if l.strip(" \t")]
    if not lines:
        return ""
    head = lines[0][:limit]
    for line in lines[1:]:
        nxt = head + MEMO_JOIN + line
        if len(nxt) > limit:
            break
        head = nxt
    return head


def memoize(text, every, limit):
    """Inserts a memo line after each line end once every characters have
    passed since the last memo. Returns (text with memos, characters since
    the last memo). The page runs the same loop."""
    if not every:
        return text, len(text)
    head = memo_header(text, limit)
    out, count = [], 0
    for line in re.split(r"(?<=\n)", text):
        if not line:
            continue
        out.append(line)
        count += len(line)
        if line.endswith("\n") and count >= every:
            out.append(MEMO_MARK + head + MEMO_MARK + "\n")
            count = 0
    return "".join(out), count


class CorpusError(Exception):
    pass


def check_keys(table, allowed, where):
    for k, v in table.items():
        if k not in allowed:
            raise CorpusError(f"{where}: unknown key '{k}' (allowed: {', '.join(sorted(allowed))})")
        want = allowed[k]
        if want is float and isinstance(v, int):
            continue
        if not isinstance(v, want) or (want is int and isinstance(v, bool)):
            raise CorpusError(f"{where}: '{k}' must be {want.__name__}")


def load_spec(path):
    try:
        with open(path, "rb") as fh:
            spec = tomllib.load(fh)
    except FileNotFoundError:
        raise CorpusError(f"spec not found: {path}")
    except tomllib.TOMLDecodeError as e:
        raise CorpusError(f"{path}: {e}")
    check_keys(spec, SPEC_KEYS, path)
    if "name" not in spec:
        raise CorpusError(f"{path}: missing 'name'")
    if not spec.get("source"):
        raise CorpusError(f"{path}: no [[source]] entries")
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in spec.items() if k != "source"})
    if cfg["charset"] != "ascii":
        raise CorpusError(f"{path}: charset must be 'ascii' (add other characters with extra_chars)")
    if cfg["vocab"] not in ("charset", "corpus"):
        raise CorpusError(f"{path}: vocab must be 'charset' or 'corpus'")
    if cfg["on_unknown"] not in ("error", "drop"):
        raise CorpusError(f"{path}: on_unknown must be 'error' or 'drop'")
    if not 0.0 < cfg["val_fraction"] < 0.5:
        raise CorpusError(f"{path}: val_fraction must be between 0 and 0.5")
    if cfg["chunk_chars"] < 64:
        raise CorpusError(f"{path}: chunk_chars must be at least 64")
    if cfg["memo_every"] < 0 or cfg["memo_chars"] < 16:
        raise CorpusError(f"{path}: memo_every must be 0 or more and memo_chars at least 16")
    if cfg["memo_every"] and cfg["memo_every"] < 2 * cfg["memo_chars"]:
        raise CorpusError(f"{path}: memo_every must be at least twice memo_chars, so the header "
                          f"is complete before the first memo")
    for m in cfg["maps"]:
        if m not in MAPS:
            raise CorpusError(f"{path}: unknown map '{m}' (available: {', '.join(MAPS)})")
    for ch in cfg["extra_chars"]:
        if 0xD800 <= ord(ch) <= 0xDFFF or ord(ch) > 0xFFFF:
            raise CorpusError(f"{path}: extra_chars may only hold characters up to U+FFFF")
    sources, names = [], set()
    root = os.path.dirname(os.path.abspath(path))
    for i, src in enumerate(spec["source"]):
        where = f"{path}: source {i + 1}"
        check_keys(src, SOURCE_KEYS, where)
        for k in ("name", "path"):
            if k not in src:
                raise CorpusError(f"{where}: missing '{k}'")
        if src["name"] in names:
            raise CorpusError(f"{where}: duplicate source name '{src['name']}'")
        names.add(src["name"])
        s = dict(include=["*"], exclude=[], repeat=1, hidden=False, skip_binary=False)
        s.update(src)
        if s["repeat"] < 1:
            raise CorpusError(f"{where}: repeat must be at least 1")
        s["abspath"] = os.path.normpath(os.path.join(root, s["path"]))
        sources.append(s)
    return cfg, sources


def match_any(rel, patterns):
    base = rel.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(base, p) for p in patterns)


def list_files(src, report):
    """Files of one source, sorted, as (relative path, absolute path)."""
    top = src["abspath"]
    if os.path.isfile(top):
        return [(os.path.basename(top), top)]
    if not os.path.isdir(top):
        raise CorpusError(f"source '{src['name']}': path does not exist: {src['path']}")
    out = []
    for dirpath, dirnames, filenames in os.walk(top):
        if not src["hidden"]:
            hidden = [d for d in dirnames if d.startswith(".")]
            report["hidden_skipped"] += len(hidden)
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        dirnames.sort()
        for fn in sorted(filenames):
            if not src["hidden"] and fn.startswith("."):
                report["hidden_skipped"] += 1
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, top).replace(os.sep, "/")
            if match_any(rel, src["include"]) and not match_any(rel, src["exclude"]):
                out.append((rel, full))
    if not out:
        raise CorpusError(f"source '{src['name']}': no files matched {src['include']} under {src['path']}")
    return out


def apply_maps(text, names, counts):
    for name in names:
        for a, b in MAPS[name]:
            n = text.count(a)
            if n:
                text = text.replace(a, b)
                key = f"{name}: U+{ord(a[0]):04X}{'+...' if len(a) > 1 else ''} -> {b!r}"
                counts[key] = counts.get(key, 0) + n
    return text


def find_unknown(text, allowed, where, unknown):
    bad = set(text) - allowed
    for ch in bad:
        n = text.count(ch)
        e = unknown.setdefault(ch, {"count": 0, "first": None})
        e["count"] += n
        if e["first"] is None:
            i = text.index(ch)
            line = text.count("\n", 0, i) + 1
            col = i - (text.rfind("\n", 0, i) + 1) + 1
            e["first"] = f"{where}:{line}:{col}"
    return bad


def chunk(text, size):
    """Splits text into pieces of at most size characters, at a newline when
    one falls in the second half of the window."""
    out, i = [], 0
    while i < len(text):
        j = min(i + size, len(text))
        if j < len(text):
            k = text.rfind("\n", i + size // 2, j)
            if k >= 0:
                j = k + 1
        if text.count(MEMO_MARK, i, j) % 2:
            # Never cut inside a memo line: extend to the end of it.
            j = text.index("\n", text.index(MEMO_MARK, text.rindex(MEMO_MARK, i, j) + 1)) + 1
        out.append(text[i:j])
        i = j
    return out


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build(spec_path):
    """Builds a corpus in memory. Returns (train, val, vocab, report)."""
    cfg, sources = load_spec(spec_path)
    allowed = set(ASCII) | set(cfg["extra_chars"])
    report = dict(name=cfg["name"], settings={k: cfg[k] for k in DEFAULTS}, sources=[],
                  hidden_skipped=0, mapped={}, dropped={}, duplicates=[], binary_skipped=[])
    unknown, seen = {}, {}
    docs = []  # (source index, rel, text)
    for si, src in enumerate(sources):
        files = list_files(src, report)
        rs = dict(name=src["name"], path=src["path"], repeat=src["repeat"], files=0, chars=0)
        for rel, full in files:
            where = f"{src['name']}/{rel}"
            with open(full, "rb") as fh:
                raw = fh.read()
            if b"\0" in raw:
                if src["skip_binary"]:
                    report["binary_skipped"].append(where)
                    continue
                raise CorpusError(f"{where}: looks binary (contains NUL bytes); "
                                  f"exclude it or set skip_binary = true on the source")
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise CorpusError(f"{where}: not valid UTF-8 at byte {e.start}")
            text = apply_maps(text, cfg["maps"], report["mapped"])
            bad = find_unknown(text, allowed, where, unknown)
            if bad and cfg["on_unknown"] == "drop":
                for ch in bad:
                    key = f"U+{ord(ch):04X}"
                    report["dropped"][key] = report["dropped"].get(key, 0) + text.count(ch)
                text = "".join(c for c in text if c in allowed)
            if not text.strip():
                continue
            h = sha256(text)
            if cfg["dedupe"] and h in seen:
                report["duplicates"].append(f"{where} (same as {seen[h]})")
                continue
            seen[h] = where
            docs.append((si, rel, text))
            rs["files"] += 1
            rs["chars"] += len(text)
        report["sources"].append(rs)

    if unknown and cfg["on_unknown"] == "error":
        rows = sorted(unknown.items(), key=lambda kv: -kv[1]["count"])
        lines = [f"  U+{ord(c):04X} {c!r:>8}  x{e['count']:<8} first at {e['first']}" for c, e in rows[:40]]
        more = f"\n  ... and {len(rows) - 40} more" if len(rows) > 40 else ""
        raise CorpusError(
            f"{len(rows)} character(s) outside the allowed set:\n" + "\n".join(lines) + more +
            "\nAdd a map (maps = [\"newlines\", \"bom\", \"typographic\"]), allow them with "
            "extra_chars, or set on_unknown = \"drop\".")
    if not docs:
        raise CorpusError("no text left after reading the sources")

    # Chunk every document, then send the chunks with the smallest content
    # hashes to validation until val_fraction of the characters is reached.
    pieces = []  # (doc index, chunk index, text)
    memos = 0
    for di, (_, _, text) in enumerate(docs):
        if cfg["memo_every"]:
            text, _ = memoize(text, cfg["memo_every"], cfg["memo_chars"])
            memos += text.count(MEMO_MARK) // 2
        for ci, c in enumerate(chunk(text, cfg["chunk_chars"])):
            pieces.append((di, ci, c))
    if len(pieces) < 2:
        raise CorpusError("corpus is a single chunk; lower chunk_chars so it can be split")
    total = sum(len(p[2]) for p in pieces)
    target = cfg["val_fraction"] * total
    order = sorted(range(len(pieces)), key=lambda i: sha256(pieces[i][2]) + f"{i:012d}")
    val_ids, got = set(), 0
    for i in order:
        if got >= target or len(val_ids) == len(pieces) - 1:
            break
        val_ids.add(i)
        got += len(pieces[i][2])

    def assemble(ids, with_repeat):
        """Joins pieces: adjacent chunks of one document stay contiguous,
        anything else gets the separator."""
        out, prev = [], None
        for rep in range(max(s["repeat"] for s in sources) if with_repeat else 1):
            for i in range(len(pieces)):
                if i not in ids:
                    continue
                di, ci, c = pieces[i]
                if with_repeat and rep >= sources[docs[di][0]]["repeat"]:
                    continue
                if out and not (prev is not None and prev == (rep, di, ci - 1)):
                    out.append(cfg["separator"])
                out.append(c)
                prev = (rep, di, ci)
        return "".join(out)

    train_ids = set(range(len(pieces))) - val_ids
    train = assemble(train_ids, True)
    val = assemble(val_ids, False)
    for rs, (si, src) in zip(report["sources"], enumerate(sources)):
        rs["val_chars"] = sum(len(pieces[i][2]) for i in val_ids if docs[pieces[i][0]][0] == si)
        rs["train_chars"] = sum(len(pieces[i][2]) for i in train_ids if docs[pieces[i][0]][0] == si) * src["repeat"]
    for rs in report["sources"]:
        rs["train_share"] = round(rs["train_chars"] / max(1, len(train)), 4)

    # "charset": every allowed character gets a token, so anything typed into
    # the page is read as itself. "corpus": only characters that occur.
    used = set(train) | set(val)
    if cfg["memo_every"]:
        allowed = allowed | {MEMO_MARK}
    chars = "".join(sorted(used | allowed if cfg["vocab"] == "charset" else used))
    unk = " " if " " in chars else chars[0]
    vocab = dict(chars=chars, unk=unk)
    report.update(
        memo=dict(every=cfg["memo_every"], chars=cfg["memo_chars"], mark=MEMO_MARK, join=MEMO_JOIN,
                  count=memos) if cfg["memo_every"] else None,
        chunks=len(pieces), val_chunks=len(val_ids), train_chars=len(train), val_chars=len(val),
        vocab_size=len(chars), vocab_unused="".join(sorted(set(chars) - used)),
        train_sha256=sha256(train), val_sha256=sha256(val),
    )
    return train, val, vocab, report


def write(out_dir, train, val, vocab, report):
    os.makedirs(out_dir, exist_ok=True)
    for name, text in (("train.txt", train), ("val.txt", val)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    with open(os.path.join(out_dir, "vocab.json"), "w") as fh:
        json.dump(vocab, fh, indent=1)
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1)


def print_report(report, vocab):
    print(f"corpus {report['name']}")
    print(f"{'source':16s} {'files':>6s} {'chars':>10s} {'repeat':>6s} {'train':>10s} {'share':>6s} {'val':>8s}")
    for s in report["sources"]:
        print(f"{s['name']:16s} {s['files']:6d} {s['chars']:10d} {s['repeat']:6d} "
              f"{s['train_chars']:10d} {100 * s['train_share']:5.1f}% {s['val_chars']:8d}")
    print(f"train {report['train_chars']} chars, val {report['val_chars']} chars "
          f"({report['val_chunks']} of {report['chunks']} chunks)")
    print(f"vocab {report['vocab_size']} chars, fallback {vocab['unk']!r}: {vocab['chars']!r}")
    if report.get("memo"):
        m = report["memo"]
        print(f"memo lines: {m['count']} (every {m['every']} chars, header up to {m['chars']} chars)")
    if report["vocab_unused"]:
        print(f"in the vocab but not in the text: {report['vocab_unused']!r}")
    for key in ("mapped", "dropped"):
        for k, n in sorted(report[key].items()):
            print(f"{key:8s} {k}  x{n}")
    for key in ("duplicates", "binary_skipped"):
        for w in report[key]:
            print(f"{key:14s} {w}")
    if report["hidden_skipped"]:
        print(f"hidden files and folders skipped: {report['hidden_skipped']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", help="corpus spec, TOML")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()
    try:
        train, val, vocab, report = build(args.spec)
    except CorpusError as e:
        sys.exit(f"error: {e}")
    write(args.out, train, val, vocab, report)
    print_report(report, vocab)


if __name__ == "__main__":
    main()
