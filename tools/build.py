#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""dense-lm builder.

Turns an exported model (model.json + weights.bin from tools/train.py) into:
  - a single WebAssembly module with the weights and tables as its data segment
  - a data: URL that inflates and runs that module in a browser

Usage:
  python3 tools/build.py --model models/shakespeare --out dist/shakespeare
"""
import argparse
import base64
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.parse
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def leb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def assemble(wat_text):
    """WAT -> wasm bytes, via the wasmtime package or the wabt CLI."""
    try:
        import wasmtime
        return bytes(wasmtime.wat2wasm(wat_text))
    except ImportError:
        pass
    exe = shutil.which("wat2wasm")
    if not exe:
        sys.exit("need either 'pip install wasmtime' or wabt's wat2wasm on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "m.wat"), os.path.join(tmp, "m.wasm")
        with open(src, "w") as fh:
            fh.write(wat_text)
        subprocess.run([exe, src, "-o", dst], check=True)
        return open(dst, "rb").read()


def sections(wasm):
    """Yields (id, payload) for each section of a wasm binary."""
    assert wasm[:8] == b"\0asm\x01\0\0\0"
    i = 8
    while i < len(wasm):
        sid = wasm[i]
        i += 1
        size = shift = 0
        while True:
            b = wasm[i]
            i += 1
            size |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                break
        yield sid, wasm[i : i + size]
        i += size


def with_data_segment(wasm, data):
    """Drops custom sections and appends one active data segment at address 0."""
    out = bytearray(b"\0asm\x01\0\0\0")
    for sid, payload in sections(wasm):
        if sid == 0:
            continue
        assert sid != 11, "the engine source must not define its own data"
        out += bytes([sid]) + leb(len(payload)) + payload
    seg = b"\x01" + b"\x00" + b"\x41\x00\x0b" + leb(len(data)) + data
    out += b"\x0b" + leb(len(seg)) + seg
    return bytes(out)


def al(a, n=16):
    return (a + n - 1) // n * n


def f32s(v):
    return repr(arch.f32(v))


def layout(meta):
    """Memory layout and shape constants for the engine template, plus the
    pieces of the data segment that follow the tensor table."""
    meta = arch.normalize(meta)
    arch.check(meta)
    d, f, H, T, V = meta["d"], meta["f"], meta["heads"], meta["ctx"], meta["vocab"]
    L, loops, mixer, r = meta["layers"], meta["loops"], meta["mixer"], meta["rank"]
    shapes = arch.tensor_shapes(meta)
    nparams = sum(rows * cols for _, rows, cols in shapes)
    assert nparams == sum(meta["counts"]) and nparams % 2 == 0, "weights do not match the model shape"
    dh, v4 = d // H, (V + 3) // 4 * 4
    merges = meta["tokenizer"]["merges"] if meta["tokenizer"] else []
    ls = meta["line_start"] or []

    # Tables after the tensor table.
    table_end = 8 * len(shapes)
    aux = bytearray()
    aux += struct.pack(f"<{H}f", *arch.slopes(H, meta["global_heads"]))
    dbias_off = table_end + len(aux)
    if "r" in mixer:
        aux += struct.pack(f"<{d}f", *arch.decay_bias(d))
    lstart_off = table_end + len(aux)
    if ls:
        bits = bytearray(al((V + 7) // 8, 4))
        for t in ls:
            bits[t >> 3] |= 1 << (t & 7)
        aux += bits
    merges_off = table_end + len(aux)
    for a, b in merges:
        aux += struct.pack("<HH", a, b)
    packed = al(table_end + len(aux))
    aux += bytes(packed - table_end - len(aux))

    # Weights, then state, then scratch.
    w0 = al(packed + nparams // 2)
    addr, blocks = w0, []
    for i, kind in enumerate(mixer):
        blocks.append((kind, addr))
        addr += 4 * sum(rows * cols for _, rows, cols in arch.block_shapes(meta, kind))
    eoff = addr
    ring = al(eoff + 4 * V * d)
    ent = 3 * d * 4
    depth = [(mixer[i % L], blocks[i % L][1]) for i in range(L * loops)]
    n_att = sum(1 for k, _ in depth if k == "a")
    rstate = ring + n_att * T * ent
    n_rec = len(depth) - n_att
    rbytes = n_rec * 4 * d * 4
    x = al(rstate + rbytes)
    hb = x + 4 * d
    a = hb + 4 * d
    ug = a + 4 * d
    uc = ug + 8 * d
    gd = uc + 4 * d
    z = gd + 4 * max(r, 4)
    m = z + 4 * d
    s = m + 4 * f
    lg = s + 4 * T
    mask = lg + 4 * v4
    end = mask + 4 * v4

    # One call per layer of depth, each with its weights and its own state.
    stack, ra, rs = [], ring, rstate
    for kind, wb in depth:
        if kind == "a":
            stack.append(f"    (call $la (i32.const {wb}) (i32.const {ra}))")
            ra += T * ent
        else:
            stack.append(f"    (call $lr (i32.const {wb}) (i32.const {rs}))")
            rs += 4 * d * 4

    c = dict(
        PAGES=(end + 65535) // 65536, TABLE_END=table_end, SLOPES=table_end, DBIAS=dbias_off,
        LSTART=lstart_off, KL=lstart_off if ls else 0, MERGES=merges_off, NMERGES=len(merges),
        PACKED=packed, W0=w0, EOFF=eoff, RING=ring, RSTATE=rstate, RSTATE_BYTES=max(rbytes, 4),
        X=x, HB=hb, A=a, UG=ug, UC=uc, GD=gd, Z=z, M=m, MEND=m + 4 * f, S=s, LG=lg,
        MASK=mask, MASK_END=mask + 4 * v4,
        D=d, D2=2 * d, D3=3 * d, D4=4 * d, D8=8 * d, D12=12 * d, D16=16 * d, DH=dh, DH4=4 * dh,
        F=f, R=r, T=T, TMASK=T - 1, V=V, V4=v4, V4B=4 * v4, ENT=ent,
        INVD=f32s(1.0 / d), EPS=f32s(meta["eps"]), ISQ=f32s(1.0 / math.sqrt(dh)),
        STACK="\n".join(stack),
    )
    flags = {"A": n_att > 0, "R": n_rec > 0}
    return c, flags, bytes(aux), nparams, end


def preprocess(text, flags):
    """Keeps the lines between ';;#if X' and ';;#end' only when flags[X]."""
    out, keep = [], [True]
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(";;#if "):
            keep.append(keep[-1] and flags[s[6:].strip()])
        elif s == ";;#end":
            keep.pop()
        elif keep[-1]:
            out.append(line)
    assert len(keep) == 1, "unbalanced ;;#if"
    return "\n".join(out) + "\n"


def fill(template, consts):
    def sub(mo):
        return str(consts[mo.group(1)])
    return re.sub(r"\{\{([A-Z0-9_]+)\}\}", sub, template)


def pack_weights(meta, q):
    """Tensor table followed by the weights, two signed nibbles per byte."""
    lv = meta["levels"]
    assert q.min() >= -lv and q.max() <= lv and lv <= 7
    table = bytearray()
    for scale, count in zip(meta["scales"], meta["counts"]):
        table += struct.pack("<fi", scale, count // 2)
    u = (q.astype(np.int16) & 15).astype(np.uint8)
    return bytes(table), (u[0::2] | (u[1::2] << 4)).tobytes()


def deflate_raw(data, fast):
    if not fast:
        try:
            import zopfli.zlib
            # zlib framing is a 2 byte header and a 4 byte checksum around raw deflate.
            return zopfli.zlib.compress(data, numiterations=15)[2:-4], "zopfli"
        except ImportError:
            pass
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    return c.compress(data) + c.flush(), "zlib"


def build_url(page_template, consts, b64):
    """Page text -> data: URL. The payload stays raw base64; only the page
    markup around it is percent-encoded (same set as encodeURIComponent)."""
    lines = [line.strip() for line in page_template.splitlines()]
    page = "".join(l for l in lines if not (l.startswith("<!--") and l.endswith("-->")))
    page = fill(page.replace("{{B64}}", "\0"), consts)
    head, tail = page.split("\0")
    enc = lambda t: urllib.parse.quote(t, safe="-_.!~*'()")
    return "data:text/html," + enc(head) + b64 + enc(tail)


def js_string(s):
    """JSON string literal, ASCII only, with "<" escaped so no "</script>"."""
    return json.dumps(s).replace("<", "\\u003c")


def page_consts(meta, args):
    meta = arch.normalize(meta)
    chars = meta["vocab_chars"]
    unk = meta.get("unk") or (" " if " " in chars else chars[0])
    memo = meta.get("memo") or {}
    return dict(
        CHARS=js_string(chars), UNK=js_string(unk), MEMO_EVERY=memo.get("every", 0),
        MEMO_CHARS=memo.get("chars", 0), MEMO_JOIN=js_string(memo.get("join", " | ")),
        TEMP=("%g" % args.temp).lstrip("0") or "0", BUDGET=args.budget, RATE=args.rate, PAUSE=args.pause,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="directory with model.json and weights.bin")
    ap.add_argument("--out", required=True, help="output path stem, writes <out>.wasm, <out>.url, <out>.json")
    ap.add_argument("--temp", type=float, default=0.8, help="sampling temperature used by the page")
    ap.add_argument("--budget", type=int, default=1500, help="characters generated per run")
    ap.add_argument("--rate", type=int, default=2, help="tokens per animation frame")
    ap.add_argument("--pause", type=int, default=700, help="ms of idle typing before it continues")
    ap.add_argument("--fast", action="store_true", help="use zlib instead of zopfli")
    args = ap.parse_args()

    with open(os.path.join(args.model, "model.json")) as fh:
        meta = json.load(fh)
    q = np.fromfile(os.path.join(args.model, "weights.bin"), dtype=np.int8)
    consts, flags, aux, nparams, mem_end = layout(meta)

    wat = fill(preprocess(open(os.path.join(ROOT, "src", "dense_llm.wat")).read(), flags), consts)
    code = with_data_segment(assemble(wat), b"")
    table, packed_weights = pack_weights(meta, q)
    wasm = with_data_segment(assemble(wat), table + aux + packed_weights)
    code_bytes = len(code) - 5  # minus the empty data section
    code_packed = len(deflate_raw(code, True)[0])

    packed, method = deflate_raw(wasm, args.fast)
    assert zlib.decompress(packed, -15) == wasm
    b64 = base64.b64encode(packed).decode().rstrip("=")
    url = build_url(open(os.path.join(ROOT, "src", "page.html")).read(), page_consts(meta, args), b64)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".wasm", "wb") as fh:
        fh.write(wasm)
    with open(args.out + ".url", "w") as fh:
        fh.write(url)

    m = arch.normalize(meta)
    _, cnt = np.unique(q, return_counts=True)
    pr = cnt / cnt.sum()
    report = dict(
        corpus=meta.get("corpus"), vocab=m["vocab"], tokenizer="bpe" if m["tokenizer"] else "chars",
        mixer=m["mixer"], layers=m["layers"], loops=m["loops"], depth=m["layers"] * m["loops"],
        d=m["d"], heads=m["heads"], global_heads=m["global_heads"], ctx=m["ctx"],
        memo=bool(m["memo"]), line_start=len(m["line_start"] or []),
        params=nparams, levels=2 * m["levels"] + 1, val_loss=meta.get("val_loss"), val_bpc=meta.get("val_bpc"),
        engine_code_bytes=code_bytes, engine_code_deflated_bytes=code_packed, tables_bytes=len(aux),
        wasm_bytes=len(wasm), deflated_bytes=len(packed), deflate=method,
        entropy_bits_per_weight=round(float(-(pr * np.log2(pr)).sum()), 3),
        stored_bits_per_weight=round(8 * (len(packed) - code_packed) / nparams, 3),
        page_chars=len(url) - len(b64), url_chars=len(url), memory_bytes=mem_end,
    )
    with open(args.out + ".json", "w") as fh:
        json.dump(report, fh, indent=1)
    for k, v in report.items():
        print(f"{k:26s} {v}")


if __name__ == "__main__":
    main()
