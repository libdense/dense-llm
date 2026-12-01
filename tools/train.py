#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""dense-lm trainer.

Trains a small language model with low-bit quantization-aware training and
exports it in the order the WebAssembly engine reads it. The architecture is
described in tools/arch.py and computed identically by src/dense_llm.wat.

Tokens are characters, or subwords when --tokenizer names a tokenizer.json
from tools/bpe.py. Validation is reported in bits per character either
way, so character and subword models compare directly.

The corpus is either a directory made by tools/prepare.py (train.txt,
val.txt, vocab.json, report.json) or a plain text file, which is split 90/10
with the vocabulary taken from its characters. Memo lines written by
prepare.py are kept in the input but never used as targets.

With --init, training starts from an exported model (fine-tuning). The
stored shape comes from that model; --loops, --ctx and --global-heads may
still be changed, since none of them adds weights. Embedding rows are copied
for tokens whose text both vocabularies share.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch  # noqa: E402
from bpe import Tokenizer  # noqa: E402

EPS = arch.EPS

# Step size as a multiple of mean(|W|), per level count. Chosen so the clip
# range sits near the usual optimum for a bell-shaped weight distribution.
ALPHA = {1: 1.00, 2: 1.10, 3: 0.96, 4: 0.80, 5: 0.70, 6: 0.60, 7: 0.54}


def quant_scale(w, levels, alpha):
    return (w.detach().abs().mean() * alpha).clamp_min(1e-8)


def quantize(w, levels, alpha):
    """Returns (q, scale) with q an integer-valued tensor in [-levels, levels]."""
    s = quant_scale(w, levels, alpha)
    q = torch.clamp(torch.round(w.detach() / s), -levels, levels)
    return q, s


def fake_quant(w, levels, alpha):
    """Straight-through estimator: forward uses scale*q, backward sees w."""
    if levels <= 0:
        return w
    q, s = quantize(w, levels, alpha)
    return w + (q * s - w).detach()


def alibi_bias(slope_list, n, window=0):
    """ALiBi attention bias for n positions: -slope_h * (i - j) for j <= i,
    -inf above the diagonal. With window > 0, also -inf for i - j >= window,
    which is what the engine's ring buffer computes once it has wrapped."""
    sl = torch.tensor(slope_list, dtype=torch.float32)
    i = torch.arange(n)
    dist = (i[:, None] - i[None, :]).float()
    bias = -sl[:, None, None] * dist[None]
    masked = dist < 0
    if window:
        masked |= dist >= window
    return bias.masked_fill(masked[None], float("-inf"))


def rmsnorm(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def _shift(x, k, fill):
    """out[:, t] = x[:, t - k] along dim 1, with fill shifted in."""
    if k >= x.shape[1]:
        return torch.full_like(x, fill)
    return torch.cat([torch.full_like(x[:, :k], fill), x[:, :-k]], dim=1)


def _scan(a, b):
    """Inclusive parallel prefix scan of s_t = a_t * s_{t-1} + b_t, s_{-1} = 0,
    over dim 1. Each step is an affine map; maps compose associatively."""
    k = 1
    while k < a.shape[1]:
        b = a * _shift(b, k, 0.0) + b
        a = a * _shift(a, k, 1.0)
        k *= 2
    return b


class LinearScan(torch.autograd.Function):
    """The recurrence with a hand-written backward: the gradient of a linear
    recurrence is the same recurrence run in reverse, so memory stays at
    one copy of the states instead of log2(T)."""

    @staticmethod
    def forward(ctx, a, b):
        with torch.no_grad():
            s = _scan(a, b)
        ctx.save_for_backward(a, s)
        return s

    @staticmethod
    def backward(ctx, gs):
        a, s = ctx.saved_tensors
        coeff = torch.zeros_like(a)
        coeff[:, :-1] = a[:, 1:]
        with torch.no_grad():
            g = _scan(coeff.flip(1), gs.contiguous().flip(1)).flip(1)
        prev = torch.cat([torch.zeros_like(s[:, :1]), s[:, :-1]], dim=1)
        return g * prev, g


def scan(a, b):
    """Runs in float32 at least: slow channels underflow in half precision."""
    dt = b.dtype
    work = torch.float32 if dt in (torch.float16, torch.bfloat16) else dt
    return LinearScan.apply(a.to(work), b.to(work)).to(dt)


class Mlp(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Parameter(torch.empty(cfg["f"], cfg["d"]))
        self.fc2 = nn.Parameter(torch.empty(cfg["d"], cfg["f"]))

    def mlp(self, x, q):
        return F.linear(F.relu(F.linear(rmsnorm(x), q(self.fc1))), q(self.fc2))


class Attention(Mlp):
    kind = "a"

    def __init__(self, cfg):
        super().__init__(cfg)
        d = cfg["d"]
        self.cfg = cfg
        self.qkv = nn.Parameter(torch.empty(3 * d, d))
        self.proj = nn.Parameter(torch.empty(d, d))

    def tensors(self):
        return [self.qkv, self.proj, self.fc1, self.fc2]

    def forward(self, x, bias, q, drop):
        d, H = self.cfg["d"], self.cfg["heads"]
        B, T, _ = x.shape
        dh = d // H
        a, k, v = F.linear(rmsnorm(x), q(self.qkv)).split(d, dim=-1)
        a = a.view(B, T, H, dh).transpose(1, 2)
        k = k.view(B, T, H, dh).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(a, k, v, attn_mask=bias[None, :, :T, :T].to(x.dtype))
        x = x + drop(F.linear(y.transpose(1, 2).reshape(B, T, d), q(self.proj)))
        return x + drop(self.mlp(x, q))


class Recurrent(Mlp):
    kind = "r"

    def __init__(self, cfg):
        super().__init__(cfg)
        d, r = cfg["d"], cfg["rank"]
        self.cfg = cfg
        self.win = nn.Parameter(torch.empty(2 * d, d))
        self.conv = nn.Parameter(torch.empty(arch.CONV_TAPS, d))
        self.gdown = nn.Parameter(torch.empty(r, d))
        self.gup = nn.Parameter(torch.empty(d, r))
        self.wout = nn.Parameter(torch.empty(d, d))
        self.register_buffer("dbias", torch.tensor(arch.decay_bias(d), dtype=torch.float32), persistent=False)

    def tensors(self):
        return [self.win, self.conv, self.gdown, self.gup, self.wout, self.fc1, self.fc2]

    def forward(self, x, bias, q, drop):
        d = self.cfg["d"]
        h = rmsnorm(x)
        u, g = F.linear(h, q(self.win)).split(d, dim=-1)
        # Causal depthwise conv: tap k multiplies u[t - 3 + k].
        w = q(self.conv).t().unsqueeze(1)
        u = F.conv1d(F.pad(u.transpose(1, 2), (arch.CONV_TAPS - 1, 0)), w, groups=d).transpose(1, 2)
        z = F.linear(F.linear(h, q(self.gdown)), q(self.gup)) + self.dbias
        s = scan(torch.sigmoid(z), torch.sigmoid(-z) * F.silu(u))
        x = x + drop(F.linear(rmsnorm(s) * F.silu(g), q(self.wout)))
        return x + drop(self.mlp(x, q))


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        arch.check(cfg)
        self.cfg = cfg
        d = cfg["d"]
        depth = cfg["layers"] * cfg["loops"]
        self.emb = nn.Parameter(torch.empty(cfg["vocab"], d))
        self.blocks = nn.ModuleList([Attention(cfg) if k == "a" else Recurrent(cfg) for k in cfg["mixer"]])
        self.drop = nn.Dropout(cfg["dropout"])
        nn.init.normal_(self.emb, std=0.02)
        out_std = 0.02 / math.sqrt(2 * depth)
        for b in self.blocks:
            nn.init.normal_(b.fc1, std=0.02)
            nn.init.normal_(b.fc2, std=out_std)
            if b.kind == "a":
                nn.init.normal_(b.qkv, std=0.02)
                nn.init.normal_(b.proj, std=out_std)
            else:
                nn.init.normal_(b.win, std=0.02)
                nn.init.uniform_(b.conv, -0.5, 0.5)
                nn.init.normal_(b.gdown, std=0.02)
                nn.init.zeros_(b.gup)
                nn.init.normal_(b.wout, std=out_std)
        self.slopes = arch.slopes(cfg["heads"], cfg["global_heads"])
        self.register_buffer("bias", alibi_bias(self.slopes, cfg["ctx"]), persistent=False)

    def q(self, w):
        return fake_quant(w, self.cfg["levels"], self.cfg["alpha"])

    def tensors(self):
        """Stored matrices in engine order (arch.tensor_shapes)."""
        out = []
        for b in self.blocks:
            out += b.tensors()
        return out + [self.emb]

    def forward(self, idx, window=0):
        """Logits for every position. window > 0 limits attention to the last
        window positions, which is the engine streaming past its ring."""
        e = self.q(self.emb)
        x = e[idx]
        T = idx.shape[1]
        bias = self.bias if T <= self.cfg["ctx"] and not window else alibi_bias(self.slopes, T, window).to(x.device)
        for _ in range(self.cfg["loops"]):
            for b in self.blocks:
                x = b(x, bias, self.q, self.drop)
        return rmsnorm(x) @ e.t()


class Corpus:
    """Token ids of a corpus, which targets count, and characters per token."""

    def __init__(self, path, tok=None, base_chars=None):
        chars, unk, train_text, val_text, info = load_corpus(path, base_chars)
        self.tok = tok or Tokenizer(chars)
        missing = (set(train_text) | set(val_text)) - set(self.tok.chars)
        if missing:
            raise SystemExit(f"corpus has characters outside the tokenizer: {sorted(missing)!r}")
        self.unk, self.info = unk, info
        self.memo = info.get("memo")
        self.train = torch.tensor(self.tok.encode(train_text), dtype=torch.long)
        self.val = torch.tensor(self.tok.encode(val_text), dtype=torch.long)
        self.train_keep = target_keep(self.train, self.tok, self.memo)
        self.val_keep = target_keep(self.val, self.tok, self.memo)
        self.lengths = torch.tensor([len(s) for s in self.tok.strings], dtype=torch.float32)


def target_keep(ids, tok, memo):
    """False for tokens inside a memo line (marks, header and the newline
    after it): the page inserts those, so the model never learns to write
    them, only to read them."""
    keep = torch.ones(len(ids), dtype=torch.bool)
    if not memo or memo["mark"] not in tok.char_id:
        return keep
    m = ids == tok.char_id[memo["mark"]]
    c = torch.cumsum(m.long(), 0)
    inside = (c % 2 == 1) | m
    nl = tok.char_id.get("\n")
    if nl is not None:
        closed = torch.zeros_like(m)
        closed[1:] = m[:-1] & (c[:-1] % 2 == 0)
        inside |= closed & (ids == nl)
    return ~inside


def line_start(ids, tok, memo):
    """Tokens that begin a line somewhere in the training text. The page
    samples only these right after a newline."""
    nl = tok.char_id.get("\n")
    if nl is None:
        return []
    nxt = set(ids[1:][ids[:-1] == nl].tolist())
    if memo and memo["mark"] in tok.char_id:
        nxt.discard(tok.char_id[memo["mark"]])
    return sorted(nxt)


def load_corpus(path, vocab=None):
    """Returns (chars, unk, train_text, val_text, info).

    path is a prepared corpus directory or a plain text file. When vocab is
    given (a trained model's characters), every corpus character must be in it.
    """
    if os.path.isdir(path):
        for name in ("train.txt", "val.txt", "vocab.json"):
            if not os.path.exists(os.path.join(path, name)):
                raise SystemExit(f"{path}: missing {name}; build it with tools/prepare.py")

        def read(name, as_json=False):
            with open(os.path.join(path, name), encoding="utf-8", newline="") as fh:
                return json.load(fh) if as_json else fh.read()
        train, val = read("train.txt"), read("val.txt")
        v = read("vocab.json", True)
        chars, unk = v["chars"], v["unk"]
        rep = read("report.json", True) if os.path.exists(os.path.join(path, "report.json")) else {}
        info = dict(corpus=rep.get("name", os.path.basename(os.path.normpath(path))),
                    train_sha256=rep.get("train_sha256"), val_sha256=rep.get("val_sha256"),
                    memo=rep.get("memo"))
    else:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        split = int(0.9 * len(text))
        train, val = text[:split], text[split:]
        chars = "".join(sorted(set(text)))
        unk = " " if " " in chars else chars[0]
        info = dict(corpus=os.path.basename(path), split="last 10% of the file")
    if vocab is not None:
        chars = vocab
        unk = unk if unk in chars else (" " if " " in chars else chars[0])
    missing = (set(train) | set(val)) - set(chars)
    if missing:
        raise SystemExit(f"corpus has characters outside the vocabulary: {sorted(missing)!r}")
    return chars, unk, train, val, info


def start_token(tok):
    """Token used to start an unprompted sample; matches the page."""
    return tok.char_id.get("\n", 0)


def model_from_dir(model_dir, device="cpu"):
    """Loads an exported model with its float weights."""
    with open(os.path.join(model_dir, "model.json")) as fh:
        meta = arch.normalize(json.load(fh))
    cfg = {k: meta[k] for k in CFG_KEYS}
    model = Model(cfg)
    model.load_state_dict(torch.load(os.path.join(model_dir, "latent.pt"), map_location=device))
    return model.to(device).eval(), meta, Tokenizer.from_meta(meta)


CFG_KEYS = ("vocab", "d", "f", "layers", "loops", "heads", "ctx", "levels", "alpha", "dropout",
            "mixer", "global_heads", "rank")


def init_from(model, tok, init_dir):
    """Loads an exported model's float weights into model, mapping the
    embedding by token text. Returns a short description for the log."""
    old, meta, old_tok = model_from_dir(init_dir)
    state = {k: v for k, v in old.state_dict().items()}
    emb = model.emb.detach().cpu().clone()
    old_ids = {s: i for i, s in enumerate(old_tok.strings)}
    shared = [i for i, s in enumerate(tok.strings) if s in old_ids]
    for i in shared:
        emb[i] = state["emb"][old_ids[tok.strings[i]]]
    state["emb"] = emb
    model.load_state_dict(state)
    return f"init from {init_dir}: {len(shared)} of {len(tok)} tokens carried over"


@torch.no_grad()
def evaluate(model, ids, keep, lengths, ctx, batch=32):
    """(nats per token, bits per character) over non-overlapping blocks,
    counting only kept targets."""
    model.eval()
    nb = (len(ids) - 1) // ctx
    dev = next(model.parameters()).device
    x = ids[: nb * ctx].view(nb, ctx)
    y = ids[1 : nb * ctx + 1].view(nb, ctx)
    k = keep[1 : nb * ctx + 1].view(nb, ctx)
    nll = toks = chars = 0.0
    for i in range(0, nb, batch):
        xb, yb, kb = x[i : i + batch].to(dev), y[i : i + batch].to(dev), k[i : i + batch].to(dev)
        lp = F.cross_entropy(model(xb).flatten(0, 1).float(), yb.flatten(), reduction="none")
        kf = kb.flatten().float()
        nll += float((lp * kf).sum())
        toks += float(kf.sum())
        chars += float((lengths.to(dev)[yb.flatten()] * kf).sum())
    model.train()
    return nll / max(toks, 1), nll / max(chars, 1) / math.log(2)


@torch.no_grad()
def sample(model, tok, n, temp, seed):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    ctx = model.cfg["ctx"]
    dev = next(model.parameters()).device
    idx = torch.tensor([[start_token(tok)]])
    for _ in range(n):
        logits = model(idx[:, -ctx:].to(dev))[:, -1].float().cpu() / temp
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1, generator=g)], 1)
    model.train()
    return tok.decode(idx[0, 1:].tolist())


def export(model, tok, out_dir, stats):
    """Writes model.json (config, tokenizer, scales), weights.bin (int8) and
    latent.pt (the float training weights, for verify.py and fine-tuning)."""
    cfg = model.cfg
    os.makedirs(out_dir, exist_ok=True)
    scales, counts, blobs = [], [], []
    for w in model.tensors():
        q, s = quantize(w, cfg["levels"], cfg["alpha"])
        scales.append(float(s))
        counts.append(q.numel())
        blobs.append(q.to(torch.int8).cpu().numpy().reshape(-1))
    np.concatenate(blobs).tofile(os.path.join(out_dir, "weights.bin"))
    meta = dict(cfg)
    meta.update(vocab_chars=tok.chars, scales=scales, counts=counts, eps=EPS, **stats)
    if tok.merges:
        meta["tokenizer"] = dict(type="bpe", chars=tok.chars, merges=[list(m) for m in tok.merges])
    with open(os.path.join(out_dir, "model.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(out_dir, "latent.pt"))


def resolve_shape(args):
    """Fills unset shape arguments from --init, then --preset, then the
    v0.0.2 defaults."""
    shape = ("d", "heads", "layers", "loops", "ctx", "rank", "batch")
    if args.init:
        with open(os.path.join(args.init, "model.json")) as fh:
            m = arch.normalize(json.load(fh))
        for k in ("d", "heads", "layers", "f", "levels", "alpha", "mixer", "rank"):
            setattr(args, k, m[k])
        for k in ("loops", "ctx", "global_heads"):
            if getattr(args, k) is None:
                setattr(args, k, m[k])
    base = arch.PRESETS[args.preset] if args.preset else arch.LEGACY
    for k in shape:
        if getattr(args, k) is None:
            setattr(args, k, base[k])
    if args.global_heads is None:
        args.global_heads = args.heads // 4 if args.preset else 0
    named = {"attention": "a" * args.layers, "recurrent": "r" * args.layers,
             "hybrid": ("ra" * args.layers)[: args.layers]}
    args.mixer = named.get(args.mixer, args.mixer) or "a" * args.layers
    args.f = args.f or 4 * args.d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="prepared corpus directory, or a plain text file")
    ap.add_argument("--out", required=True, help="output directory for the exported model")
    ap.add_argument("--tokenizer", default="", help="tokenizer.json from tools/bpe.py; default characters")
    ap.add_argument("--preset", default="", choices=["", *arch.PRESETS], help="shape preset")
    ap.add_argument("--mixer", default="", help="per stored layer: 'a' attention, 'r' recurrent, e.g. 'ra'; "
                    "or attention, recurrent, hybrid")
    ap.add_argument("--layers", type=int, default=None, help="stored blocks")
    ap.add_argument("--loops", type=int, default=None, help="times the stored blocks run; depth = layers * loops")
    ap.add_argument("--d", type=int, default=None, help="model width (multiple of 4*heads)")
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--global-heads", type=int, default=None, help="heads with no distance penalty")
    ap.add_argument("--rank", type=int, default=None, help="rank of the recurrent decay gate")
    ap.add_argument("--f", type=int, default=0, help="MLP width, default 4*d")
    ap.add_argument("--ctx", type=int, default=None, help="training context in tokens; attention ring size")
    ap.add_argument("--levels", type=int, default=7, help="weights are integers in [-levels, levels], 1..7")
    ap.add_argument("--alpha", type=float, default=0.0, help="step size as a multiple of mean|W|")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads, 0 for the PyTorch default")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    ap.add_argument("--init", default="", help="exported model directory to fine-tune from")
    args = ap.parse_args()
    resolve_shape(args)

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                       else "cpu" if args.device == "auto" else args.device)

    tok = Tokenizer.load(args.tokenizer) if args.tokenizer else None
    data = Corpus(args.corpus, tok)
    tok = data.tok
    if len(data.val) < args.ctx + 1:
        raise SystemExit(f"validation text is {len(data.val)} tokens, shorter than ctx + 1")
    cpt = sum(len(tok.strings[i]) for i in data.val.tolist()) / len(data.val)
    print(f"corpus {data.info['corpus']}: train {len(data.train)} tokens, val {len(data.val)} tokens, "
          f"{cpt:.2f} chars/token, vocab {len(tok)}, device {dev}", flush=True)

    cfg = dict(vocab=len(tok), d=args.d, f=args.f, layers=args.layers, loops=args.loops, heads=args.heads,
               ctx=args.ctx, levels=args.levels, alpha=args.alpha or ALPHA[args.levels],
               dropout=args.dropout, mixer=args.mixer, global_heads=args.global_heads, rank=args.rank)
    try:
        model = Model(cfg)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    if args.init:
        print(init_from(model, tok, args.init), flush=True)
        data.info["init"] = os.path.basename(os.path.normpath(args.init))
    model = model.to(dev)
    npar = arch.n_params(cfg)
    print(f"params {npar} (~{npar * 3.3 / 8 / 1024:.0f} KB at 3.3 bits), depth {args.layers * args.loops}, "
          f"cfg {cfg}", flush=True)
    if len(data.train) < 2 * npar:
        print(f"note: {len(data.train)} training tokens for {npar} parameters; "
              f"expect it to memorize rather than generalize", flush=True)
    ls = line_start(data.train, tok, data.memo)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t)))

    train_ids, keep = data.train.to(dev), data.train_keep.to(dev)
    gen = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    best = float("inf")
    run = 0.0
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            vl, bpc = evaluate(model, data.val, data.val_keep, data.lengths, args.ctx)
            dt = time.time() - t0
            tps = step * args.batch * args.ctx / max(dt, 1e-9)
            print(f"step {step:6d}  train {run:.4f}  val {vl:.4f}  {bpc:.4f} bits/char  {dt:7.1f}s  "
                  f"{tps:8.0f} tok/s", flush=True)
            if bpc < best:
                best = bpc
                export(model, tok, args.out, dict(val_loss=vl, val_bpc=bpc, steps_done=step, params=npar,
                                                  unk=data.unk, line_start=ls, **data.info))
            if step == args.steps:
                break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ix = torch.randint(len(train_ids) - args.ctx - 1, (args.batch,), generator=gen)
        off = (ix[:, None] + torch.arange(args.ctx)[None]).to(dev)
        x, y, k = train_ids[off], train_ids[off + 1], keep[off + 1].float()
        lp = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="none")
        loss = (lp * k.flatten()).sum() / k.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run = loss.item() if step == 0 else 0.98 * run + 0.02 * loss.item()

    # Reload the best export so the printed sample matches what ships.
    model.load_state_dict(torch.load(os.path.join(args.out, "latent.pt"), map_location=dev))
    print(f"best {best:.4f} bits/char")
    print(sample(model, tok, 120, 0.8, 1))


if __name__ == "__main__":
    main()
