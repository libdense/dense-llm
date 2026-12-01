#!/usr/bin/env python3
"""Scores Krabby Patty scenes for coherence.

Each scene is checked for:
  end       reaches THE END
  cast      every speaker is in the cast or is the customer
  name      the customer's name matches in the title, the order and the delivery
  modifier  the order, the repeat-back and the delivery agree, and the
            cooking steps obey it (no pickles -> no pickles laid down, ...)
  order     the steps run bottom bun, patty on bun, top bun, plate
  coherent  all of the above

Usage:
  python3 data/spongebob/check_patty.py --files data/spongebob/patty
  python3 data/spongebob/check_patty.py --model <model dir> --wasm <module> --samples 200 --temp 0.8
"""
import argparse
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAST = {"SPONGEBOB", "SQUIDWARD", "PATRICK", "MR. KRABS", "PLANKTON"}
MODS = ["no pickles", "extra pickles", "extra cheese", "no onions", "no tomato", "double patty", "extra sauce"]
PROMPT = "TITLE: A Krabby Patty for "


def expected(mod):
    """(phrases that must appear, phrases that must not) in the cooking steps."""
    pickles = {"no pickles": 0, "extra pickles": 4}.get(mod, 2)
    must, never = [], []
    pick_words = {0: ("no pickles today", "puts it back"), 2: ("two pickles",),
                  4: ("four pickles", "one, two, three, four")}
    for k, words in pick_words.items():
        (must if k == pickles else never).append(words)
    cheese2 = mod == "extra cheese"
    (must if cheese2 else never).append(("two slices",))
    (never if cheese2 else must).append(("one slice of cheese",))
    no_on = mod == "no onions"
    (must if no_on else never).append(("hold the onions", "onion bowl out of the way"))
    (never if no_on else must).append(("sprinkle of onions", "chopped onions"))
    no_tom = mod == "no tomato"
    (must if no_tom else never).append(("no tomato for this one", "skips the tomato"))
    (never if no_tom else must).append(("slice of tomato",))
    dbl = mod == "double patty"
    (must if dbl else never).append(("second patty",))
    sauce2 = mod == "extra sauce"
    (must if sauce2 else never).append(("two swirls of ketchup",))
    (never if sauce2 else must).append(("one swirl of ketchup", "a swirl of ketchup"))
    return must, never


def score(text):
    r = dict(end=False, cast=False, name=False, modifier=False, order=False)
    end = text.find("\nTHE END")
    r["end"] = end >= 0
    body = text[: end if end >= 0 else len(text)]
    lines = body.split("\n")
    m = re.match(r"TITLE: A Krabby Patty for ([A-Z][a-z]+)\s*$", lines[0])
    name = m.group(1) if m else None
    speakers = [re.match(r"([A-Z][A-Z. ]*[A-Z]):", l).group(1) for l in lines if re.match(r"([A-Z][A-Z. ]*[A-Z]):", l)]
    speakers = [s for s in speakers if s != "TITLE"]
    if name:
        r["cast"] = bool(speakers) and all(s in CAST or s == name.upper() for s in speakers)
        fors = re.findall(r" for ([A-Z][a-z]+)", body)
        r["name"] = bool(fors) and all(f == name for f in fors) and any(s == name.upper() for s in speakers)
    low = body.lower()
    said = re.findall(r"one krabby patty(?:, ([a-z ]+),)? for", low)
    if said:
        mods = {s or "plain" for s in said}
        first = [l for l in lines if name and l.startswith(name.upper() + ":")]
        if len(mods) == 1 and first:
            mod = mods.pop()
            line_mod = next((x for x in MODS if x in first[0].lower()), "plain")
            must, never = expected(mod)
            ok = line_mod == mod and (mod == "plain" or mod in MODS)
            ok = ok and all(any(w in low for w in group) for group in must)
            ok = ok and not any(any(w in low for w in group) for group in never)
            r["modifier"] = ok and r["end"]
    marks = ["bottom bun", "on the bun", "top bun", "slides the plate"]
    pos = [low.find(w) for w in marks]
    r["order"] = all(p >= 0 for p in pos) and pos == sorted(pos) and low.count("top bun") == 1
    r["coherent"] = all(r.values())
    return r


def sample(model_dir, wasm, n, temp, seed, max_chars):
    """Generates n scenes the way the page does (tools/session.py): subword
    healing, memo lines and line-start masks included."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from session import Session
    s = Session(model_dir, wasm)
    return [PROMPT + s.until(PROMPT, "\nTHE END", max_chars, temp, seed + i) for i in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", help="folder of scenes to score")
    ap.add_argument("--model")
    ap.add_argument("--wasm")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max-chars", type=int, default=3000)
    ap.add_argument("--show", type=int, default=1, help="print this many samples")
    args = ap.parse_args()
    if args.files:
        texts = [open(p).read() for p in sorted(glob.glob(os.path.join(args.files, "*.txt")))]
    else:
        texts = sample(args.model, args.wasm, args.samples, args.temp, args.seed, args.max_chars)
    results = [score(t) for t in texts]
    print(f"{len(texts)} scenes" + ("" if args.files else f", temperature {args.temp}"))
    for k in ("end", "cast", "name", "modifier", "order", "coherent"):
        print(f"  {k:9s} {100 * sum(r[k] for r in results) / len(results):5.1f}%")
    for t in texts[: args.show]:
        print("-" * 60)
        print(t)


if __name__ == "__main__":
    main()
