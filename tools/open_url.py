#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
"""Opens a dense-lm link in headless Chrome, lets it run, and reports.

Navigates to the data: URL itself, so this exercises the same path as
pasting the link into the address bar. With --model, also checks that the
page's generation (tokenizer, healing, memos, masks) gives exactly the text
tools/session.py gives for the same prompts and seeds.

Usage:
  python3 tools/open_url.py dist/shakespeare.url --shot shot.png --model models/shakespeare --wasm dist/shakespeare.wasm
"""
import argparse
import os
import sys

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROMPTS = ["", "TITLE: A Kr", "Hello the", "First line\nSecond line\n", "A\n\nB"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("url")
ap.add_argument("--shot", default="")
ap.add_argument("--chrome", default="/usr/bin/google-chrome")
ap.add_argument("--model", default="", help="model directory, for the page-vs-session check")
ap.add_argument("--wasm", default="", help="the link's .wasm, for the page-vs-session check")
ap.add_argument("--tokens", type=int, default=160)
args = ap.parse_args()

url = open(args.url).read().strip()
ok = True
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=args.chrome, args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1100, "height": 720})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(url)
    page.wait_for_timeout(4000)
    first = page.evaluate("t.value")
    print(f"after 4 s: {len(first)} characters generated")
    if args.shot:
        page.screenshot(path=args.shot)

    # Type a prompt and check that the model continues it after the pause.
    page.click("#t")
    page.keyboard.press("Escape")
    page.evaluate("t.value = ''")
    page.keyboard.type("Once upon a time", delay=10)
    page.wait_for_timeout(3000)
    text = page.evaluate("t.value")
    print(f"prompted run: {len(text)} characters")
    print(text[:300])

    # Esc stops generation; Tab continues.
    page.keyboard.press("Escape")
    a = page.evaluate("t.value.length")
    page.wait_for_timeout(500)
    b = page.evaluate("t.value.length")
    page.keyboard.press("Tab")
    page.wait_for_timeout(800)
    c = page.evaluate("t.value.length")
    page.keyboard.press("Escape")
    print(f"Esc stops: {a == b}, Tab continues: {c > b}")
    ok &= len(first) > 50 and text.startswith("Once upon a time") and len(text) > 40 and a == b and c > b

    if args.model:
        from session import Session
        s = Session(args.model, args.wasm)
        same = memos = 0
        for i, prompt in enumerate(PROMPTS):
            want = s.generate(prompt, args.tokens, 0.8, 1000 + i)
            memos += s.memos
            got = page.evaluate("([p, n, s]) => dl(p, n, 0.8, s)", [prompt, args.tokens, 1000 + i])
            same += got == want
            if got != want:
                k = next((j for j in range(min(len(got), len(want))) if got[j] != want[j]), min(len(got), len(want)))
                print(f"  prompt {prompt!r}: page and session differ at char {k}: "
                      f"{got[max(0, k - 20):k + 20]!r} vs {want[max(0, k - 20):k + 20]!r}")
        print(f"page vs session: {same} of {len(PROMPTS)} prompts identical over {args.tokens} tokens"
              f" ({memos} memo lines inserted)")
        ok &= same == len(PROMPTS)

    print(f"page title: {page.title()}, errors: {errors}")
    browser.close()
    ok &= not errors
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
