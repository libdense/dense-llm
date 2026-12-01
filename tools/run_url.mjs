// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
//
// dense-lm link runner.
//
// Opens a dense-lm data: URL the way the page itself does (atob, then
// DecompressionStream, then WebAssembly.instantiate) and prints a fixed-seed
// sample from the raw sampler with its SHA-256. The digest must match the
// one tools/verify.py prints for the same model, since the engine is
// deterministic across WebAssembly runtimes.
//
// Usage: node tools/run_url.mjs dist/shakespeare.url

import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";

const url = readFileSync(process.argv[2], "utf8").trim();
const page = decodeURIComponent(url.slice(url.indexOf(",") + 1));
const b64 = page.match(/atob\("([^"]+)"\)/)[1];
const chars = JSON.parse(page.match(/let C=("(?:[^"\\]|\\.)*")/)[1]);

const bytes = await new Response(
  new Response(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))).body.pipeThrough(
    new DecompressionStream("deflate-raw")
  )
).arrayBuffer();
const e = (await WebAssembly.instantiate(bytes)).instance.exports;

// Token strings: the characters, then one string per merge.
const mem = new Uint8Array(e.m.buffer);
const strings = [...chars];
for (let i = 0; i < e.kn.value; i++) {
  const o = e.kt.value + 4 * i;
  strings.push(strings[mem[o] | (mem[o + 1] << 8)] + strings[mem[o + 2] | (mem[o + 3] << 8)]);
}

e.p.value = 0;
e.z.value = 12345;
const toks = new Uint16Array(400);
let tok = Math.max(0, chars.indexOf("\n"));
const t0 = performance.now();
for (let i = 0; i < 400; i++) toks[i] = tok = e.s(tok, 0.8);
const ms = performance.now() - t0;
const text = Array.from(toks, (t) => strings[t]).join("");

console.log(`url chars ${url.length}, module bytes ${bytes.byteLength}, vocab ${strings.length}`);
console.log(`sha256 ${createHash("sha256").update(new Uint8Array(toks.buffer)).digest("hex")}`);
console.log(`${(400000 / ms).toFixed(0)} tokens per second, ${((text.length * 1000) / ms).toFixed(0)} chars per second`);
console.log(text);
