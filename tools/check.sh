#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
#
# Runs every check that CI runs:
#   1. unit tests (corpus builder, tokenizer, model)
#   2. three tiny models trained for a few steps, each built and verified
#      against PyTorch, with the raw sample digest compared in Node:
#        chars      character tokens, attention, the v0.0.2 setup
#        hybrid     subword tokens, memo lines, recurrent + attention,
#                   shared layers, one head with no distance penalty,
#                   a 32-token window so the rings wrap
#        recurrent  subword tokens, recurrent blocks only
#   3. the page against tools/session.py in headless Chrome, when Chrome
#      and playwright are installed
#   4. the shipped links rebuild byte for byte from the shipped models
#
# Usage: sh tools/check.sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "== tests"
python3 -m unittest discover -s tests

echo "== corpora"
python3 tools/prepare.py examples/corpus/spec.toml --out "$tmp/ex" > /dev/null
python3 tools/prepare.py examples/corpus/spec-memo.toml --out "$tmp/exm" > /dev/null
python3 tools/bpe.py train --corpus "$tmp/exm" --vocab 256 > /dev/null

smoke() {
    name=$1; corpus=$2; shift 2
    echo "== $name"
    python3 tools/train.py --corpus "$corpus" --out "$tmp/$name" --steps 60 --eval-every 60 --device cpu "$@" \
        > "$tmp/$name.train" || { cat "$tmp/$name.train"; exit 1; }
    python3 tools/build.py --model "$tmp/$name" --out "$tmp/$name" --fast > /dev/null
    python3 tools/verify.py --model "$tmp/$name" --wasm "$tmp/$name.wasm" --corpus "$corpus" > "$tmp/$name.verify" \
        || { cat "$tmp/$name.verify"; exit 1; }
    grep -E '^[1-4]\.|^   ' "$tmp/$name.verify"
    node tools/run_url.mjs "$tmp/$name.url" > "$tmp/$name.node"
    a=$(sed -n 's/.*sha256 \([0-9a-f]*\).*/\1/p' "$tmp/$name.verify" | head -n 1)
    b=$(sed -n 's/^sha256 \([0-9a-f]*\)$/\1/p' "$tmp/$name.node" | head -n 1)
    if [ -z "$a" ] || [ "$a" != "$b" ]; then
        echo "sample digests differ: wasmtime $a, node $b"
        exit 1
    fi
    echo "   sample digest matches in wasmtime and node"
    if [ -x /usr/bin/google-chrome ] && python3 -c "import playwright" 2>/dev/null; then
        python3 tools/open_url.py "$tmp/$name.url" --model "$tmp/$name" --wasm "$tmp/$name.wasm" --tokens 500 \
            > "$tmp/$name.page" || { cat "$tmp/$name.page"; exit 1; }
        grep -E 'page vs session' "$tmp/$name.page" | sed 's/^/   /'
    else
        echo "   skipped page check: needs /usr/bin/google-chrome and playwright"
    fi
}

smoke chars "$tmp/ex" --layers 1 --d 32 --ctx 64
smoke hybrid "$tmp/exm" --tokenizer "$tmp/exm/tokenizer.json" --layers 2 --loops 2 --mixer ra --d 32 \
    --global-heads 1 --ctx 32 --lr 3e-3
smoke recurrent "$tmp/exm" --tokenizer "$tmp/exm/tokenizer.json" --preset tiny --mixer recurrent --d 32 \
    --loops 2 --ctx 64 --lr 3e-3

echo "== shipped links rebuild byte for byte"
for m in shakespeare shakespeare-tiny; do
    python3 tools/build.py --model "models/$m" --out "$tmp/$m" > /dev/null
    cmp "$tmp/$m.url" "dist/$m.url"
    cmp "$tmp/$m.wasm" "dist/$m.wasm"
    echo "$m: ok"
done

echo "PASS"
