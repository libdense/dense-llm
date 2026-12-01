# Changelog

## 0.0.3 - 2026-11-30

- Subword tokenizer (`tools/bpe.py`); merges ship in the link and the page tokenizes typed text itself.
- Presets `tiny`, `default` and `large` (about 33 KB, 211 KB and 921 KB of weights).
- Shared layers: the stored blocks run `--loops` times, for depth without bytes.
- Attention heads with no distance penalty (`--global-heads`).
- Recurrent blocks: selective diagonal recurrence with a causal convolution, trained as a parallel scan; `--mixer` chooses attention, recurrent or a mix per stored layer.
- Memo lines (`memo_every`, `memo_chars`): each document's setup restated periodically, by the corpus builder in training and by the page while it writes.
- Page completes a half-typed word through the tokenizer, samples only line-starting tokens after a newline, and never samples memo marks.
- `tools/session.py`: the page's generation logic in Python; the checks confirm both write the same text.
- Validation reported in bits per character for every tokenizer.
- More accurate `exp` in the engine; sampler takes a mask.
- Shipped Shakespeare links rebuilt with the new engine.

## 0.0.2 - 2026-11-30

- Corpus builder (`tools/prepare.py`): TOML spec of sources, named and counted character maps, content-hashed train/validation split, per-source weighting.
- Corpus builder stops on unexpected characters, binary or non-UTF-8 files, empty matches and unknown spec keys.
- Example corpus with notes, code and chat sources, and a TinyShakespeare spec.
- Trainer reads prepared corpora and trains on a CUDA GPU when available.
- Vocabulary covers the whole charset by default, so any typed ASCII character is read as itself.
- Page reads characters outside the vocabulary as the corpus fallback character.
- Verifier checks the engine after its ring buffer wraps, against a banded-attention reference.
- Corpus builder tests, `tools/check.sh` and a CI workflow.
- Shipped models and links renamed to `shakespeare` and `shakespeare-tiny`.
- Apache License 2.0.

## 0.0.1 - 2026-11-30

- First version.
- Character-level GPT trainer with 4-bit quantization-aware training.
- Hand-written WebAssembly SIMD inference engine with no imports.
- Builder that packs page, engine and weights into one data: URL.
- Shakespeare link: 448,608 parameters, validation loss 1.56.
- Tiny Shakespeare link: 102,464 parameters, validation loss 1.76.
