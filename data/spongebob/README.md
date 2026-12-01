# SpongeBob local test corpus

## What is in it

- `episodes/`: 14 original episode scripts (56,385 characters) featuring
  SpongeBob, Patrick, Squidward, Mr. Krabs, Sandy, Plankton, Karen, Gary,
  Mrs. Puff, Pearl and Larry. The plots and dialogue were written for this
  test. Nothing is transcribed from the show, and the theme song is not
  included.
- `spec.toml`: corpus spec for `tools/prepare.py`.
- `build/model/`: the fine-tuned model from the run below.
- `build/spongebob-finetune.url`: its link, rebuilt with the v0.0.3
  engine (253,830 characters).
- `gen_patty.py`, `check_patty.py`, `patty-ticket-spec.toml`: the Krabby
  Patty coherence test below.
- `build/patty-model/`, `build/spongebob-patty.url`: its best model and
  link, rebuilt with the v0.0.3 engine (253,307 characters).
- `patty-plain-spec.toml`: the plain scenes with memo lines, for the
  v0.0.3 architecture test below.

Script format, which the model learns:

```
TITLE: <title>

[<scene heading>]

SPEAKER: <line>
(<action>)

THE END
```

## Measured result

Same corpus, same settings (`--steps 1500 --lr 1e-3 --dropout 0.1`,
default shape, 448K parameters). Validation is 6,243 characters held out
from the episodes.

| Run | Best validation loss | At step | Bits per char (streaming) |
|---|---|---|---|
| From scratch | 1.5159 | 700 | 2.15 |
| Fine-tuned from `models/shakespeare` | 1.3688 | 300 | 1.94 |

The fine-tuned run is better and gets there sooner: starting from a model
that already knows English spelling is worth about 0.15 nats per character.
Both runs then overfit (validation loss rises while training loss keeps
falling), because 50K training characters is far less than 448K parameters
can soak up. The trainer keeps the best checkpoint, so that does not hurt
the exported model, but steps after 300 are wasted.

What a sample looks like: correct speaker names and scene brackets, the
right cast in the right places, English-shaped words, and no plot. The
longest stretch copied verbatim from the corpus in a 1,400-character
sample was 28 characters, so it is writing, not reciting.

## Reproduce

From the dense-llm root:

```
python3 tools/prepare.py data/spongebob/spec.toml --out corpora/spongebob
python3 tools/train.py --corpus corpora/spongebob --out data/spongebob/build/model --init models/shakespeare --steps 400 --eval-every 50 --lr 1e-3 --dropout 0.1
python3 tools/build.py --model data/spongebob/build/model --out data/spongebob/build/spongebob-finetune
python3 tools/verify.py --model data/spongebob/build/model --wasm data/spongebob/build/spongebob-finetune.wasm --corpus corpora/spongebob
```

In the page, type `TITLE: ` and pause to start a new episode.

## Coherence test: Krabby Patty scenes

A narrower test: 3,000 generated scenes (3.98 MB) in which SpongeBob makes
one Krabby Patty to order. Every line comes from original templates in
`gen_patty.py`. The plot never changes, so coherence can be scored: does the
sample keep the customer's name, obey the order's modifier (no pickles,
extra cheese, ...), stack the burger in order and reach THE END?
`check_patty.py` scores 200 samples per setting; the generated scenes
themselves score 100%.

| Run | Window | Corpus change | Name kept | Modifier obeyed | Fully coherent |
|---|---|---|---|---|---|
| 1 | 128 chars | none | 0.0% | 0.5% | 0.0% |
| 2 | 1,024 chars | none | 38.0% | 6.5% | 4.0% |
| 3 | 256 chars | ticket line restates the order every 3 steps | 33.5% | 25.0% | 11.0% |
| 4 | 256 chars | ticket lines + every customer has a unique first letter | 100.0% | 68.5% | 68.5% |

Run 1 is at temperature 0.8; runs 2 and 3 at 0.5; run 4 at 0.3 (0.5 gives
99.5% names and 58.5% coherent, 0.8 gives 38.5%). All are fine-tuned from
`models/shakespeare`.

What each step showed:

1. At 128 characters the order scrolls out of view long before the
   delivery, so the name and the modifier are simply guessed.
2. A longer window helps a little, but ALiBi penalizes distant attention
   and a small model leans on recent text anyway.
3. Restating the facts it needs within a few lines fixes distance; the
   remaining errors are copying errors (Flo becomes Fred, then Frank).
4. The model copies a name reliably by its first letter long before it
   learns whole names. With unique initials, names hold in every sample.
   The remaining failures are all the modifier.

The shipped `build/spongebob-patty.url` is run 4, set to temperature 0.3.
Type `TITLE: A Krabby Patty for ` and pause.

Reproduce run 4 (the scenes are not shipped; the generator is seeded and
rebuilds the same 3,000 files):

```
python3 data/spongebob/gen_patty.py --out data/spongebob/patty-ticket --count 3000 --ticket
python3 tools/prepare.py data/spongebob/patty-ticket-spec.toml --out corpora/spongebob-patty-ticket
python3 tools/train.py --corpus corpora/spongebob-patty-ticket --out data/spongebob/build/patty-model --init models/shakespeare --ctx 256 --batch 32 --steps 1400 --eval-every 200 --lr 1e-3
python3 tools/build.py --model data/spongebob/build/patty-model --out data/spongebob/build/spongebob-patty --temp 0.3
python3 data/spongebob/check_patty.py --model data/spongebob/build/patty-model --wasm data/spongebob/build/spongebob-patty.wasm --samples 200 --temp 0.3
```

Rules this suggests for corpora meant for a small model:

- Restate any fact the text depends on within about 200 characters of
  where it is used.
- Make recurring names distinct from their first letter.
- One plot shape per corpus learns far faster than varied plots.
- Score samples with a checker, not by eye.

## v0.0.3 architecture test

The question for v0.0.3: can the architecture do the work the corpus
tricks did? Run it on the plain scenes of run 1 (no ticket lines, names
sharing initials), with memo lines from the corpus builder instead of
ticket lines in the text, and score it the same way.

`check_patty.py` now generates through `tools/session.py`, so a score is
exactly what the page would write: subword healing, memo lines and
line-start masks included. Run 4's model, rebuilt with the v0.0.3 engine,
scores 70.0% coherent over 200 samples at temperature 0.3 (68.5% before;
the difference is sampling noise).

From the dense-llm root:

```
python3 data/spongebob/gen_patty.py --out data/spongebob/patty-plain --count 3000 --names shared
python3 tools/prepare.py data/spongebob/patty-plain-spec.toml --out corpora/spongebob-patty-plain
python3 tools/bpe.py train --corpus corpora/spongebob-patty-plain --vocab 1024
python3 tools/train.py --corpus corpora/spongebob-patty-plain --tokenizer corpora/spongebob-patty-plain/tokenizer.json --preset default --out data/spongebob/build/v3-attention --steps 3000 --eval-every 250 --lr 1e-3
python3 tools/train.py --corpus corpora/spongebob-patty-plain --tokenizer corpora/spongebob-patty-plain/tokenizer.json --preset default --mixer hybrid --out data/spongebob/build/v3-hybrid --steps 3000 --eval-every 250 --lr 1e-3
python3 tools/build.py --model data/spongebob/build/v3-attention --out data/spongebob/build/v3-attention --temp 0.3
python3 tools/build.py --model data/spongebob/build/v3-hybrid --out data/spongebob/build/v3-hybrid --temp 0.3
python3 data/spongebob/check_patty.py --model data/spongebob/build/v3-attention --wasm data/spongebob/build/v3-attention.wasm --samples 200 --temp 0.3
python3 data/spongebob/check_patty.py --model data/spongebob/build/v3-hybrid --wasm data/spongebob/build/v3-hybrid.wasm --samples 200 --temp 0.3
```

The plain scenes give a tokenizer of 812 tokens (the templates run out of
repeated pairs before 1,024) at 3.8 characters per token, so a 256-token
window holds about 980 characters, nearly a whole scene. Compare against
run 1 (0.0%) and run 4 (70.0%). Add `--mixer recurrent` for the pure
recurrent model, and `--preset large` for the 1 MB size.

## Getting closer to a real episode

The bottleneck is the corpus, not the engine:

1. More text in this format. Coherence at this model size needs
   megabytes, not 56 KB.
2. A better base than Shakespeare. Pretraining on TinyStories first (simple
   narrative English, close to a cartoon script) and then fine-tuning on
   the episodes should do much better than starting from plays.
