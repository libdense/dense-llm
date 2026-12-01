# Work log

## Monday

Trained the small model for 3,000 steps. Validation loss 1.76. The samples
read like English at a distance and fall apart up close: real words, wrong
order, invented names that sound right.

Built the link. 59,055 characters. Pasting it into the address bar works;
clicking it from a page does not, because browsers block data: links that
a page opens.

## Tuesday

Wrote the verifier. The first version compared the engine with the trainer
on 128-character blocks and passed. The second version also ran the engine
without resets and failed after position 128. The engine was right and the
reference was wrong: after the ring wraps, the reference has to use a band
mask, not a fresh block.

Lesson: when a check fails, find out which side is wrong before fixing
either one.

## Wednesday

Moved the corpus to a spec file. Every character replacement is now named
and counted, and an unexpected character stops the build with its file,
line and column.

The first run on real notes stopped on curly quotes and long dashes. Added
the typographic map to the spec rather than to the code.

## Thursday

Tried weighting the chat source twice as heavily as the notes. The model
picked up the question and answer layout within a few hundred steps.

## Friday

Rebuilt both links from the stored models and compared them byte for byte
with the shipped ones. They matched.
