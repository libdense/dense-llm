# Ring buffer for the attention cache

The engine never recomputes old positions. Each layer keeps the keys and
values of the last 128 tokens in a ring of 128 slots, and the slot for a
token is its position modulo 128.

## Why it works

ALiBi only needs the distance between two positions, never the absolute
position. A key written at position 300 and read at position 310 has
distance 10 no matter which slot it sits in, so the ring can overwrite the
oldest slot without shifting anything.

The distance is computed with one mask:

    distance = (p - slot) & 127

where p is the current position. For a full ring that gives every distance
from 0 to 127 exactly once.

## What changes after the ring wraps

Before the first wrap, the engine computes exactly what a model trained on
128-character blocks computes. After it, every layer attends to the last
128 positions of its own input. The deeper layers then carry a little
information from further back, the same way a sliding-window transformer
does. The verifier checks this against a reference that uses a band mask
of width 128, not against a plain block.

## Cost

Memory per layer is 128 * 3 * d floats. At d = 96 and four layers that is
589,824 bytes, which is most of the 2.6 MB the page uses while running.

## Open questions

- Is a 256-slot ring worth the extra memory for code, where a function can
  run longer than 128 characters?
- Should the ring be cleared when the user deletes text, or only when the
  prompt is replaced?
