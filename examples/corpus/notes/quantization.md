# Weight quantization notes

Every weight matrix is stored as one float scale and a grid of small
integers. The trainer rounds the weights on every forward pass and lets the
gradient pass straight through the rounding, so the model learns weights
that survive it.

## Step size

The step is a multiple of the mean absolute weight:

| values      | step / mean(abs(w)) |
|-------------|---------------------|
| -1 .. 1     | 1.00                |
| -3 .. 3     | 0.96                |
| -7 .. 7     | 0.54                |

A larger step clips fewer weights but rounds the small ones harder. These
values put the clip point a little past the bulk of a bell-shaped
distribution.

## Packing

Two weights share one byte, low nibble first. The engine unpacks a nibble
by shifting it to the top of a 32-bit word and shifting it back down with
sign extension:

    low  = (b << 28) >> 28
    high = b >> 4

with b loaded as a signed byte, so the high nibble keeps its sign too.

## Entropy

The values are not uniform. Most weights sit near zero, so the 15 values
of a 4-bit grid carry about 3.3 bits each. Deflate's Huffman stage gets
close to that without any help, which is why there is no custom coder.

## Things that did not help

- Three values per weight: more parameters for the same bytes, but a worse
  loss at this size.
- Storing the embedding at higher precision than the rest: the loss moved
  by less than the run-to-run noise.
