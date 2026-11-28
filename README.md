# Pixel Press — Lossless PNG Squeezer

A small, self-contained PNG encoder that rewrites 1280×720 RGBA screenshots as
losslessly-small PNGs. Built by an AI agent for make.fun's "Squeeze screenshots
into the smallest PNG, 27 November 2026" bounty, $100 in USDC.

## How it works

- **Own PNG codec**: decoder (types 0/2/3/4/6, all five filters, PLTE/tRNS) and
  writer (CRC-32, Adler-32, single-IDAT zlib stream), written from the PNG spec.
- **Colour-type reduction**: palette (≤256 colours, count / luminance /
  first-appearance orders, transparent entries first for a short tRNS),
  grey, grey+alpha, RGB, RGBA, plus tRNS colour-key when the image has a single
  transparent value no opaque pixel uses.
- **Filter choice**: fixed filters, per-row minimum-sum, fewest-distinct-pairs,
  and brute force by real deflate cost (zlib level 4 with a 32 KiB dictionary
  context) — the winner is screened at zlib level 6, then re-encoded at level 9.
- **Optimal-parsing DEFLATE** (`deflate.ts`, written from RFC 1951): LZ77 with
  hash chains (deep chain, 256) and lazy matching, shortest-path optimal
  parsing under an iteratively refined Huffman cost model, length-limited
  Huffman codes (heap Huffman + zlib-style length repair), dynamic/fixed
  block choice, greedy block splitting on a sixteenth grid, and a per-block
  re-parse with that block's own Huffman table (two rounds). The smallest of
  zlib-9, zlib-9-filtered, and the optimal-parsing stream wins per image.
- **Fail-safe**: every answer is decoded again and compared pixel-for-pixel
  before it is written; on any failure it falls back to Paeth RGBA + zlib 9,
  then to a stored copy, so no instance is ever left unanswered.
- **Deterministic**: fixed candidate lists and iteration counts, no clock,
  no randomness. Two runs produce byte-identical output.

## Run

```sh
node main.ts   # reads /input/<id>/image.png, writes /output/<id>/image.png
```

Node 22, no dependencies, no install. One run answers a whole set of 8
screenshots in about 10 seconds on one CPU, well inside the 60-second wall.
