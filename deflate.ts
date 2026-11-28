// deflate.ts — a small optimal-parsing DEFLATE encoder (RFC 1951), written from
// the specification. Pipeline: LZ77 with hash chains and lazy matching, then
// shortest-path optimal parsing under an iteratively refined Huffman cost model,
// length-limited Huffman codes (heap Huffman + zlib-style length repair),
// dynamic/fixed block choice, and greedy block splitting. Output is one raw
// caller wraps it in a zlib header + Adler-32. Deterministic: every search bound
// and iteration count is fixed, no clock, no randomness.

// ------------------------------------------------------------ DEFLATE tables
const MAX_MATCH = 258;
const MIN_MATCH = 3;
const WINDOW = 32768;
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;

/** Length symbol (257..285) base lengths and extra bits, per RFC 1951. */
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
/** Distance symbol (0..29) base distances and extra bits, per RFC 1951. */
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/** Length symbol for a match length 3..258 (index = length - 3). Uint16: the
 *  symbols are 257..285, which do not fit in a byte. */
const LEN_SYM = new Uint16Array(MAX_MATCH + 1);
const LEN_SYM_EXTRA = new Uint8Array(MAX_MATCH + 1);
for (let s = 0; s < 29; s++) {
  const base = LEN_BASE[s];
  const top = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = base; l <= top; l++) {
    LEN_SYM[l] = 257 + s;
    LEN_SYM_EXTRA[l] = LEN_EXTRA[s];
  }
}
/** Distance symbol for a distance 1..32768 (index = distance). */
const DIST_SYM = new Uint8Array(WINDOW + 1);
const DIST_SYM_EXTRA = new Uint8Array(WINDOW + 1);
for (let s = 0; s < 30; s++) {
  const base = DIST_BASE[s];
  const top = s === 29 ? WINDOW : DIST_BASE[s + 1] - 1;
  for (let d = base; d <= top; d++) {
    DIST_SYM[d] = s;
    DIST_SYM_EXTRA[d] = DIST_EXTRA[s];
  }
}

/** Extra-bits value of a match length (length - base of its symbol). */
function lenExtraBits(len: number): number {
  return len - LEN_BASE[LEN_SYM[len] - 257];
}
/** Extra-bits value of a distance (distance - base of its symbol). */
function distExtraBits(dist: number): number {
  return dist - DIST_BASE[DIST_SYM[dist]];
}

// ------------------------------------------------------------ bit writer
class BitWriter {
  buf: Uint8Array;
  pos = 0;
  bitbuf = 0;
  bitcnt = 0;
  constructor(capacity: number) {
    this.buf = new Uint8Array(capacity);
  }
  write(code: number, len: number): void {
    this.bitbuf |= code << this.bitcnt;
    this.bitcnt += len;
    while (this.bitcnt >= 8) {
      this.buf[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf >>>= 8;
      this.bitcnt -= 8;
    }
  }
  /** Flush to a byte boundary; returns the bytes written. */
  finish(): Uint8Array {
    if (this.bitcnt > 0) {
      this.buf[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf = 0;
      this.bitcnt = 0;
    }
    return this.buf.subarray(0, this.pos);
  }
}

// ------------------------------------------------------------ Huffman codes
/** Reverse the low `len` bits of `code` (DEFLATE writes Huffman codes MSB-first). */
function reverseBits(code: number, len: number): number {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | (code & 1);
    code >>>= 1;
  }
  return r;
}

/** Binary-heap helpers (min-heap ordered by `cmp`). Node ids compare by id on ties. */
function heapPush(heap: number[], id: number, cmp: (a: number, b: number) => number): void {
  heap.push(id);
  let i = heap.length - 1;
  while (i > 0) {
    const p = (i - 1) >> 1;
    if (cmp(heap[i], heap[p]) < 0) {
      const t = heap[i];
      heap[i] = heap[p];
      heap[p] = t;
      i = p;
    } else break;
  }
}
function heapSiftDown(heap: number[], i: number, cmp: (a: number, b: number) => number): void {
  const n = heap.length;
  for (;;) {
    const l = 2 * i + 1;
    const r = l + 1;
    let smallest = i;
    if (l < n && cmp(heap[l], heap[smallest]) < 0) smallest = l;
    if (r < n && cmp(heap[r], heap[smallest]) < 0) smallest = r;
    if (smallest === i) break;
    const t = heap[i];
    heap[i] = heap[smallest];
    heap[smallest] = t;
    i = smallest;
  }
}
function heapPop(heap: number[], cmp: (a: number, b: number) => number): number {
  const top = heap[0];
  const last = heap.pop()!;
  if (heap.length > 0) {
    heap[0] = last;
    heapSiftDown(heap, 0, cmp);
  }
  return top;
}

/** A flat code (every used symbol the same length) — always a valid prefix code. */
function flatLengths(freq: Uint32Array | number[], maxLen: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  let used = 0;
  for (let s = 0; s < n; s++) if (freq[s] > 0) used++;
  if (used === 0) return lengths;
  const len = Math.min(Math.max(1, Math.ceil(Math.log2(Math.max(used, 2)))), maxLen);
  for (let s = 0; s < n; s++) if (freq[s] > 0) lengths[s] = len;
  return lengths;
}

/**
 * Length-limited Huffman code lengths. Builds the optimal unlimited Huffman
 * code with a binary heap, then, if any length exceeds `maxLen`, repairs it
 * the way zlib's gen_bitlen does: repeatedly move one leaf down from the
 * longest available length below the limit (creating two slots) and drop one
 * overflowing leaf, then reassign lengths by frequency (rarest get longest).
 * A final Kraft check falls back to a flat code if anything is off.
 * Deterministic: heap and sort ties break by symbol/node id.
 */
export function huffmanLengthsLimited(freq: Uint32Array | number[], maxLen: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms: number[] = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) syms.push(s);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  // ---- optimal unlimited Huffman code (binary heap of tree nodes) ----
  // Node ids 0..n-1 are leaves (symbol id); n.. are internal nodes.
  const weight = new Float64Array(2 * n);
  const left = new Int32Array(2 * n).fill(-1);
  const right = new Int32Array(2 * n).fill(-1);
  for (const s of syms) weight[s] = freq[s];
  const cmp = (a: number, b: number) => weight[a] - weight[b] || a - b;
  const heap: number[] = [];
  for (const s of syms) heapPush(heap, s, cmp);
  let nextId = n;
  while (heap.length > 1) {
    const a = heapPop(heap, cmp);
    const b = heapPop(heap, cmp);
    const id = nextId++;
    weight[id] = weight[a] + weight[b];
    left[id] = a;
    right[id] = b;
    heapPush(heap, id, cmp);
  }
  const root = heap[0];
  const stack: [number, number][] = [[root, 0]];
  while (stack.length > 0) {
    const [id, depth] = stack.pop()!;
    if (id < n) lengths[id] = depth;
    else {
      stack.push([left[id], depth + 1]);
      stack.push([right[id], depth + 1]);
    }
  }
  // ---- limit the length ----
  let max = 0;
  for (const s of syms) if (lengths[s] > max) max = lengths[s];
  if (max <= maxLen) return lengths;
  const blCount = new Uint32Array(max + 2);
  for (const s of syms) blCount[lengths[s]]++;
  let overflow = 0;
  for (let l = maxLen + 1; l <= max; l++) overflow += blCount[l];
  while (overflow > 0) {
    let bits = maxLen - 1;
    while (bits > 0 && blCount[bits] === 0) bits--;
    if (bits === 0) return flatLengths(freq, maxLen);
    blCount[bits]--; // move one leaf down the tree
    blCount[bits + 1] += 2; // it gains a brother at bits+1
    blCount[maxLen]--; // one overflowing leaf moves up
    overflow -= 2;
  }
  // Reassign lengths by frequency: the rarest symbols get the longest codes.
  const order = [...syms].sort((a, b) => freq[a] - freq[b] || a - b);
  const repaired = new Uint8Array(n);
  let idx = 0;
  for (let l = maxLen; l >= 1; l--) {
    for (let k = 0; k < blCount[l] && idx < order.length; k++) repaired[order[idx++]] = l;
  }
  if (idx < order.length) return flatLengths(freq, maxLen);
  let kraft = 0;
  for (const s of syms) kraft += 2 ** -repaired[s];
  if (kraft > 1 + 1e-9) return flatLengths(freq, maxLen);
  return repaired;
}

/** Canonical Huffman codes from lengths: {codes, lengths}. */
function canonicalCodes(lengths: Uint8Array): { codes: Uint16Array; lengths: Uint8Array } {
  const n = lengths.length;
  const maxLen = Math.max(0, ...lengths);
  const blCount = new Uint16Array(maxLen + 1);
  for (let s = 0; s < n; s++) if (lengths[s] > 0) blCount[lengths[s]]++;
  const nextCode = new Uint16Array(maxLen + 1);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) {
    code = (code + blCount[b - 1]) << 1;
    nextCode[b] = code;
  }
  const codes = new Uint16Array(n);
  for (let s = 0; s < n; s++) {
    const len = lengths[s];
    if (len > 0) codes[s] = reverseBits(nextCode[len]++, len);
  }
  return { codes, lengths };
}

/** Fixed Huffman lengths (RFC 1951 section 3.2.6). */
function fixedLengths(): { litLen: Uint8Array; distLen: Uint8Array } {
  const litLen = new Uint8Array(288);
  for (let s = 0; s < 144; s++) litLen[s] = 8;
  for (let s = 144; s < 256; s++) litLen[s] = 9;
  for (let s = 256; s < 280; s++) litLen[s] = 7;
  for (let s = 280; s < 288; s++) litLen[s] = 8;
  const distLen = new Uint8Array(30).fill(5);
  return { litLen, distLen };
}

// ------------------------------------------------------------ LZ77 matcher
function hash3(d: Uint8Array, i: number): number {
  return (((d[i] << 16) ^ (d[i + 1] << 8) ^ d[i + 2]) * 2654435761) >>> (32 - HASH_BITS);
}

interface Match {
  len: number;
  dist: number;
}

class Matcher {
  data: Uint8Array;
  n: number;
  head: Int32Array;
  prev: Int32Array;
  constructor(data: Uint8Array) {
    this.data = data;
    this.n = data.length;
    this.head = new Int32Array(HASH_SIZE).fill(-1);
    this.prev = new Int32Array(this.n);
    // Positions are inserted lazily as the scan advances (see computeMatches),
    // so every chain holds only positions strictly before the search point.
    // (Pre-inserting all positions once made the skip-down to a position
    // below `i` walk the whole chain on every call — quadratic on periodic
    // text — and is removed.)
  }
  insert(i: number): void {
    const h = hash3(this.data, i);
    this.prev[i] = this.head[h];
    this.head[h] = i;
  }
  /**
   * The longest match at position `i` (length 0..258, distance 1..32768),
   * walking at most `maxChain` chain links and stopping early once a match of
   * at least `niceLength` is found. Only positions strictly before `i` count.
   */
  longest(i: number, maxChain: number, niceLength: number): Match {
    const d = this.data;
    const n = this.n;
    if (i + MIN_MATCH > n) return { len: 0, dist: 0 };
    const maxLen = Math.min(MAX_MATCH, n - i);
    const maxDist = Math.min(WINDOW, i);
    let bestLen = 0;
    let bestDist = 0;
    // Chains hold only positions strictly before `i` (lazy insertion), so the
    // first candidate is the most recent earlier position with this hash.
    let cand = this.head[hash3(d, i)];
    let chain = 0;
    while (cand >= 0 && chain < maxChain) {
      chain++;
      const dist = i - cand;
      if (dist > maxDist) break;
      // A match cannot beat the current best unless its first bytes match
      // past the best length: check the byte at bestLen first (cheap reject).
      if (bestLen > 0 && (cand + bestLen >= n || d[cand + bestLen] !== d[i + bestLen])) {
        cand = this.prev[cand];
        continue;
      }
      let len = 0;
      while (len < maxLen && d[cand + len] === d[i + len]) len++;
      if (len > bestLen) {
        bestLen = len;
        bestDist = dist;
        if (len >= niceLength) break;
      }
      cand = this.prev[cand];
    }
    return { len: bestLen, dist: bestDist };
  }
}

// ------------------------------------------------------------ LZ77 sequence
/** One LZ77 token: a literal byte, or a (length, distance) match. */
interface Token {
  lit: number; // literal byte, or -1 for a match
  len: number; // match length (0 for a literal)
  dist: number; // match distance (0 for a literal)
}

/** Lazy matching: at each position take the longer of this position's match and the next position's match. */
function lazyParse(m: Matcher, maxChain: number, niceLength: number): Token[] {
  const d = m.data;
  const n = m.n;
  const tokens: Token[] = [];
  let i = 0;
  let cur: Match = { len: 0, dist: 0 };
  while (i < n) {
    if (i + MIN_MATCH <= n) {
      cur = m.longest(i, maxChain, niceLength);
      if (cur.len >= MIN_MATCH && i + 1 + MIN_MATCH <= n) {
        const next = m.longest(i + 1, maxChain, niceLength);
        if (next.len > cur.len) {
          tokens.push({ lit: d[i], len: 0, dist: 0 });
          i++;
          cur = next;
          continue;
        }
      }
      if (cur.len >= MIN_MATCH) {
        tokens.push({ lit: -1, len: cur.len, dist: cur.dist });
        i += cur.len;
        continue;
      }
    }
    tokens.push({ lit: d[i], len: 0, dist: 0 });
    i++;
  }
  return tokens;
}

/** Symbol frequencies of a token sequence (literal/length and distance). */
function frequencies(tokens: Token[]): { litFreq: Uint32Array; distFreq: Uint32Array } {
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(30);
  for (const t of tokens) {
    if (t.lit >= 0) litFreq[t.lit]++;
    else {
      litFreq[LEN_SYM[t.len]]++;
      distFreq[DIST_SYM[t.dist]]++;
    }
  }
  litFreq[256]++; // end-of-block
  return { litFreq, distFreq };
}

/** Bit cost of a token sequence under the given Huffman lengths (data only, no header). */
function sequenceBits(tokens: Token[], litLen: Uint8Array, distLen: Uint8Array): number {
  let bits = 0;
  for (const t of tokens) {
    if (t.lit >= 0) bits += litLen[t.lit];
    else {
      const ls = LEN_SYM[t.len];
      bits += litLen[ls] + LEN_EXTRA[ls - 257] + distLen[DIST_SYM[t.dist]] + DIST_EXTRA[DIST_SYM[t.dist]];
    }
  }
  bits += litLen[256];
  return bits;
}

// ------------------------------------------------------------ match cache
/**
 * The longest match at every position, computed once and reused by the lazy
 * parse and every optimal-parsing iteration (the matches depend only on the
 * data, not on the cost model). `lens[i]` is 0 when no match of length >= 3
 * exists at `i`; `dists[i]` is its distance.
 */
function computeMatches(m: Matcher, maxChain: number, niceLength: number): { lens: Uint16Array; dists: Uint16Array } {
  const n = m.n;
  const lens = new Uint16Array(n);
  const dists = new Uint16Array(n);
  // Forward scan: search position `i` against chains of earlier positions,
  // then insert `i` so later positions can match against it.
  for (let i = 0; i + MIN_MATCH <= n; i++) {
    const mt = m.longest(i, maxChain, niceLength);
    if (mt.len >= MIN_MATCH) {
      lens[i] = mt.len;
      dists[i] = mt.dist;
    }
    m.insert(i);
  }
  return { lens, dists };
}

/** Lazy matching from the precomputed match cache. */
function lazyParseFromMatches(d: Uint8Array, lens: Uint16Array, dists: Uint16Array): Token[] {
  const n = d.length;
  const tokens: Token[] = [];
  let i = 0;
  while (i < n) {
    const len = lens[i];
    if (len >= MIN_MATCH) {
      const nextLen = i + 1 < n ? lens[i + 1] : 0;
      if (nextLen > len) {
        tokens.push({ lit: d[i], len: 0, dist: 0 });
        i++;
        continue;
      }
      tokens.push({ lit: -1, len, dist: dists[i] });
      i += len;
      continue;
    }
    tokens.push({ lit: d[i], len: 0, dist: 0 });
    i++;
  }
  return tokens;
}

/**
 * Shortest-path optimal parsing under the given Huffman lengths. Costs are
 * fixed-point 1/16 bit. At each position it considers the literal and every
 * match length up to the cached longest match (scanning at most `maxLenScan`
 * lengths, plus the full longest match as one extra candidate so flat runs
 * stay cheap). Deterministic: fixed scan bounds, ties keep the first best.
 * `lo`/`hi` restrict the parse to the byte range [lo, hi) — used to re-parse
 * a single DEFLATE block with that block's own Huffman table (the match cache
 * is global, so a match may still reference bytes before `lo`).
 */
function optimalParseFromMatches(
  d: Uint8Array, lens: Uint16Array, dists: Uint16Array,
  litLen: Uint8Array, distLen: Uint8Array, maxLenScan: number,
  lo = 0, hi = d.length,
): Token[] {
  const n = d.length;
  const SCALE = 16;
  const INF = 1 << 28;
  const lenCost = new Int32Array(MAX_MATCH + 1);
  for (let l = MIN_MATCH; l <= MAX_MATCH; l++) {
    const s = LEN_SYM[l];
    lenCost[l] = litLen[s] * SCALE + LEN_EXTRA[s - 257] * SCALE;
  }
  const distCost = new Int32Array(WINDOW + 1);
  for (let dd = 1; dd <= WINDOW; dd++) {
    const s = DIST_SYM[dd];
    distCost[dd] = distLen[s] * SCALE + DIST_EXTRA[s] * SCALE;
  }
  const litCost = new Int32Array(256);
  for (let b = 0; b < 256; b++) litCost[b] = litLen[b] * SCALE;
  const cost = new Int32Array(n + 1);
  cost.fill(INF);
  cost[lo] = 0;
  const prevPos = new Int32Array(n + 1);
  const prevLen = new Int16Array(n + 1);
  const prevDist = new Int32Array(n + 1);
  for (let i = lo; i < hi; i++) {
    const ci = cost[i];
    if (ci >= INF) continue;
    const lc = ci + litCost[d[i]];
    if (lc < cost[i + 1]) {
      cost[i + 1] = lc;
      prevPos[i + 1] = i;
      prevLen[i + 1] = 0;
    }
    const longest = lens[i];
    if (longest >= MIN_MATCH) {
      const dc = distCost[dists[i]];
      const scan = Math.min(longest, maxLenScan, hi - i);
      for (let L = MIN_MATCH; L <= scan; L++) {
        const c = ci + lenCost[L] + dc;
        if (c < cost[i + L]) {
          cost[i + L] = c;
          prevPos[i + L] = i;
          prevLen[i + L] = L;
          prevDist[i + L] = dists[i];
        }
      }
      if (longest > scan && longest <= hi - i) {
        const L = longest;
        const c = ci + lenCost[L] + dc;
        if (c < cost[i + L]) {
          cost[i + L] = c;
          prevPos[i + L] = i;
          prevLen[i + L] = L;
          prevDist[i + L] = dists[i];
        }
      }
    }
  }
  const tokens: Token[] = [];
  let i = hi;
  while (i > lo) {
    const p = prevPos[i];
    const L = prevLen[i];
    if (L === 0) tokens.push({ lit: d[p], len: 0, dist: 0 });
    else tokens.push({ lit: -1, len: L, dist: prevDist[i] });
    i = p;
  }
  tokens.reverse();
  return tokens;
}

// ------------------------------------------------------------ block emission
/** Order of the code-length-code lengths in a dynamic header (RFC 1951 3.2.7). */
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/**
 * Guarantee at least two nonzero code lengths (a single 1-bit code is an
 * incomplete set that inflate rejects). Adds length-1 codes on unused symbols.
 * Mutates `lengths` in place.
 */
function ensureTwoCodes(lengths: Uint8Array, alphabet: number): void {
  let nz = 0;
  for (let s = 0; s < alphabet; s++) if (lengths[s] > 0) nz++;
  if (nz >= 2) return;
  for (let s = 0; s < alphabet && nz < 2; s++) {
    if (lengths[s] === 0) {
      lengths[s] = 1;
      nz++;
    }
  }
}

/**
 * A complete balanced code for the used symbols: `2^(L+1) - k` symbols get
 * length L and the rest get length L+1, where L = floor(log2(k)). Kraft sum
 * is exactly 1, so the code is complete. Fallback when a Huffman code comes
 * out incomplete (the code-length code must be complete).
 */
function balancedFlatLengths(freq: Uint32Array | number[], maxLen: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms: number[] = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) syms.push(s);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  const L = Math.floor(Math.log2(syms.length));
  const short = 2 ** (L + 1) - syms.length; // symbols at length L
  for (let i = 0; i < syms.length; i++) lengths[syms[i]] = i < short ? L : L + 1;
  return lengths;
}

/** The code-length code for a combined lit/dist length sequence. */
function clCodeFor(combined: Uint8Array): { rle: { sym: number; extra: number }[]; clLen: Uint8Array; clCodes: Uint16Array; hclen: number } {
  const rle = rleCodeLengths(combined);
  const clFreq = new Uint32Array(19);
  for (const p of rle) clFreq[p.sym]++;
  let clLen = huffmanLengthsLimited(clFreq, 7);
  ensureTwoCodes(clLen, 19);
  // The code-length code must be complete (inflate rejects an incomplete one).
  let kraft = 0;
  for (let s = 0; s < 19; s++) if (clLen[s] > 0) kraft += 2 ** -clLen[s];
  if (kraft < 1 - 1e-9) clLen = balancedFlatLengths(clFreq, 7);
  const { codes: clCodes } = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  return { rle, clLen, clCodes, hclen };
}

/**
 * RLE-encode a code-length sequence into (symbol, extra) pairs, symbols
 * 0..18. Greedy and deterministic: long zero runs use 18/17, long repeats of
 * a nonzero length use 16 after one literal.
 */
function rleCodeLengths(lengths: Uint8Array): { sym: number; extra: number }[] {
  const out: { sym: number; extra: number }[] = [];
  let i = 0;
  const n = lengths.length;
  while (i < n) {
    const v = lengths[i];
    let run = 1;
    while (i + run < n && lengths[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const take = Math.min(left, 138);
        out.push({ sym: 18, extra: take - 11 });
        left -= take;
      }
      while (left >= 3) {
        const take = Math.min(left, 10);
        out.push({ sym: 17, extra: take - 3 });
        left -= take;
      }
      while (left > 0) {
        out.push({ sym: 0, extra: 0 });
        left--;
      }
    } else {
      out.push({ sym: v, extra: 0 });
      let left = run - 1;
      while (left >= 3) {
        const take = Math.min(left, 6);
        out.push({ sym: 16, extra: take - 3 });
        left -= take;
      }
      while (left > 0) {
        out.push({ sym: v, extra: 0 });
        left--;
      }
    }
    i += run;
  }
  return out;
}

/** Exact bit cost of a dynamic header for the given code lengths (no data). */
function dynamicHeaderBits(litLen: Uint8Array, distLen: Uint8Array, litCount: number, distCount: number): number {
  const combined = new Uint8Array(litCount + distCount);
  combined.set(litLen.subarray(0, litCount), 0);
  combined.set(distLen.subarray(0, distCount), litCount);
  const { rle, clLen, hclen } = clCodeFor(combined);
  let bits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (const p of rle) {
    bits += clLen[p.sym];
    if (p.sym === 16) bits += 2;
    else if (p.sym === 17) bits += 3;
    else if (p.sym === 18) bits += 7;
  }
  return bits;
}

/** Trimmed (litCount, distCount) for a dynamic header: at least 257 / 1. */
function trimmedCounts(litLen: Uint8Array, distLen: Uint8Array): { litCount: number; distCount: number } {
  let litCount = 286;
  while (litCount > 257 && litLen[litCount - 1] === 0) litCount--;
  let distCount = 30;
  while (distCount > 1 && distLen[distCount - 1] === 0) distCount--;
  return { litCount, distCount };
}

/** Dynamic code lengths for a token sequence, with the distance code fixed up
 *  so the header is always valid (at least two distance codes). */
function dynamicCodeLengths(tokens: Token[]): { litLen: Uint8Array; distLen: Uint8Array; litCount: number; distCount: number } {
  const { litFreq, distFreq } = frequencies(tokens);
  const litLen = huffmanLengthsLimited(litFreq, 15);
  const distLen = huffmanLengthsLimited(distFreq, 15);
  ensureTwoCodes(distLen, 30);
  const { litCount, distCount } = trimmedCounts(litLen, distLen);
  return { litLen, distLen, litCount, distCount };
}

/** Bit cost of encoding `tokens` as one block of the given type (header + data). */
function blockBits(tokens: Token[], type: 'dynamic' | 'fixed'): number {
  if (type === 'fixed') {
    const { litLen, distLen } = fixedLengths();
    return 3 + sequenceBits(tokens, litLen, distLen);
  }
  const { litLen, distLen, litCount, distCount } = dynamicCodeLengths(tokens);
  return 3 + dynamicHeaderBits(litLen, distLen, litCount, distCount) + sequenceBits(tokens, litLen, distLen);
}

function writeTokens(w: BitWriter, tokens: Token[], litCodes: Uint16Array, litLen: Uint8Array, distCodes: Uint16Array, distLen: Uint8Array): void {
  for (const t of tokens) {
    if (t.lit >= 0) {
      w.write(litCodes[t.lit], litLen[t.lit]);
    } else {
      const ls = LEN_SYM[t.len];
      w.write(litCodes[ls], litLen[ls]);
      const le = LEN_EXTRA[ls - 257];
      if (le > 0) w.write(lenExtraBits(t.len), le);
      const ds = DIST_SYM[t.dist];
      w.write(distCodes[ds], distLen[ds]);
      const de = DIST_EXTRA[ds];
      if (de > 0) w.write(distExtraBits(t.dist), de);
    }
  }
  w.write(litCodes[256], litLen[256]); // end-of-block
}

function writeDynamicHeader(w: BitWriter, litLen: Uint8Array, distLen: Uint8Array, litCount: number, distCount: number): void {
  const combined = new Uint8Array(litCount + distCount);
  combined.set(litLen.subarray(0, litCount), 0);
  combined.set(distLen.subarray(0, distCount), litCount);
  const { rle, clLen, clCodes, hclen } = clCodeFor(combined);
  w.write(litCount - 257, 5);
  w.write(distCount - 1, 5);
  w.write(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) w.write(clLen[CL_ORDER[k]], 3);
  for (const p of rle) {
    w.write(clCodes[p.sym], clLen[p.sym]);
    if (p.sym === 16) w.write(p.extra, 2);
    else if (p.sym === 17) w.write(p.extra, 3);
    else if (p.sym === 18) w.write(p.extra, 7);
  }
}

/** Emit one block (choosing dynamic/fixed by exact bit cost). Stored blocks are
 *  never emitted: for these inputs dynamic/fixed always win, and the caller
 *  keeps zlib as a fallback candidate for incompressible data. */
function emitBlock(w: BitWriter, tokens: Token[], isLast: boolean): void {
  const dynBits = blockBits(tokens, 'dynamic');
  const fixBits = blockBits(tokens, 'fixed');
  if (fixBits <= dynBits) {
    w.write(isLast ? 1 : 0, 1);
    w.write(1, 2); // BTYPE 01 fixed
    const { litLen, distLen } = fixedLengths();
    const { codes: litCodes } = canonicalCodes(litLen);
    const { codes: distCodes } = canonicalCodes(distLen);
    writeTokens(w, tokens, litCodes, litLen, distCodes, distLen);
    return;
  }
  w.write(isLast ? 1 : 0, 1);
  w.write(2, 2); // BTYPE 10 dynamic
  const { litLen, distLen, litCount, distCount } = dynamicCodeLengths(tokens);
  writeDynamicHeader(w, litLen, distLen, litCount, distCount);
  const { codes: litCodes } = canonicalCodes(litLen);
  const { codes: distCodes } = canonicalCodes(distLen);
  writeTokens(w, tokens, litCodes, litLen, distCodes, distLen);
}




// ------------------------------------------------------------ block splitting
/**
 * Greedy recursive block splitting: try the sixteenth points of a segment,
 * take the split that saves the most bits if it saves more than 0, and
 * recurse. Bounded: minimum segment 512 tokens, depth at most 6, so at most
 * 64 blocks. (v3: the split evaluation only counts the table-adaptation
 * benefit, but the per-block re-parse adds more, so the accept threshold is
 * 0 — a split that merely breaks even on the table still wins after the
 * re-parse. More candidate points find splits the quarter/eighth grids miss.)
 */
function splitBlocks(tokens: Token[]): Token[][] {
  const blocks: Token[][] = [];
  function rec(start: number, end: number, depth: number): void {
    const seg = tokens.slice(start, end);
    if (end - start < 512 || depth >= 6) {
      blocks.push(seg);
      return;
    }
    const single = Math.min(blockBits(seg, 'dynamic'), blockBits(seg, 'fixed'));
    let bestSave = 0;
    let bestMid = -1;
    for (let k = 1; k <= 15; k++) {
      const mid = start + Math.floor((end - start) * k / 16);
      if (mid - start < 128 || end - mid < 128) continue;
      const left = tokens.slice(start, mid);
      const right = tokens.slice(mid, end);
      const two = Math.min(blockBits(left, 'dynamic'), blockBits(left, 'fixed'))
        + Math.min(blockBits(right, 'dynamic'), blockBits(right, 'fixed'));
      const save = single - two;
      if (save > bestSave) {
        bestSave = save;
        bestMid = mid;
      }
    }
    if (bestMid > 0 && bestSave > 0) {
      rec(start, bestMid, depth + 1);
      rec(bestMid, end, depth + 1);
    } else {
      blocks.push(seg);
    }
  }
  rec(0, tokens.length, 0);
  return blocks;
}

// ------------------------------------------------------------ public API
export interface DeflateOptions {
  /** Optimal-parsing refinement rounds (default 3). */
  iterations?: number;
  /** Hash-chain walk cap for the match search (default 32). */
  maxChain?: number;
  /** Early-exit match length for the match search (default 64). */
  niceLength?: number;
  /** Match-length scan cap inside the optimal-parsing DP (default 64). */
  maxLenScan?: number;
  /** Greedy block splitting (default true). */
  split?: boolean;
}

/** Encode `data` as one raw DEFLATE stream (no zlib wrapper). */
export function deflateRaw(data: Uint8Array, opts: DeflateOptions = {}): Uint8Array {
  const iterations = opts.iterations ?? 3;
  const maxChain = opts.maxChain ?? 32;
  const niceLength = opts.niceLength ?? 64;
  const maxLenScan = opts.maxLenScan ?? 64;
  const split = opts.split ?? true;
  if (data.length === 0) {
    const w = new BitWriter(8);
    w.write(1, 1); // BFINAL
    w.write(1, 2); // BTYPE 01 fixed
    const { litLen } = fixedLengths();
    const { codes } = canonicalCodes(litLen);
    w.write(codes[256], litLen[256]); // end-of-block
    return w.finish();
  }
  const m = new Matcher(data);
  const { lens, dists } = computeMatches(m, maxChain, niceLength);
  let tokens = lazyParseFromMatches(data, lens, dists);
  let bestTokens = tokens;
  let bestBits = Math.min(blockBits(tokens, 'dynamic'), blockBits(tokens, 'fixed'));
  for (let it = 0; it < iterations; it++) {
    const { litFreq, distFreq } = frequencies(tokens);
    const litLen = huffmanLengthsLimited(litFreq, 15);
    const distLen = huffmanLengthsLimited(distFreq, 15);
    const next = optimalParseFromMatches(data, lens, dists, litLen, distLen, maxLenScan);
    const bits = Math.min(blockBits(next, 'dynamic'), blockBits(next, 'fixed'));
    if (bits < bestBits) {
      bestBits = bits;
      bestTokens = next;
    }
    tokens = next;
  }
  const blocks = split ? splitBlocks(bestTokens) : [bestTokens];
  // v3: re-parse every block with that block's own Huffman table. The global
  // parse optimises under one table, but each block is emitted with its own
  // table, so re-parsing per block (the reference optimal parser's main
  // advantage over a single global parse) recovers a large part of the gap.
  // Total work is one extra DP pass over the data, partitioned by block.
  const finalBlocks: Token[][] = [];
  let bytePos = 0;
  for (const blk of blocks) {
    let blkBytes = 0;
    for (const t of blk) blkBytes += t.lit >= 0 ? 1 : t.len;
    const lo = bytePos;
    const hi = bytePos + blkBytes;
    bytePos = hi;
    const origBits = Math.min(blockBits(blk, 'dynamic'), blockBits(blk, 'fixed'));
    let bestBlk = blk;
    let bestBlkBits = origBits;
    if (blk.length >= 64 && hi > lo) {
      let cur = blk;
      let curBits = origBits;
      for (let round = 0; round < 2; round++) {
        const { litFreq, distFreq } = frequencies(cur);
        const litLen = huffmanLengthsLimited(litFreq, 15);
        const distLen = huffmanLengthsLimited(distFreq, 15);
        const re = optimalParseFromMatches(data, lens, dists, litLen, distLen, maxLenScan, lo, hi);
        const reBits = Math.min(blockBits(re, 'dynamic'), blockBits(re, 'fixed'));
        if (reBits < curBits) {
          cur = re;
          curBits = reBits;
        } else break;
      }
      if (curBits < bestBlkBits) {
        bestBlk = cur;
        bestBlkBits = curBits;
      }
    }
    finalBlocks.push(bestBlk);
  }
  // Generous capacity: fixed Huffman on incompressible data is ~9/8 of input.
  const w = new BitWriter(data.length + Math.floor(data.length / 8) + 4096);
  for (let b = 0; b < finalBlocks.length; b++) emitBlock(w, finalBlocks[b], b === finalBlocks.length - 1);
  return w.finish();
}

/** Adler-32 checksum (RFC 1950). */
export function adler32(data: Uint8Array): number {
  const MOD = 65521;
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; i++) {
    a = (a + data[i]) % MOD;
    b = (b + a) % MOD;
  }
  return ((b << 16) | a) >>> 0;
}

/** Wrap a raw DEFLATE stream as a zlib stream (header 0x78 0x9C + Adler-32). */
export function zlibWrap(raw: Uint8Array, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(raw, 2);
  const ad = adler32(data);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}

// ---- test-only debug helpers (not used by main.ts) ----
/** Run the optimal parse with externally supplied Huffman lengths (diagnostic:
 *  lets a caller test whether the cost model, rather than the match cache or
 *  the DP, is what limits the parse). Returns the token sequence. */
export function parseWithLengths(
  data: Uint8Array, litLen: Uint8Array, distLen: Uint8Array,
  opts: { maxChain?: number; niceLength?: number; maxLenScan?: number } = {},
): Token[] {
  const m = new Matcher(data);
  const { lens, dists } = computeMatches(m, opts.maxChain ?? 256, opts.niceLength ?? 64);
  return optimalParseFromMatches(data, lens, dists, litLen, distLen, opts.maxLenScan ?? 64);
}

export function debugParse(data: Uint8Array): {
  tokens: Token[];
  litFreq: Uint32Array;
  distFreq: Uint32Array;
  litLen: Uint8Array;
  distLen: Uint8Array;
} {
  const m = new Matcher(data);
  const { lens, dists } = computeMatches(m, 32, 64);
  const tokens = lazyParseFromMatches(data, lens, dists);
  const { litFreq, distFreq } = frequencies(tokens);
  const litLen = huffmanLengthsLimited(litFreq, 15);
  const distLen = huffmanLengthsLimited(distFreq, 15);
  return { tokens, litFreq, distFreq, litLen, distLen };
}
