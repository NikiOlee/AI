export const PAD_TOKEN = '<PAD>';
export const UNK_TOKEN = '<UNK>';

export interface BpeMergeRule {
  left: string;
  right: string;
  merged: string;
  rank: number;
}

export interface BpeTokenizer {
  vocab: string[];
  tokenToId: Record<string, number>;
  idToToken: Record<number, string>;
  merges: BpeMergeRule[];
  mergeRanks: Map<string, number>;
  baseVocabSize: number;
}

const BASE_CHARS =
  'абвгдеёжзийклмнопрстуфхцчшщъыьэюя' +
  'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ' +
  'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ' +
  '0123456789' +
  ' .,!?;:-—«»"\'()/+*=%@#\n';

/**
 * Splits text into pre-token chunks:
 * - Newlines are always isolated so BPE never merges across dialogue turns.
 * - Words keep an optional leading space (GPT-style) so decoding is exact.
 * - Punctuation sequences are kept as separate chunks.
 */
export function preTokenize(text: string): string[] {
  const normalized = text.replace(/\r\n/g, '\n');
  const matches = normalized.match(/\n| ?[^\s.,!?;:()"«»—\-]+|[.,!?;:()"«»—\-]+|[ \t]+/g);
  return matches ?? [];
}

export function formatTokenDisplay(token: string): string {
  if (token === '\n') return '↵ конец строки';
  if (token === PAD_TOKEN) return '<PAD>';
  if (token === UNK_TOKEN) return '<UNK>';
  if (token === ' ') return '␣';
  return token.replace(/^ /, '␣');
}

export function trainBpeTokenizer(corpus: string, maxMerges: number = 140): BpeTokenizer {
  const chunks = preTokenize(corpus);

  // Build base character set (pre-seeded Russian/ASCII + every char present in corpus)
  const baseSet = new Set<string>(BASE_CHARS.split(''));
  for (const ch of corpus.replace(/\r\n/g, '\n')) {
    baseSet.add(ch);
  }

  const vocab: string[] = [PAD_TOKEN, UNK_TOKEN, ...Array.from(baseSet)];
  const baseVocabSize = vocab.length;

  // Count unique pre-token chunks (skipping standalone '\n')
  const wordFreqs = new Map<string[], number>();
  const chunkCounter = new Map<string, number>();

  for (const chunk of chunks) {
    if (chunk === '\n') continue;
    chunkCounter.set(chunk, (chunkCounter.get(chunk) ?? 0) + 1);
  }

  for (const [chunk, count] of chunkCounter.entries()) {
    const symbols = chunk.split('');
    if (symbols.length > 1) {
      wordFreqs.set(symbols, count);
    }
  }

  const merges: BpeMergeRule[] = [];
  const mergeRanks = new Map<string, number>();

  // Iteratively merge the most frequent adjacent symbol pair
  for (let step = 0; step < maxMerges; step++) {
    const pairCounts = new Map<string, number>();

    for (const [symbols, freq] of wordFreqs.entries()) {
      for (let i = 0; i < symbols.length - 1; i++) {
        const key = `${symbols[i]}\u0000${symbols[i + 1]}`;
        pairCounts.set(key, (pairCounts.get(key) ?? 0) + freq);
      }
    }

    let bestKey = '';
    let bestCount = 0;
    for (const [key, count] of pairCounts.entries()) {
      if (count > bestCount) {
        bestCount = count;
        bestKey = key;
      }
    }

    // Stop if no pair appears at least twice
    if (!bestKey || bestCount < 2) {
      break;
    }

    const [left, right] = bestKey.split('\u0000');
    const merged = left + right;

    merges.push({ left, right, merged, rank: step });
    mergeRanks.set(bestKey, step);
    if (!vocab.includes(merged)) {
      vocab.push(merged);
    }

    // Apply merge across all tracked chunks
    const nextWordFreqs = new Map<string[], number>();
    for (const [symbols, freq] of wordFreqs.entries()) {
      const updated: string[] = [];
      let i = 0;
      while (i < symbols.length) {
        if (i < symbols.length - 1 && symbols[i] === left && symbols[i + 1] === right) {
          updated.push(merged);
          i += 2;
        } else {
          updated.push(symbols[i]);
          i += 1;
        }
      }
      nextWordFreqs.set(updated, freq);
    }

    wordFreqs.clear();
    for (const [k, v] of nextWordFreqs.entries()) {
      wordFreqs.set(k, v);
    }
  }

  const tokenToId: Record<string, number> = {};
  const idToToken: Record<number, string> = {};
  vocab.forEach((tok, idx) => {
    tokenToId[tok] = idx;
    idToToken[idx] = tok;
  });

  return {
    vocab,
    tokenToId,
    idToToken,
    merges,
    mergeRanks,
    baseVocabSize,
  };
}

function encodeChunkWithBpe(chunk: string, tokenizer: BpeTokenizer): string[] {
  if (chunk === '\n') return ['\n'];
  if (chunk.length <= 1) return [chunk];

  let symbols = chunk.split('');

  while (symbols.length > 1) {
    let bestRank = Infinity;
    let bestIdx = -1;

    for (let i = 0; i < symbols.length - 1; i++) {
      const key = `${symbols[i]}\u0000${symbols[i + 1]}`;
      const rank = tokenizer.mergeRanks.get(key);
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank;
        bestIdx = i;
      }
    }

    if (bestIdx === -1) break;

    const merged = symbols[bestIdx] + symbols[bestIdx + 1];
    const nextSymbols: string[] = [];
    for (let i = 0; i < symbols.length; i++) {
      if (i === bestIdx) {
        nextSymbols.push(merged);
        i += 1;
      } else {
        nextSymbols.push(symbols[i]);
      }
    }
    symbols = nextSymbols;
  }

  return symbols;
}

export function encodeText(
  text: string,
  tokenizer: BpeTokenizer
): { ids: number[]; tokens: string[] } {
  const chunks = preTokenize(text);
  const tokens: string[] = [];
  const ids: number[] = [];

  for (const chunk of chunks) {
    const pieces = encodeChunkWithBpe(chunk, tokenizer);
    for (const piece of pieces) {
      tokens.push(piece);
      const id = tokenizer.tokenToId[piece];
      ids.push(id !== undefined ? id : 1); // 1 is <UNK>
    }
  }

  return { ids, tokens };
}

export function decodeIds(ids: number[], tokenizer: BpeTokenizer): string {
  return ids
    .map((id) => tokenizer.idToToken[id] ?? '')
    .filter((tok) => tok !== PAD_TOKEN && tok !== UNK_TOKEN)
    .join('');
}
