export const PAD_TOKEN = '<PAD>';
export const UNK_TOKEN = '<UNK>';

export interface BpeMergeRule {
  left: string;
  right: string;
  merged: string;
  rank: number;
}

export interface BpeTokenizer {
  /** Full vocabulary of base chars + Russian/corpus BPE tokens (for subword segmentation) */
  vocab: string[];
  /** Active vocabulary actually used by TensorFlow embedding & softmax */
  modelVocab: string[];
  tokenToId: Record<string, number>;
  idToToken: Record<number, string>;
  merges: BpeMergeRule[];
  mergeRanks: Map<string, number>;
}

const CORE_BASE_CHARS =
  'абвгдеёжзийклмнопрстуфхцчшщъыьэюя' +
  'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ' +
  '0123456789' +
  ' .,!?;:-—«»"\'()/+*=%@#\n';

const LATIN_CHARS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ';
const BASE_CHARS = CORE_BASE_CHARS + LATIN_CHARS;

/**
 * Balanced Russian morphological seed corpus so BPE naturally learns real
 * roots, prefixes, and inflectional endings (сдела|л, сдела|ла, дела|ешь, дела|ет, ...)
 * even when the user's dialogue dataset is small.
 */
const RUSSIAN_BPE_SEED = `
делал делала делало делали делаешь делает делаем делают делать
сделал сделала сделало сделали сделаешь сделает сделаем сделают сделать
сказал сказала сказали скажешь скажет скажем скажут сказать
понял поняла поняли поймешь поймет поймем поймут понять
думал думала думали думаешь думает думаем думают думать
знал знала знали знаешь знает знаем знают знать
писал писала писали пишешь пишет пишем пишут писать
читал читала читали читаешь читает читаем читают читать
работал работала работали работаешь работает работаем работают работать
учил учила учили учишь учит учим учат учить учиться
угадал угадала угадали угадаешь угадает угадаем угадают угадывать
играл играла играли играешь играет играем играют играть
могу можешь может можем могут могла могли
хочу хочешь хочет хотим хотят хотел хотела хотели
буду будешь будет будем будут был была было были
люблю любишь любит любим любят любил любила любить
живу живешь живет живем живут жил жила жить
вижу видишь видит видим видят видел видела видеть
привет приветы здорова здравствуй здравствуйте пока бывай
хорошо отличная отличное отлично прекрасно стабильно нормально плохо
спасибо пожалуйста конечно естественно наверное возможно
почему зачем когда откуда куда сколько какой какая какое какие
меня тебя него нее нас вас мне тебе ему ей нам вам мной тобой
пользователь пользователя пользователю пользователей
нейросеть нейросети нейросетью нейросетей нейроны нейронов нейрон
программа программы программу программист программиста
модель модели моделью моделей тензор тензора тензоры
токен токена токены токенов эпоха эпохи эпоху эпох
вопрос вопросы вопроса ответ ответы ответа
ошибка ошибки ошибку точность температура
видеокарта видеокарты видеокарту термопаста термопастой
компьютер браузер браузере сервер пицца пиццу кофе
`;

/**
 * Splits text into clean word, whitespace, newline, and punctuation chunks.
 * Keeping spaces as separate tokens lets stems/endings share exact tokens
 * regardless of sentence position (e.g. "сдела|ла" == " сдела|ла").
 */
export function preTokenize(text: string): string[] {
  const normalized = text.replace(/\r\n/g, '\n');
  const matches = normalized.match(/\n|[^\s.,!?;:()"«»—\-]+|[.,!?;:()"«»—\-]+|[ \t]+/g);
  return matches ?? [];
}

export function formatTokenDisplay(token: string): string {
  if (token === '\n') return '↵';
  if (token === PAD_TOKEN) return '<PAD>';
  if (token === UNK_TOKEN) return '<UNK>';
  if (token === ' ') return '␣';
  return token;
}

function runBpeMerges(text: string, maxMerges: number): {
  allVocab: string[];
  merges: BpeMergeRule[];
  mergeRanks: Map<string, number>;
} {
  const chunks = preTokenize(text);

  const baseSet = new Set<string>(BASE_CHARS.split(''));
  for (const ch of text.replace(/\r\n/g, '\n')) {
    baseSet.add(ch);
  }

  const allVocab: string[] = [PAD_TOKEN, UNK_TOKEN, ...Array.from(baseSet)];

  const chunkCounter = new Map<string, number>();
  for (const chunk of chunks) {
    if (chunk === '\n' || /^[ \t]+$/.test(chunk)) continue;
    chunkCounter.set(chunk, (chunkCounter.get(chunk) ?? 0) + 1);
  }

  const wordFreqs = new Map<string[], number>();
  for (const [chunk, count] of chunkCounter.entries()) {
    const symbols = chunk.split('');
    if (symbols.length > 1) {
      wordFreqs.set(symbols, count);
    }
  }

  const merges: BpeMergeRule[] = [];
  const mergeRanks = new Map<string, number>();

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

    if (!bestKey || bestCount < 2) {
      break;
    }

    const [left, right] = bestKey.split('\u0000');
    const merged = left + right;

    merges.push({ left, right, merged, rank: step });
    mergeRanks.set(bestKey, step);
    if (!allVocab.includes(merged)) {
      allVocab.push(merged);
    }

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

  return { allVocab, merges, mergeRanks };
}

function applyBpeToChunk(chunk: string, mergeRanks: Map<string, number>): string[] {
  if (chunk === '\n' || /^[ \t]+$/.test(chunk)) return [chunk];
  if (chunk.length <= 1) return [chunk];

  let symbols = chunk.split('');

  while (symbols.length > 1) {
    let bestRank = Infinity;
    let bestIdx = -1;

    for (let i = 0; i < symbols.length - 1; i++) {
      const key = `${symbols[i]}\u0000${symbols[i + 1]}`;
      const rank = mergeRanks.get(key);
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

export function trainBpeTokenizer(corpus: string, userMergesLimit: number = 140): BpeTokenizer {
  // Combine Russian morphological seed + weighted user corpus so both
  // general Russian subwords (сдела|ла, дела|ешь) and corpus-specific words merge cleanly
  const combinedSeed = `${RUSSIAN_BPE_SEED}\n${corpus}\n${corpus}`;
  const totalMerges = 240 + userMergesLimit;

  const { allVocab, merges, mergeRanks } = runBpeMerges(combinedSeed, totalMerges);

  // Build compact active TensorFlow vocabulary:
  // Russian/punctuation base chars + only the BPE tokens that actually appear in the user's corpus
  const hasLatin = /[a-zA-Z]/.test(corpus);
  const activeBase = hasLatin ? CORE_BASE_CHARS + LATIN_CHARS : CORE_BASE_CHARS;
  const modelVocabSet = new Set<string>([PAD_TOKEN, UNK_TOKEN, ...activeBase.split('')]);
  for (const ch of corpus.replace(/\r\n/g, '\n')) {
    modelVocabSet.add(ch);
  }

  for (const chunk of preTokenize(corpus)) {
    const pieces = applyBpeToChunk(chunk, mergeRanks);
    for (const p of pieces) {
      modelVocabSet.add(p);
    }
  }

  const modelVocab = Array.from(modelVocabSet);
  const tokenToId: Record<string, number> = {};
  const idToToken: Record<number, string> = {};

  modelVocab.forEach((tok, idx) => {
    tokenToId[tok] = idx;
    idToToken[idx] = tok;
  });

  return {
    vocab: allVocab,
    modelVocab,
    tokenToId,
    idToToken,
    merges,
    mergeRanks,
  };
}

/**
 * Splits any text into subword BPE tokens, then maps each token into
 * TensorFlow's active vocabulary (greedily decomposing unseen BPE tokens
 * into known sub-pieces or base characters so nothing is lost as <UNK>).
 */
export function encodeText(
  text: string,
  tokenizer: BpeTokenizer
): { ids: number[]; tokens: string[]; bpeDisplayTokens: string[] } {
  const chunks = preTokenize(text);
  const bpeDisplayTokens: string[] = [];
  const tokens: string[] = [];
  const ids: number[] = [];

  for (const chunk of chunks) {
    const bpePieces = applyBpeToChunk(chunk, tokenizer.mergeRanks);

    for (const piece of bpePieces) {
      bpeDisplayTokens.push(piece);

      if (tokenizer.tokenToId[piece] !== undefined) {
        tokens.push(piece);
        ids.push(tokenizer.tokenToId[piece]);
      } else {
        // Greedy longest-prefix match inside modelVocab (fallback to base chars)
        let pos = 0;
        while (pos < piece.length) {
          let matched = '';
          for (let end = piece.length; end > pos; end--) {
            const sub = piece.slice(pos, end);
            if (tokenizer.tokenToId[sub] !== undefined) {
              matched = sub;
              break;
            }
          }
          if (matched) {
            tokens.push(matched);
            ids.push(tokenizer.tokenToId[matched]);
            pos += matched.length;
          } else {
            const ch = piece[pos];
            tokens.push(ch);
            ids.push(tokenizer.tokenToId[ch] ?? 1);
            pos += 1;
          }
        }
      }
    }
  }

  return { ids, tokens, bpeDisplayTokens };
}

export function decodeIds(ids: number[], tokenizer: BpeTokenizer): string {
  return ids
    .map((id) => tokenizer.idToToken[id] ?? '')
    .filter((tok) => tok !== PAD_TOKEN && tok !== UNK_TOKEN)
    .join('');
}
