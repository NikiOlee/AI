import * as tf from '@tensorflow/tfjs';
import {
  encodeText,
  formatTokenDisplay,
  PAD_TOKEN,
  UNK_TOKEN,
  type BpeTokenizer,
} from './bpeTokenizer';

export type ModelArchitecture = 'conv1d' | 'gru';

export interface TrainingMetrics {
  epoch: number;
  loss: number;
  accuracy: number;
}

export interface TokenCandidate {
  token: string;
  displayToken: string;
  id: number;
  probability: number;
}

export interface StepPrediction {
  chosenToken: string;
  chosenId: number;
  topCandidates: TokenCandidate[];
  contextTokens: string[];
  contextIds: number[];
}

export const SEQ_LEN = 24;

export function encodeContextWindow(
  text: string,
  tokenizer: BpeTokenizer,
  seqLen: number = SEQ_LEN
): { ids: number[]; windowTokens: string[]; windowIds: number[] } {
  const { ids: allIds, tokens: allTokens } = encodeText(text, tokenizer);
  const slicedIds = allIds.slice(-seqLen);
  const slicedTokens = allTokens.slice(-seqLen);

  const padCount = Math.max(0, seqLen - slicedIds.length);
  const paddedIds: number[] = [];

  for (let i = 0; i < padCount; i++) {
    paddedIds.push(0);
  }
  for (let i = 0; i < slicedIds.length; i++) {
    paddedIds.push(slicedIds[i]);
  }

  return {
    ids: paddedIds,
    windowTokens: slicedTokens,
    windowIds: slicedIds,
  };
}

interface ParsedDialogueTurn {
  promptPrefix: string;
  replyText: string;
}

/**
 * Splits the corpus into individual "Пользователь: ...\nНейросеть: ..." turns
 * so every turn gets clean left <PAD> alignment identical to inference time!
 */
function parseDialogueTurns(corpus: string): ParsedDialogueTurn[] {
  const lines = corpus.replace(/\r\n/g, '\n').split('\n');
  const turns: ParsedDialogueTurn[] = [];
  let currentUserQuestion: string | null = null;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;

    const userMatch = line.match(/^Пользователь\s*:\s*(.*)$/i);
    if (userMatch) {
      currentUserQuestion = userMatch[1].trim();
      continue;
    }

    const botMatch = line.match(/^Нейросеть\s*:\s*(.*)$/i);
    if (botMatch && currentUserQuestion !== null) {
      const reply = botMatch[1].trim();
      if (reply.length > 0) {
        turns.push({
          promptPrefix: `Пользователь: ${currentUserQuestion}\nНейросеть: `,
          replyText: reply,
        });
      }
      currentUserQuestion = null;
    }
  }

  return turns;
}

function pushLeftPaddedRow(
  rowsX: number[][],
  rowsY: number[],
  prefixIds: number[],
  targetId: number,
  seqLen: number
) {
  const sliced = prefixIds.slice(-seqLen);
  const padCount = Math.max(0, seqLen - sliced.length);
  const row = new Array<number>(seqLen).fill(0);
  for (let j = 0; j < sliced.length; j++) {
    row[padCount + j] = sliced[j];
  }
  rowsX.push(row);
  rowsY.push(targetId);
}

export function prepareTrainingTensors(
  corpus: string,
  tokenizer: BpeTokenizer,
  seqLen: number = SEQ_LEN
): { xs: tf.Tensor2D; ys: tf.Tensor2D; tokenCount: number } {
  const turns = parseDialogueTurns(corpus);
  const rowsX: number[][] = [];
  const rowsY: number[] = [];

  if (turns.length > 0) {
    // Train specifically on isolated turns so EVERY question gets <PAD> alignment
    // and never leaks context from the previous turn in the file
    for (const turn of turns) {
      const prefixIds = encodeText(turn.promptPrefix, tokenizer).ids;
      const replyIds = encodeText(`${turn.replyText}\n`, tokenizer).ids;

      let runningPrefix = [...prefixIds];
      for (const targetId of replyIds) {
        pushLeftPaddedRow(rowsX, rowsY, runningPrefix, targetId, seqLen);
        runningPrefix.push(targetId);
      }
    }
  } else {
    // Fallback for freeform text without "Пользователь:/Нейросеть:" markers
    const { ids } = encodeText(corpus.trim(), tokenizer);
    for (let i = 1; i < ids.length; i++) {
      pushLeftPaddedRow(rowsX, rowsY, ids.slice(0, i), ids[i], seqLen);
    }
  }

  if (rowsX.length === 0) {
    rowsX.push(new Array<number>(seqLen).fill(0));
    rowsY.push(2);
  }

  const xs = tf.tensor2d(rowsX, [rowsX.length, seqLen], 'int32');
  const ys = tf.tidy(() => {
    const idxTensor = tf.tensor1d(rowsY, 'int32');
    return tf.oneHot(idxTensor, tokenizer.modelVocab.length) as tf.Tensor2D;
  });

  return { xs, ys, tokenCount: rowsX.length };
}

export function createLanguageModel(
  vocabSize: number,
  arch: ModelArchitecture,
  learningRate: number,
  seqLen: number = SEQ_LEN
): tf.Sequential {
  const model = tf.sequential();
  const l2Reg = tf.regularizers.l2({ l2: 1e-4 });

  if (arch === 'conv1d') {
    model.add(
      tf.layers.embedding({
        inputDim: vocabSize,
        outputDim: 36,
        inputLength: seqLen,
      })
    );
    model.add(
      tf.layers.conv1d({
        filters: 64,
        kernelSize: 3,
        strides: 1,
        padding: 'same',
        activation: 'relu',
        kernelRegularizer: l2Reg,
      })
    );
    model.add(
      tf.layers.conv1d({
        filters: 48,
        kernelSize: 3,
        strides: 1,
        padding: 'valid',
        activation: 'relu',
        kernelRegularizer: l2Reg,
      })
    );
    model.add(tf.layers.flatten());
    model.add(tf.layers.layerNormalization());
    model.add(tf.layers.dropout({ rate: 0.1 }));
    model.add(
      tf.layers.dense({
        units: 144,
        activation: 'relu',
        kernelRegularizer: l2Reg,
      })
    );
    model.add(tf.layers.dense({ units: vocabSize, activation: 'softmax' }));
  } else {
    model.add(
      tf.layers.embedding({
        inputDim: vocabSize,
        outputDim: 36,
        inputLength: seqLen,
      })
    );
    model.add(
      tf.layers.gru({
        units: 112,
        returnSequences: false,
        kernelRegularizer: l2Reg,
      })
    );
    model.add(tf.layers.layerNormalization());
    model.add(tf.layers.dense({ units: vocabSize, activation: 'softmax' }));
  }

  model.compile({
    optimizer: tf.train.adam(learningRate),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  return model;
}

function isDisallowedReplyToken(token: string, allowEndOfTurn: boolean): boolean {
  if (token === PAD_TOKEN || token === UNK_TOKEN) return true;
  if (!allowEndOfTurn && token === '\n') return true;
  const lower = token.toLowerCase();
  if (lower.includes('пользовател') || lower.includes('нейросеть:')) {
    return true;
  }
  return false;
}

export async function predictNextToken(
  model: tf.LayersModel,
  fullContext: string,
  tokenizer: BpeTokenizer,
  temperature: number,
  allowEndOfTurn: boolean = true,
  seqLen: number = SEQ_LEN
): Promise<StepPrediction> {
  const { ids, windowTokens, windowIds } = encodeContextWindow(fullContext, tokenizer, seqLen);

  const inputTensor = tf.tensor2d([ids], [1, seqLen], 'int32');
  const predictionTensor = model.predict(inputTensor) as tf.Tensor;
  const rawProbs = await predictionTensor.data();

  inputTensor.dispose();
  predictionTensor.dispose();

  const vocabSize = tokenizer.modelVocab.length;
  const temp = Math.max(0.05, temperature);

  const scaled = new Float64Array(vocabSize);
  let sum = 0;

  if (temp <= 0.08) {
    let bestIdx = 2;
    let bestVal = -1;
    for (let i = 2; i < vocabSize; i++) {
      const tok = tokenizer.idToToken[i] ?? '';
      if (isDisallowedReplyToken(tok, allowEndOfTurn)) continue;
      if (rawProbs[i] > bestVal) {
        bestVal = rawProbs[i];
        bestIdx = i;
      }
      scaled[i] = rawProbs[i];
      sum += rawProbs[i];
    }

    const chosenToken = tokenizer.idToToken[bestIdx] ?? ' ';
    const topCandidates = extractTopCandidates(scaled, sum, tokenizer, 5);
    return {
      chosenToken,
      chosenId: bestIdx,
      topCandidates,
      contextTokens: windowTokens,
      contextIds: windowIds,
    };
  }

  let maxLogit = -Infinity;
  const logits = new Float64Array(vocabSize);
  for (let i = 2; i < vocabSize; i++) {
    const tok = tokenizer.idToToken[i] ?? '';
    if (isDisallowedReplyToken(tok, allowEndOfTurn)) {
      logits[i] = -Infinity;
      continue;
    }
    const logit = Math.log(Math.max(rawProbs[i], 1e-9)) / temp;
    logits[i] = logit;
    if (logit > maxLogit) maxLogit = logit;
  }

  for (let i = 2; i < vocabSize; i++) {
    if (logits[i] === -Infinity) {
      scaled[i] = 0;
      continue;
    }
    const val = Math.exp(logits[i] - maxLogit);
    scaled[i] = val;
    sum += val;
  }

  let r = Math.random() * sum;
  let chosenIdx = 2;
  for (let i = 2; i < vocabSize; i++) {
    if (scaled[i] === 0) continue;
    r -= scaled[i];
    if (r <= 0) {
      chosenIdx = i;
      break;
    }
  }

  const chosenToken = tokenizer.idToToken[chosenIdx] ?? ' ';
  const topCandidates = extractTopCandidates(scaled, sum, tokenizer, 5);

  return {
    chosenToken,
    chosenId: chosenIdx,
    topCandidates,
    contextTokens: windowTokens,
    contextIds: windowIds,
  };
}

/**
 * Система кнута и пряника (RLHF-дообучение весов на месте):
 * - 'reward' (Пряник): усиливает вероятности выбранных токенов для этого вопроса.
 * - 'penalty' (Кнут): зануляет вероятность первых токенов плохого ответа
 *   и перераспределяет вес на альтернативные варианты ответа.
 */
export async function applyFeedbackReinforcement(
  model: tf.LayersModel,
  question: string,
  answer: string,
  tokenizer: BpeTokenizer,
  feedback: 'reward' | 'penalty',
  seqLen: number = SEQ_LEN
): Promise<{ adjustedTokens: number; lossAfter: number }> {
  const promptPrefix = buildInferencePrompt(question);
  const prefixIds = encodeText(promptPrefix, tokenizer).ids;
  const answerText = feedback === 'reward' ? `${answer.trim()}\n` : answer.trim();
  const replyIds = encodeText(answerText, tokenizer).ids;

  if (replyIds.length === 0) {
    return { adjustedTokens: 0, lossAfter: 0 };
  }

  const vocabSize = tokenizer.modelVocab.length;
  const rowsX: number[][] = [];
  const rowsY: number[][] = [];

  if (feedback === 'reward') {
    const running = [...prefixIds];
    for (const targetId of replyIds) {
      const row = new Array<number>(seqLen).fill(0);
      const sliced = running.slice(-seqLen);
      const pad = seqLen - sliced.length;
      for (let j = 0; j < sliced.length; j++) row[pad + j] = sliced[j];
      rowsX.push(row);

      const oneHot = new Array<number>(vocabSize).fill(0);
      oneHot[targetId] = 1;
      rowsY.push(oneHot);

      running.push(targetId);
    }
  } else {
    // Кнут: особенно сильно штрафуем стартовые токены, уводящие ответ не туда (до 6 токенов)
    const stepsToPenalize = Math.min(replyIds.length, 6);
    const running = [...prefixIds];

    for (let step = 0; step < stepsToPenalize; step++) {
      const badTokenId = replyIds[step];
      const row = new Array<number>(seqLen).fill(0);
      const sliced = running.slice(-seqLen);
      const pad = seqLen - sliced.length;
      for (let j = 0; j < sliced.length; j++) row[pad + j] = sliced[j];

      const inputTensor = tf.tensor2d([row], [1, seqLen], 'int32');
      const predTensor = model.predict(inputTensor) as tf.Tensor;
      const probs = await predTensor.data();
      inputTensor.dispose();
      predTensor.dispose();

      const antiTarget = new Array<number>(vocabSize).fill(0);
      let altSum = 0;
      for (let i = 2; i < vocabSize; i++) {
        if (i === badTokenId) continue;
        const tok = tokenizer.idToToken[i] ?? '';
        if (isDisallowedReplyToken(tok, step > 0)) continue;
        // Slightly flatten alternative probabilities so other learned answers surface
        const weight = Math.pow(Math.max(probs[i], 1e-6), 0.75);
        antiTarget[i] = weight;
        altSum += weight;
      }

      if (altSum > 0) {
        for (let i = 0; i < vocabSize; i++) {
          antiTarget[i] /= altSum;
        }
        rowsX.push(row);
        rowsY.push(antiTarget);
      }

      running.push(badTokenId);
    }
  }

  if (rowsX.length === 0) {
    return { adjustedTokens: 0, lossAfter: 0 };
  }

  const xs = tf.tensor2d(rowsX, [rowsX.length, seqLen], 'int32');
  const ys = tf.tensor2d(rowsY, [rowsY.length, vocabSize], 'float32');

  let lossAfter = 0;
  try {
    const history = await model.fit(xs, ys, {
      epochs: feedback === 'reward' ? 5 : 6,
      batchSize: Math.min(16, rowsX.length),
      shuffle: true,
      verbose: 0,
    });
    const losses = history.history.loss as number[] | undefined;
    if (losses && losses.length > 0) {
      lossAfter = losses[losses.length - 1];
    }
  } finally {
    xs.dispose();
    ys.dispose();
  }

  return { adjustedTokens: rowsX.length, lossAfter };
}

function extractTopCandidates(
  scaled: Float64Array,
  sum: number,
  tokenizer: BpeTokenizer,
  limit: number
): TokenCandidate[] {
  const list: TokenCandidate[] = [];
  const safeSum = sum > 0 ? sum : 1;

  for (let i = 2; i < tokenizer.modelVocab.length; i++) {
    if (scaled[i] <= 0) continue;
    const tok = tokenizer.idToToken[i];
    list.push({
      token: tok,
      displayToken: formatTokenDisplay(tok),
      id: i,
      probability: scaled[i] / safeSum,
    });
  }

  list.sort((a, b) => b.probability - a.probability);
  return list.slice(0, limit);
}

export function buildInferencePrompt(question: string): string {
  const cleaned = question.trim() || 'Привет.';
  return `Пользователь: ${cleaned}\nНейросеть: `;
}

export function sanitizeGeneratedReply(reply: string): string {
  return reply
    .replace(/(?:\r?\n)?\s*(?:Пользователь(?:\s*:)?|Нейросеть\s*:)[\s\S]*$/i, '')
    .trimEnd();
}

export function hasSpeakerLeakPrefix(reply: string): boolean {
  return /(?:^|\s|\n)(?:пользователь\s*:?|нейросеть\s*:)/i.test(reply);
}
