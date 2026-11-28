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

export const SEQ_LEN = 16;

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

export function prepareTrainingTensors(
  corpus: string,
  tokenizer: BpeTokenizer,
  seqLen: number = SEQ_LEN
): { xs: tf.Tensor2D; ys: tf.Tensor2D; tokenCount: number } {
  const { ids } = encodeText(corpus.trim(), tokenizer);
  const numSamples = Math.max(1, ids.length - 1);
  const xFlat = new Int32Array(numSamples * seqLen);
  const yIndices = new Int32Array(numSamples);

  for (let i = 1; i < ids.length; i++) {
    const start = Math.max(0, i - seqLen);
    const prefix = ids.slice(start, i);
    const padCount = seqLen - prefix.length;
    const rowOffset = (i - 1) * seqLen;

    for (let p = 0; p < padCount; p++) {
      xFlat[rowOffset + p] = 0;
    }
    for (let j = 0; j < prefix.length; j++) {
      xFlat[rowOffset + padCount + j] = prefix[j];
    }

    yIndices[i - 1] = ids[i];
  }

  const xs = tf.tensor2d(Array.from(xFlat), [numSamples, seqLen], 'int32');
  const ys = tf.tidy(() => {
    const idxTensor = tf.tensor1d(Array.from(yIndices), 'int32');
    return tf.oneHot(idxTensor, tokenizer.vocab.length) as tf.Tensor2D;
  });

  return { xs, ys, tokenCount: ids.length };
}

export function createLanguageModel(
  vocabSize: number,
  arch: ModelArchitecture,
  learningRate: number,
  seqLen: number = SEQ_LEN
): tf.Sequential {
  const model = tf.sequential();

  if (arch === 'conv1d') {
    model.add(
      tf.layers.embedding({
        inputDim: vocabSize,
        outputDim: 32,
        inputLength: seqLen,
      })
    );
    model.add(
      tf.layers.conv1d({
        filters: 64,
        kernelSize: 3,
        strides: 1,
        padding: 'valid',
        activation: 'relu',
      })
    );
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
    model.add(tf.layers.dense({ units: vocabSize, activation: 'softmax' }));
  } else {
    model.add(
      tf.layers.embedding({
        inputDim: vocabSize,
        outputDim: 32,
        inputLength: seqLen,
      })
    );
    model.add(
      tf.layers.gru({
        units: 96,
        returnSequences: false,
      })
    );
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
  // Never emit speaker labels inside the bot's own answer
  if (lower.includes('пользовател') || lower.includes('нейросет')) {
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

  const vocabSize = tokenizer.vocab.length;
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

function extractTopCandidates(
  scaled: Float64Array,
  sum: number,
  tokenizer: BpeTokenizer,
  limit: number
): TokenCandidate[] {
  const list: TokenCandidate[] = [];
  const safeSum = sum > 0 ? sum : 1;

  for (let i = 2; i < tokenizer.vocab.length; i++) {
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
  // Strip any partial or full speaker cue if subwords ever formed one
  return reply.replace(/(?:\r?\n)?\s*(?:Пользователь|Нейросеть)\s*:?[\s\S]*$/i, '').trimEnd();
}

export function hasSpeakerLeakPrefix(reply: string): boolean {
  return /(?:^|\s|\n)(?:пользователь|нейросеть)\s*:?/i.test(reply);
}
